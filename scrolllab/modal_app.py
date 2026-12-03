import hashlib
import json
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import date
from pathlib import Path

import modal
import numpy as np
import torch
import zarr

from scrolllab import chunks, pool, records, run, score, tiny, train_villa

VILLA = "/villa/vesuvius"
V2 = "/v2"
VILLA_PYTHON = ["uv", "run", "--extra", "models", "--no-sync"]
TRAIN_CONFIG = f"{VILLA}/src/vesuvius/ink_detection/configs/aligned21_hybrid_3d2d.json"
ALLOWED = ("numpy", "scipy")
CPU_SECONDS = 60
CHILD = f"""
import builtins, sys
import numpy as np

def guard(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.partition(".")[0] not in {ALLOWED!r}:
        raise ImportError(name + " is refused")
    return builtins.__import__(name, globals, locals, fromlist, level)

scope = dict(__builtins__=dict(vars(builtins), __import__=guard))
exec(open(sys.argv[1] + "/detector.py").read(), scope)
np.save(sys.argv[1] + "/grid.npy", np.asarray(scope["detect"](np.load(sys.argv[1] + "/crop.npy")), dtype=float))
"""

BASE = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .env({"DEBIAN_FRONTEND": "noninteractive"})
    .apt_install(
        "build-essential", "cmake", "curl", "git", "libblosc-dev", "libblosc2-dev", "libboost-dev", "libceres-dev",
        "libconcurrentqueue-dev", "libcurl4-openssl-dev", "libeigen3-dev", "liblz4-dev", "libopencv-contrib-dev",
        "libopencv-dev", "libsuitesparse-dev", "libjpeg-dev", "libpng-dev", "libtiff-dev", "libzstd-dev",
        "ninja-build", "nlohmann-json3-dev", "pkg-config", "qt6-base-dev", "zlib1g-dev", "libsqlite3-dev",
        "libssl-dev",
    )
    .pip_install("uv")
    .run_commands(
        "mkdir /villa && cd /villa && git init -q && git remote add origin https://github.com/ScrollPrize/villa.git"
        f" && git fetch -q --depth 1 origin {run.VILLA_COMMIT} && git checkout -q FETCH_HEAD"
    )
    .run_commands("cd /villa/vesuvius && uv sync --extra models")
    .pip_install("awscli", "huggingface_hub==2.4.0", "numpy==2.5.5", "tifffile", "torch==2.15.0", "zarr==3.4.2")
)
IMAGE = BASE.add_local_python_source("scrolllab")
# Modal refuses a build step after add_local_python_source, so scipy goes in below it.
SANDBOX = BASE.pip_install("scipy").add_local_python_source("scrolllab")
VOLUME = modal.Volume.from_name("scrolls", create_if_missing=True)
V2_VOLUME = modal.Volume.from_name("scrolls-v2", create_if_missing=True, version=2)

app = modal.App("scrolllab")


def _out(*args):
    return subprocess.run(args, cwd=VILLA, capture_output=True, text=True, check=True).stdout.strip()


def _bytes(path):
    p = Path(path)
    return sum(f.stat().st_size for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file())


def _resync(source, dest):
    count, checked = sum(1 for _ in chunks.each(dest)), Path(dest, ".checked")
    if checked.exists() and checked.read_text() == str(count):
        return count, 0, 0
    bad = chunks.bad(dest)
    first, copied = len(bad), 0
    for _ in range(2):
        if not bad:
            break
        for path in bad:
            path.unlink()
            rel = path.relative_to(dest).as_posix()
            subprocess.run(["aws", "s3", "cp", "--no-sign-request", f"{source}{rel}", str(path)], check=True)
        copied += len(bad)
        bad = chunks.bad(dest)
    if bad:
        raise RuntimeError(f"chunks fail to decode after 2 re-syncs: {', '.join(map(str, bad))}")
    checked.write_text(str(count))
    return count, first, copied


@app.function(image=IMAGE, volumes={"/vol": VOLUME}, timeout=10800)
def fetch(segment, source, dest, pairs):
    start = time.monotonic()
    root = run.input_path(segment)
    pooled = Path(root, ".zgroup").exists()
    if not pooled:
        subprocess.run(["aws", "s3", "sync", "--no-sign-request", source, dest], check=True)
    checked, first, copied = _resync(source, dest)
    if segment != "w035":
        if not pooled:
            pool.pool(str(Path(dest).parent), segment, Path(root).parent)
        if chunks.bad(f"{root}/0"):
            shutil.rmtree(root)
            pool.pool(str(Path(dest).parent), segment, Path(root).parent)
            if bad := chunks.bad(f"{root}/0"):
                raise RuntimeError(f"pooled chunks fail to decode: {', '.join(map(str, bad))}")
    for seed, step in pairs:
        if not Path(run.checkpoint(seed, step)).exists():
            name = f"hybrid_3d2d-seed{seed}/step-{step:06d}.pth"
            subprocess.run(
                [*VILLA_PYTHON, "hf", "download", "scrollprize/ink_9um", name, "--local-dir", "/vol/checkpoints/ink_9um"],
                cwd=VILLA,
                check=True,
            )
    for path in (run.input_path(segment), *(run.checkpoint(*pair) for pair in pairs)):
        print(f"{path}: {_bytes(path)} bytes")
    VOLUME.commit()
    print(f"{segment}: {checked} chunks checked, {first} bad, {copied} re-synced, {time.monotonic() - start:.0f} s")


def _input_hash(root):
    cached = Path(f"{root}.sha256")
    if cached.exists():
        return cached.read_text()
    files = {f.relative_to(root).as_posix(): f for f in Path(root).rglob("*") if f.is_file()}
    digest = hashlib.sha256()
    for rel in sorted(files):
        digest.update(rel.encode())
        digest.update(files[rel].read_bytes())
    cached.write_text(digest.hexdigest())
    return digest.hexdigest()


def _attempt(pairs, batch_size, segment, tta, layers):
    command = run.command(pairs, batch_size, segment, tta, layers)
    proc = subprocess.Popen(command, cwd=VILLA, stderr=subprocess.PIPE, text=True)
    peak = [0]

    def sample():
        while proc.poll() is None:
            peak[0] = max(peak[0], int(_out("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits")))
            time.sleep(2)

    sampler = threading.Thread(target=sample)
    sampler.start()
    _, stderr = proc.communicate()
    sampler.join()
    return proc.returncode, stderr, peak[0]


@app.function(image=IMAGE, gpu="T4", volumes={"/vol": VOLUME}, timeout=3600)
def infer(pairs, gpu, segment, tta, layers):
    start = time.monotonic()
    batch_size, oom_retry = 4, False
    code, stderr, peak = _attempt(pairs, batch_size, segment, tta, layers)
    if code and "out of memory" in stderr:
        batch_size, oom_retry = 1, True
        code, stderr, peak = _attempt(pairs, batch_size, segment, tta, layers)
    if code:
        raise subprocess.CalledProcessError(code, run.command(pairs, batch_size, segment, tta, layers), stderr=stderr)
    wall_seconds = time.monotonic() - start
    card = _out("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
    shape = "import sys, tifffile; print(*tifffile.TiffFile(sys.argv[1]).pages[0].shape)"
    output = run.output(pairs, segment, tta, layers)
    height, width = map(int, _out(*VILLA_PYTHON, "python", "-c", shape, output).split())
    input_hash = _input_hash(run.input_path(segment))
    record = run.record(pairs, gpu, card, batch_size, oom_retry, wall_seconds, peak, height, width, input_hash, segment, tta, layers)
    record["checkpoint_sha256"] = [hashlib.sha256(Path(run.checkpoint(*pair)).read_bytes()).hexdigest() for pair in pairs]
    Path(output).with_suffix(".json").write_text(json.dumps(record, indent=2))
    VOLUME.commit()
    return record


def _checkpoint(train):
    return f"/vol/tiny/{'_'.join(train)}.pt"


@app.function(image=IMAGE, volumes={"/vol": VOLUME})
def tiny_steps(train):
    path = _checkpoint(train)
    return torch.load(path, map_location="cpu")["steps"] if Path(path).exists() else 0


@app.function(image=IMAGE, gpu="T4", volumes={"/vol": VOLUME}, timeout=10800, memory=32768)
def tiny_run(train, tiles, commit, steps):
    checkpoint = _checkpoint(train)
    if steps:
        start = time.monotonic()
        net = tiny.Net()
        net.load_state_dict(torch.load(checkpoint, map_location="cuda")["state"])
        net.to("cuda")
    else:
        t0 = time.monotonic()
        labels = Path("/vol/labels")
        data = {}
        for seg in train:
            tiny.fetch_labels(seg, labels)
            ink, channel = score.read_zarr(labels / f"{seg}_inklabels.zarr")
            mask = score.read_zarr(labels / f"{seg}_supervision_mask.zarr", channel)[0]
            data[seg] = (zarr.open_array(f"{run.input_path(seg)}/0", mode="r"), ink, mask)
        VOLUME.commit()
        start = time.monotonic()
        print(f"labels: {start - t0:.0f} s")
        net, steps = tiny.train(data, 10**9, 3000, 0, "cuda")
        Path(checkpoint).parent.mkdir(exist_ok=True)
        torch.save({"state": net.state_dict(), "steps": steps}, checkpoint)
        VOLUME.commit()
    t0 = time.monotonic()
    volume = zarr.open_array(f"{run.input_path(tiles['segment'])}/0", mode="r")
    probs = tiny.predict(net, volume, tiles, "cuda")
    print(f"prediction: {time.monotonic() - t0:.0f} s")
    seconds = time.monotonic() - start
    return probs, {
        "model": "scrolllab tiny",
        "checkpoint": checkpoint,
        "commit": commit,
        "input_hash": hashlib.sha256(b"".join(s.tobytes() for s in tiny.slabs(volume, tiles))).hexdigest(),
        "options": {"train": list(train), "steps": steps, "window": tiny.WINDOW, "depth": tiny.DEPTH},
        "seconds": seconds,
        "cost": run.cost("T4", seconds),
    }


def _follow(proc, out):
    seen = {}
    while proc.poll() is None:
        time.sleep(60)
        if (stamps := {p: p.stat().st_mtime for p in out.glob("*.pth")}) != seen:
            VOLUME.commit()
            seen = stamps
    VOLUME.commit()
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, proc.args)


@app.function(image=IMAGE, gpu="T4", volumes={"/vol": VOLUME, V2: V2_VOLUME}, timeout=86400, cpu=12, memory=32768)
def villa_train(segments, dry_run):
    start = time.monotonic()
    labels = Path(V2, "ink_9um")
    for seg in segments:
        tiny.fetch_labels(seg, labels / seg)
    out = Path(V2 if dry_run else "/vol", "villa_no0814", "dry" if dry_run else "full")
    if dry_run and out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    config = train_villa.config(json.loads(Path(TRAIN_CONFIG).read_text()), segments, str(out), str(labels))
    (out / "config.json").write_text(json.dumps(config, indent=2))
    proc = subprocess.Popen([*VILLA_PYTHON, "python", "-m", "vesuvius.ink_detection.training.train", str(out / "config.json")], cwd=VILLA)
    if not dry_run:
        _follow(proc, out)
        return time.monotonic() - start
    try:
        return train_villa.measure(out, config["num_iterations"])
    finally:
        proc.terminate()


def _detect(code, crop, limit=CPU_SECONDS):
    with tempfile.TemporaryDirectory() as tmp:
        np.save(f"{tmp}/crop.npy", crop)
        Path(tmp, "detector.py").write_text(code)
        proc = subprocess.run(
            [sys.executable, "-c", CHILD, tmp],
            check=False,
            capture_output=True,
            text=True,
            preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CPU, (limit, limit)),
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        return np.load(f"{tmp}/grid.npy")


@app.function(image=SANDBOX, block_network=True, timeout=3600)
def sandbox(code, crops):
    return [_detect(code, c) for c in crops]


@app.local_entrypoint()
def main(
    seed: int = 42, step: int = 20000, gpu: str = "T4", ensemble: bool = False, segment: str = "w035", src: str = "",
    ens: str = "", tta: bool = False, layers: str = "", train: str = "", contest: str = "a", villa: str = "",
    trained: bool = False,
):
    # The container's Python lacks imagecodecs, and it imports this module.
    import imagecodecs
    import tifffile

    from scrolllab import h2h

    if villa:
        if villa not in ("dry", "full"):
            raise ValueError(f"--villa takes dry or full, got {villa!r}")
        srcs = json.loads(Path("data/bank/sources.json").read_text())
        segs = train_villa.segments(srcs)
        list(fetch.starmap((seg, *run.sync(seg, srcs[seg]["src"]), ()) for seg in segs))
        if villa == "dry":
            villa_train.remote(segs, True)
            return
        seconds = villa_train.remote(segs, False)
        Path("data/villa_no0814").mkdir(parents=True, exist_ok=True)
        Path("data/villa_no0814/train.json").write_text(json.dumps({"segments": segs, "seconds": seconds, "cost": run.cost("T4", seconds)}))
        return
    if train:
        c = h2h.CONTESTS[contest]
        sources = json.loads(Path("data/holdbacks.json").read_text())
        srcs = dict(pair.split("=", 1) for pair in train.split(","))
        tiny.check(list(srcs))
        tiles = json.loads((c.out / "tiles.json").read_text()) | {"view": c.view}
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        steps = tiny_steps.remote(list(srcs))
        segments = [*([] if steps else srcs.items()), (c.segment, sources[c.segment]["src"])]
        list(fetch.starmap((seg, *run.sync(seg, s), ()) for seg, s in segments))
        probs, record = tiny_run.remote(list(srcs), tiles, commit, steps)
        h2h.write_stage(c.out / "tiny", probs, record)
        return
    if ens:
        pairs = tuple((int(s), int(t)) for s, t in (pair.split("@") for pair in ens.split(",")))
    else:
        pairs = ((42, step), (43, step)) if ensemble else ((run.TRAINED if trained else seed, step),)
    window = tuple(map(int, layers.split("-"))) if layers else None
    source, dest = run.sync(segment, src)
    fetch.remote(segment, source, dest, pairs)
    record = infer.with_options(gpu=gpu).remote(pairs, gpu, segment, tta, window)
    name = run.name(pairs, segment, tta, window)
    out = Path("data/runs", name)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.tif").write_bytes(b"".join(VOLUME.read_file(f"predictions/{name}.tif")))
    records.write_run(out / "run.json", records.from_board(record))
    Path("results").mkdir(exist_ok=True)
    with open("results/log.jsonl", "a") as log:
        log.write(json.dumps(record | {"date": date.today().isoformat()}) + "\n")
    png = imagecodecs.png_encode(run.shrink(run.rescale(tifffile.imread(out / f"{name}.tif"))))
    (out / "rescaled.png").write_bytes(png)
