import json
import subprocess
import threading
import time
from datetime import date
from pathlib import Path

import modal

from scrolllab import pool, run

VILLA = "/villa/vesuvius"
VILLA_PYTHON = ["uv", "run", "--extra", "models", "--no-sync"]

IMAGE = (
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
    .pip_install("awscli", "numpy==2.5.5", "zarr==3.4.2")
    .add_local_python_source("scrolllab")
)
VOLUME = modal.Volume.from_name("scrolls", create_if_missing=True)

app = modal.App("scrolllab")


def _out(*args):
    return subprocess.run(args, cwd=VILLA, capture_output=True, text=True, check=True).stdout.strip()


def _bytes(path):
    p = Path(path)
    return sum(f.stat().st_size for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file())


@app.function(image=IMAGE, volumes={"/vol": VOLUME}, timeout=3600)
def fetch(segment, source, dest, pairs):
    if not Path(run.input_path(segment), ".zgroup").exists():
        subprocess.run(["aws", "s3", "sync", "--no-sign-request", source, dest], check=True)
        if segment != "w035":
            pool.pool(str(Path(dest).parent), segment, Path(run.input_path(segment)).parent)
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
    record = run.record(pairs, gpu, card, batch_size, oom_retry, wall_seconds, peak, height, width, segment, tta, layers)
    Path(output).with_suffix(".json").write_text(json.dumps(record, indent=2))
    VOLUME.commit()
    return record


@app.local_entrypoint()
def main(
    seed: int = 42, step: int = 20000, gpu: str = "T4", ensemble: bool = False, segment: str = "w035", src: str = "",
    ens: str = "", tta: bool = False, layers: str = "",
):
    # The container's Python has neither, and it imports this module.
    import imagecodecs
    import tifffile

    if ens:
        pairs = tuple((int(s), int(t)) for s, t in (pair.split("@") for pair in ens.split(",")))
    else:
        pairs = ((42, step), (43, step)) if ensemble else ((seed, step),)
    window = tuple(map(int, layers.split("-"))) if layers else None
    source, dest = run.sync(segment, src)
    fetch.remote(segment, source, dest, pairs)
    record = infer.with_options(gpu=gpu).remote(pairs, gpu, segment, tta, window)
    name = run.name(pairs, segment, tta, window)
    out = Path("data/runs", name)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.tif").write_bytes(b"".join(VOLUME.read_file(f"predictions/{name}.tif")))
    (out / "run.json").write_text(json.dumps(record, indent=2))
    Path("results").mkdir(exist_ok=True)
    with open("results/log.jsonl", "a") as log:
        log.write(json.dumps(record | {"date": date.today().isoformat()}) + "\n")
    png = imagecodecs.png_encode(run.shrink(run.rescale(tifffile.imread(out / f"{name}.tif"))))
    (out / "rescaled.png").write_bytes(png)
