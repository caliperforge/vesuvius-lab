import argparse
import base64
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import tifffile
import zarr

from scrolllab import (
    bank,
    board,
    holdbacks,
    models,
    records,
    render,
    run,
    score,
    train_villa,
)
from scrolllab import crop as hf


class Contest(NamedTuple):
    segment: str | None
    out: Path
    results: Path
    per_group: int
    cover: float
    union: bool
    size: int
    view: int
    shown: int
    min_group: int
    sources: tuple[Path, ...]


CONTESTS = {
    "a": Contest(None, Path("data/h2h"), Path("results/h2h.json"), 30, 0.75, False, 64, 256, 1024, 30, (Path("data/holdbacks.json"), Path("data/h2h/sources.json"))),
    "b": Contest("pherc0814-46527", Path("data/h2h_b"), Path("results/h2h_b.json"), 30, 0.75, True, 64, 256, 1024, 30, (Path("data/holdbacks.json"),)),
}
STRIDE = 64
SPLIT = 0.10
FIELDS = ("arm", "model", "seconds", "cost", "balanced_accuracy", "auc")
GRID = 16
GRID_SCHEMA = {
    "type": "object",
    "properties": {
        "grid": {
            "type": "array",
            "description": f"Ink probabilities for the outlined square only: {GRID} rows of {GRID} cells.",
            "items": {"type": "array", "items": {"type": "number"}},
        },
    },
    "required": ["grid"],
    "additionalProperties": False,
}
PROMPT = (
    "{images}"
    " Score only the outlined {square} x {square} square at rows and columns {start}-{end}; the rest of the view is context."
    " Give the probability of ink in each {cell} x {cell} pixel cell of that square:"
    " grid[i][j] covers its rows {cell}i-{cell}i+{last} and columns {cell}j-{cell}j+{last}."
)
BANK = (
    "The first {k} images are a bank of {n} labelled examples from other segments: numbered panels, each one {size} x {size} square"
    " shown as the views described below at {view} px, with its true ink grid to its right as a {grid} x {grid} heat map from dark"
    " purple (no ink) to yellow (all ink)."
)


def merge(paths):
    return {segment: src for path in paths for segment, src in json.loads(path.read_text()).items()}


def fetch(segment, path):
    if path.exists():
        return
    group = f"{holdbacks.MASKS}/{segment}/{path.name}"
    entries = [e for prefix in (group, f"{group}/0") for e in hf.list_bucket_tree(hf.BUCKET, prefix=prefix) if e.type == "file"]
    (path / "0").mkdir(parents=True)
    hf.download_bucket_files(hf.BUCKET, files=[(e, str(path / e.path.removeprefix(f"{group}/"))) for e in entries])


def read_sources(paths, c):
    sources, arrays = merge(paths), {}
    for segment in sorted(sources) if c.segment is None else [c.segment]:
        labels_path, mask_path = Path(sources[segment]["labels"]), Path(sources[segment]["mask"])
        fetch(segment, labels_path)
        fetch(segment, mask_path)
        labels, channel = score.read_zarr(labels_path)
        mask = score.read_zarr(mask_path, channel)[0]
        score.check_shapes(labels=labels, mask=mask)
        if c.union:
            supervision = score.read_zarr(holdbacks.LABELS / f"{segment}_supervision_mask.zarr", channel)[0]
            score.check_shapes(labels=labels, supervision=supervision)
            mask = (mask > 0) | (supervision > 0)
        arrays[segment] = labels, mask
    return arrays


def read_bank(srcs, layers):
    arrays, shallow = {}, []
    for segment, src in srcs.items():
        if board.depth(src) < layers[1]:
            shallow.append(segment)
            continue
        labels_path, mask_path = (holdbacks.LABELS / f"{segment}_{name}.zarr" for name in ("inklabels", "supervision_mask"))
        fetch(segment, labels_path)
        fetch(segment, mask_path)
        labels, channel = score.read_zarr(labels_path)
        mask = score.read_zarr(mask_path, channel)[0]
        arrays[segment] = labels, mask
    return arrays, shallow


def candidates(mask, c):
    h, w = (d // STRIDE for d in mask.shape)
    cells = (mask[: h * STRIDE, : w * STRIDE] > 0).reshape(h, STRIDE, w, STRIDE).sum(axis=(1, 3))
    s = np.pad(cells.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    k = c.size // STRIDE
    covered = s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k] >= c.cover * c.size * c.size
    return np.argwhere(covered) * STRIDE


def pick(sources, seed, c):
    found = [(segment, y, x) for segment, (_, mask) in sources.items() for y, x in candidates(mask, c)]
    tiles, counts = [], [0, 0]
    for i in np.random.default_rng(seed).permutation(len(found)):
        segment, y, x = found[i]
        if any(t["segment"] == segment and abs(y - t["y"]) < c.size and abs(x - t["x"]) < c.size for t in tiles):
            continue
        labels, mask = sources[segment]
        window = np.s_[y : y + c.size, x : x + c.size]
        share = float((labels[window][mask[window] > 0] > 0).mean())
        if counts[share > SPLIT] == c.per_group:
            continue
        counts[share > SPLIT] += 1
        tiles.append({"segment": segment, "y": int(y), "x": int(x), "label_share": share})
        if counts == [c.per_group, c.per_group]:
            break
    if min(counts) < c.min_group:
        hold = "mask holds" if len(sources) == 1 else "masks hold"
        raise ValueError(
            f"{hold} {counts[1]} tiles with label_share > {SPLIT} and {counts[0]} at or below; {c.min_group} of each are needed"
        )
    return tiles


def write_tiles(c, seed, shapes, tiles):
    c.out.mkdir(parents=True, exist_ok=True)
    # b keeps its one-segment tiles.json, which tiny.slabs and modal_app --train read.
    if c.segment:
        tiles = [{k: t[k] for k in ("x", "y", "label_share")} for t in tiles]
        record = {"segment": c.segment, "seed": seed, "size": c.size, "shape": shapes[c.segment], "tiles": tiles}
    else:
        record = {"seed": seed, "size": c.size, "shapes": shapes, "tiles": tiles}
    (c.out / "tiles.json").write_text(json.dumps(record))


def read_tiles(c):
    tiles = json.loads((c.out / "tiles.json").read_text())
    if c.segment:
        tiles |= {"shapes": {c.segment: tiles["shape"]}, "tiles": [{"segment": c.segment, **t} for t in tiles["tiles"]]}
    return tiles


def segments(tiles):
    return sorted({t["segment"] for t in tiles["tiles"]})


def cut(arrays, tiles, what):
    for segment in segments(tiles):
        if list(arrays[segment].shape) != tiles["shapes"][segment]:
            raise ValueError(f"{what[segment]} has shape {arrays[segment].shape}, not tiles.json's {tuple(tiles['shapes'][segment])}")
    size = tiles["size"]
    return [arrays[t["segment"]][t["y"] : t["y"] + size, t["x"] : t["x"] + size] for t in tiles["tiles"]]


def read_grid(answer):
    try:
        grid = np.asarray(answer["grid"], dtype=float)
    except (KeyError, TypeError, ValueError):
        return None
    return grid if grid.shape == (GRID, GRID) and ((grid >= 0) & (grid <= 1)).all() else None


def open_levels(srcs):
    urls = {s: re.sub(r"^s3://([^/]+)/", r"https://\1.s3.amazonaws.com/", src).rstrip("/") for s, src in srcs.items()}
    return {s: zarr.open_array(f"{url}/2", mode="r") for s, url in urls.items()}


def truth(labels, tile, size):
    k = size // GRID
    return (labels[tile["y"] : tile["y"] + size, tile["x"] : tile["x"] + size] > 0).reshape(GRID, k, GRID, k).mean((1, 3))


def build_bank(out, layers, c, modes, examples, budget, seed, srcs, sealed):
    sources, shallow = read_bank(srcs, layers)
    levels = open_levels({s: srcs[s] for s in sources})

    def views(level, tile, shown):
        return render.arrays(level, tile, *layers, size=c.size, view=c.view, shown=shown, modes=modes)

    if examples == "max":
        probe, at = np.zeros((4 * layers[1], c.view, c.view), np.uint8), {"y": 0, "x": 0}
        panel = bank.panel(views(probe, at, c.view), np.zeros((GRID, GRID)), 1)
        per_group, min_group = bank.most(budget, panel.shape, sum(bank.tokens(a.shape) for a in views(probe, at, c.shown))) // 2, 0
    else:
        per_group = min_group = int(examples) // 2
    tiles = bank.order(pick(sources, seed, c._replace(per_group=per_group, min_group=min_group)), SPLIT)
    bank.refuse(tiles, sealed)
    panels = [bank.panel(views(levels[t["segment"]], t, c.view), truth(sources[t["segment"]][0], t, c.size), i + 1) for i, t in enumerate(tiles)]
    pngs = bank.pack(panels)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "examples": len(tiles), "segments": sorted(sources), "shallow": shallow, "tiles": tiles}
    (out / "bank.json").write_text(json.dumps(manifest | {"sha256": [hashlib.sha256(p).hexdigest() for p in pngs]}))
    return pngs, tiles


def blocks(pngs):
    return [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(p).decode()}} for p in pngs]


def ask_tile(backend, model, price, prefix, pngs, described, usage, c):
    start, square = render.outline(c.size, c.view, c.shown)
    cell = square // GRID
    prompt = PROMPT.format(images=described, square=square, start=start, end=start + square - 1, cell=cell, last=cell - 1)
    content = [*prefix, *blocks(pngs), {"type": "text", "text": prompt}]
    for _ in range(2):
        answer, used = models.ask(model, content, GRID_SCHEMA, backend=backend, price=price, stage=str(c.out / model))
        usage["backend"] = used.pop("backend")
        for key, tokens in used.items():
            usage[key] += tokens
        grid = read_grid(answer)
        if grid is not None:
            return grid
    return None


def ask(backend, model, price, layers, levels, tiles, c, modes, examples, budget, seed, srcs, sealed):
    usage, failed, maps, digest = {key: 0 for key in ("input_tokens", "output_tokens", *models.CACHE)}, [], [], hashlib.sha256()
    prefix, shown, fits = [], [], []
    if examples != "0":
        sheets, shown = build_bank(c.out / model, layers, c, modes, examples, budget, seed, srcs, sealed)
        text = BANK.format(k=len(sheets), n=len(shown), size=c.size, view=c.view, grid=GRID)
        prefix = [*blocks(sheets), {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]
    start = time.monotonic()
    for i, tile in enumerate(tiles["tiles"]):
        pngs, fit = render.images(levels[tile["segment"]], tile, *layers, size=c.size, view=c.view, shown=c.shown, modes=modes)
        fits.append(fit)
        for png in pngs:
            digest.update(png)
        described = render.describe(modes, *layers, size=c.size, view=c.view, shown=c.shown, fit=fit)
        grid = ask_tile(backend, model, price, prefix, pngs, described, usage, c)
        if grid is None:
            failed.append(i)
            grid = np.zeros((GRID, GRID))
        maps.append(np.repeat(np.repeat(grid, c.size // GRID, 0), c.size // GRID, 1))
    seconds = time.monotonic() - start
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, check=True, capture_output=True, text=True)
    sdk = usage["backend"] == "sdk"
    cache = None if sdk else (usage["cache_creation_input_tokens"] * 1.25 + usage["cache_read_input_tokens"] * 0.1) * price[0] / 1e6
    write_stage(c.out / model, np.stack(maps), {
        "model": model,
        "checkpoint": model,
        "commit": git.stdout.strip(),
        "input_hash": digest.hexdigest(),
        "options": {"layers": layers, "price": price, "effort": "medium", **usage, "failed": failed, "shown": c.shown, "modes": modes, "view": c.view}
        | {"examples": len(shown), "cache_cost": cache}
        | ({"subscription": True} if sdk else {})
        | ({"panel": [p for p, _ in fits], "sheets": [k for _, k in fits]} if "sheet" in modes else {}),
        "seconds": seconds,
        "cost": None if cache is None else (usage["input_tokens"] * price[0] + usage["output_tokens"] * price[1]) / 1e6 + cache,
    })


def write_stage(out, probs, record):
    out.mkdir(parents=True, exist_ok=True)
    array = zarr.create_array(
        str(out / "map.zarr"), shape=probs.shape, chunks=(1, *probs.shape[1:]), dtype="float16", zarr_format=2, overwrite=True
    )
    array[:] = probs
    records.write_run(out / "run.json", record)


def read_stage(out, n_tiles, size):
    record = records.read_run(out / "run.json")
    probs = np.asarray(zarr.open_array(str(out / "map.zarr"), mode="r")[:])
    if probs.dtype != np.float16:
        raise ValueError(f"{out}/map.zarr is {probs.dtype}, not float16")
    if probs.shape != (n_tiles, size, size):
        raise ValueError(f"{out}/map.zarr has shape {probs.shape}, not {(n_tiles, size, size)}")
    if not ((probs >= 0) & (probs <= 1)).all():
        raise ValueError(f"{out}/map.zarr holds values outside [0, 1]")
    return probs, record


def crop(entries, tiles, c):
    tifs = {}
    for entry in entries:
        names = {segment: board.key(segment, entry) for segment in segments(tiles)}
        tifs[entry] = {segment: Path("data/runs", name, f"{name}.tif") for segment, name in names.items()}
    crops = {entry: cut({s: tifffile.imread(tif) for s, tif in paths.items()}, tiles, paths) for entry, paths in tifs.items()}
    for entry, paths in tifs.items():
        runs = [records.read_run(tif.parent / "run.json") for tif in paths.values()]
        pairs = board.parse(entry)[0]
        options = {"run": entry}
        if pairs[0][0] == run.TRAINED:
            train = json.loads(Path("data/villa_no0814/train.json").read_text())
            options |= {
                "segments": train["segments"],
                "gpu_hours": train["seconds"] / 3600,
                "train_cost": train["cost"],
                "checkpoint_sha256": runs[0]["options"]["checkpoint_sha256"],
            }
        write_stage(c.out / board.key("villa", entry), np.stack(crops[entry]) / 255, {
            "model": "villa hybrid_3d2d",
            "checkpoint": [run.checkpoint(*p) for p in pairs],
            "commit": runs[0]["commit"],
            "input_hash": hashlib.sha256(b"".join(tif.read_bytes() for tif in paths.values())).hexdigest(),
            "options": options,
            "seconds": sum(r["seconds"] for r in runs),
            "cost": sum(r["cost"] for r in runs),
        })


def pick_checkpoint(steps, seed, srcs):
    held = train_villa.split(train_villa.segments(srcs), seed)
    sources = {}
    for s in held:
        labels, mask = (holdbacks.LABELS / f"{s}_{name}.zarr" for name in ("inklabels", "supervision_mask"))
        fetch(s, labels)
        fetch(s, mask)
        sources[s] = {"src": srcs[s]["src"], "labels": labels, "mask": mask}

    def auc(k, s):
        return board.infer_and_score(s, f"{run.TRAINED}@{k}", sources[s])["auc"]

    step, aucs = train_villa.choose(steps, held, auc)
    print(json.dumps({"step": step, "held": held, "auc": aucs}))


def score_arms(tiles, sources, seed, c):
    truth = [
        np.hstack(cut({s: arrays[i] for s, arrays in sources.items()}, tiles, {s: f"{s} {what}" for s in sources}))
        for i, what in enumerate(("labels", "mask"))
    ]
    lines = []
    for out in sorted(p.parent for p in c.out.glob("*/run.json")):
        probs, record = read_stage(out, len(tiles["tiles"]), c.size)
        pred = np.hstack(list(np.rint(probs.astype(np.float32) * 255).astype(np.uint8)))
        mask = truth[1].copy()
        for i in record["options"].get("failed", ()):
            mask[:, i * c.size : (i + 1) * c.size] = 0
        ranges = score.bootstrap(pred, truth[0], mask, block=c.size, n=1000, seed=seed)
        lines.append({"arm": out.name, **{k: record[k] for k in FIELDS[1:4]}, **score.score(pred, truth[0], mask), **ranges})
    return lines


def table(lines):
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in [FIELDS, *([board.cell(line, k) for k in FIELDS] for line in lines)]]
    return "\n".join([rows[0], "|" + "---|" * len(FIELDS), *rows[1:]])


def main():
    parser = argparse.ArgumentParser(description="Pick tiles, crop arm C's maps to them and score every arm on them.")
    parser.add_argument("--sources", type=Path, nargs="+")
    parser.add_argument("--contest", choices=CONTESTS, default="a")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tiles").add_argument("--seed", type=int, default=0)
    commands.add_parser("crop").add_argument("--runs", default="43@75000,ensemble@75000")
    scorer = commands.add_parser("score")
    scorer.add_argument("--seed", type=int, default=0)
    scorer.add_argument("--table", action="store_true")
    asker = commands.add_parser("ask")
    asker.add_argument("--model", default="claude-opus-5-5")
    asker.add_argument("--price", required=True, type=lambda s: [float(v) for v in s.split(",")], help="USD per million input,output tokens")
    asker.add_argument("--layers", type=lambda s: [int(v) for v in s.split("-")])
    asker.add_argument("--backend", choices=["api", "sdk", "auto"], default="auto")
    for mode in render.FLAGS:
        asker.add_argument(f"--{mode}", action="append_const", const=mode, dest="modes")
    asker.add_argument("--view", type=int)
    asker.add_argument("--examples", choices=["0", "10", "50", "200", "max"], default="0")
    asker.add_argument("--budget", type=int, default=400000)
    asker.add_argument("--seed", type=int, default=0)
    asker.add_argument("--bank-sources", type=Path, default=Path("data/bank/sources.json"))
    checker = commands.add_parser("checkpoint")
    checker.add_argument("--steps", required=True, type=lambda s: [int(v) for v in s.split(",")])
    checker.add_argument("--seed", type=int, default=0)
    checker.add_argument("--bank-sources", type=Path, default=Path("data/bank/sources.json"))
    args = parser.parse_args()
    c = CONTESTS[args.contest]
    paths = args.sources or c.sources
    if args.command == "ask":
        tiles = read_tiles(c)
        sources = merge(paths)
        srcs = {s: sources[s]["src"] for s in segments(tiles)}
        d = min(board.depth(src) for src in srcs.values())
        layers = args.layers or [0, d]
        if len(args.price) != 2:
            parser.error(f"--price takes <in>,<out>, got {args.price}")
        if len(layers) != 2 or not layers[0] < layers[1] <= d:
            parser.error(f"--layers {layers} needs A < B <= {d}, the shallowest depth of {', '.join(srcs)}")
        modes = [m for m in render.FLAGS if m in (args.modes or ["flat"])]
        view = c.view if args.view is None else args.view
        if "rgb" in modes and "sheet" not in modes:
            parser.error("--rgb colours the --sheet panels, so it needs --sheet")
        if "stretch" in modes and not {"xsec", "sheet", "stats"} & set(modes):
            parser.error("--stretch contrast-stretches --xsec, --sheet and --stats, so it needs one of them")
        if view < c.size + 2 or (view - c.size) % 2:
            parser.error(f"--view {view} needs at least {c.size + 2} px and an even margin around the {c.size} px tile")
        if layers[1] - layers[0] < 2 and {"stats", "xsec"} & set(modes):
            parser.error(f"--stats and --xsec need at least 2 layers, got --layers {layers}")
        c = c._replace(view=view, shown=view * max(1, c.shown // view))
        sealed = set(sources) if c.segment is None else {c.segment}
        bank_srcs = {} if args.examples == "0" else bank.segments(json.loads(args.bank_sources.read_text()), sealed)
        ask(args.backend, args.model, args.price, layers, open_levels(srcs), tiles, c, modes, args.examples, args.budget, args.seed, bank_srcs, sealed)
    elif args.command == "crop":
        entries = re.split(r",(?![^()]*\))", args.runs)
        if args.contest == "b" and any(board.parse(e)[0][0][0] != run.TRAINED for e in entries):
            parser.error(f"villa's published checkpoints trained on PHerc. 0814, so contest b takes only {run.TRAINED}@<step>")
        crop(entries, read_tiles(c), c)
    elif args.command == "checkpoint":
        pick_checkpoint(args.steps, args.seed, json.loads(args.bank_sources.read_text()))
    elif args.command == "score" and args.table:
        print(table(json.loads(c.results.read_text())))
    elif args.command == "tiles":
        sources = read_sources(paths, c)
        tiles = pick(sources, args.seed, c)
        write_tiles(c, args.seed, {s: list(mask.shape) for s, (_, mask) in sources.items()}, tiles)
    else:
        lines = score_arms(read_tiles(c), read_sources(paths, c), args.seed, c)
        c.results.parent.mkdir(parents=True, exist_ok=True)
        c.results.write_text(json.dumps(lines))


if __name__ == "__main__":
    main()
