import argparse
import base64
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

import anthropic
import imagecodecs
import numpy as np
import tifffile
import zarr

from scrolllab import board, holdbacks, run, score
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
    "a": Contest(None, Path("data/h2h"), Path("results/h2h.json"), 30, 0.75, False, 64, 256, 128, 30, (Path("data/holdbacks.json"), Path("data/h2h/sources.json"))),
    "b": Contest("pherc0814-46527", Path("data/h2h_b"), Path("results/h2h_b.json"), 30, 0.75, True, 64, 256, 256, 30, (Path("data/holdbacks.json"),)),
}
STRIDE = 64
SPLIT = 0.10
KEYS = ("model", "checkpoint", "commit", "input_hash", "options", "seconds", "cost")
FIELDS = ("arm", "model", "seconds", "cost", "balanced_accuracy", "auc")
GRID = 16
GRID_SCHEMA = {
    "type": "object",
    "properties": {
        "grid": {
            "type": "array",
            "description": f"Ink probabilities for the outlined square only: {GRID} rows of {GRID} cells.",
            "minItems": GRID,
            "maxItems": GRID,
            "items": {
                "type": "array",
                "minItems": GRID,
                "maxItems": GRID,
                "items": {"type": "number", "minimum": 0, "maximum": 1},
            },
        },
    },
    "required": ["grid"],
    "additionalProperties": False,
}
PROMPT = (
    "The 4 images are one {shown} x {shown} view of a flattened papyrus scroll surface from a CT scan: first the mean over the"
    " depth window, then single slices a quarter, a half and three quarters of the way through it."
    " Score only the outlined {square} x {square} square at rows and columns {start}-{end}; the rest of the view is context."
    " Give the probability of ink in each {cell} x {cell} pixel cell of that square:"
    " grid[i][j] covers its rows {cell}i-{cell}i+{last} and columns {cell}j-{cell}j+{last}."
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


def client():
    lines = (Path.home() / ".config/caliperforge/env").read_text().splitlines()
    env = {k: v for k, _, v in (line.partition("=") for line in lines)}
    return anthropic.Anthropic(api_key=env["ANTHROPIC_API_KEY"])


def outline(size, view, shown):
    return (view - size) // 2 * shown // view, size * shown // view


def render(level, tile, a, b, size, view, shown):
    o, (h, w) = (view - size) // 2, level.shape[1:]
    y, x = tile["y"] - o, tile["x"] - o
    y0, y1, x0, x1 = max(y, 0), min(y + view, h), max(x, 0), min(x + view, w)
    pooled = np.asarray(level[4 * a : 4 * b, y0:y1, x0:x1]).reshape(b - a, 4, y1 - y0, x1 - x0).mean(1)
    pooled = np.pad(pooled, ((0, 0), (y0 - y, y + view - y1), (x0 - x, x + view - x1)), constant_values=np.iinfo(level.dtype).max / 2)
    idx = np.arange(shown) * view // shown
    start, square = outline(size, view, shown)
    lo, hi = start - 1, start + square
    pngs = []
    for v in (pooled.mean(0), *(pooled[(b - a) * k // 4] for k in (1, 2, 3))):
        image = np.rint(v[np.ix_(idx, idx)] / np.iinfo(level.dtype).max * 255).astype(np.uint8)
        image[[lo, hi], lo : hi + 1] = image[lo : hi + 1, [lo, hi]] = 255
        pngs.append(imagecodecs.png_encode(image))
    return pngs


def read_grid(response):
    blocks = [b for b in response.content if b.type == "text"]
    try:
        grid = np.asarray(json.loads(blocks[0].text)["grid"], dtype=float)
    except (IndexError, KeyError, TypeError, ValueError):
        return None
    return grid if grid.shape == (GRID, GRID) and ((grid >= 0) & (grid <= 1)).all() else None


def ask_tile(api, model, pngs, usage, c):
    start, square = outline(c.size, c.view, c.shown)
    cell = square // GRID
    prompt = PROMPT.format(shown=c.shown, square=square, start=start, end=start + square - 1, cell=cell, last=cell - 1)
    images = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(p).decode()}} for p in pngs]
    messages = [{"role": "user", "content": [*images, {"type": "text", "text": prompt}]}]
    for _ in range(2):
        response = api.messages.create(
            model=model, max_tokens=4096, messages=messages, output_config={"format": {"type": "json_schema", "schema": GRID_SCHEMA}}
        )
        usage[0] += response.usage.input_tokens
        usage[1] += response.usage.output_tokens
        grid = read_grid(response)
        if grid is not None:
            return grid
    return None


def ask(api, model, price, layers, levels, tiles, c):
    usage, failed, maps, digest = [0, 0], [], [], hashlib.sha256()
    start = time.monotonic()
    for i, tile in enumerate(tiles["tiles"]):
        pngs = render(levels[tile["segment"]], tile, *layers, size=c.size, view=c.view, shown=c.shown)
        for png in pngs:
            digest.update(png)
        grid = ask_tile(api, model, pngs, usage, c)
        if grid is None:
            failed.append(i)
            grid = np.zeros((GRID, GRID))
        maps.append(np.repeat(np.repeat(grid, c.size // GRID, 0), c.size // GRID, 1))
    seconds = time.monotonic() - start
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, check=True, capture_output=True, text=True)
    write_stage(c.out / model, np.stack(maps), {
        "model": model,
        "checkpoint": model,
        "commit": git.stdout.strip(),
        "input_hash": digest.hexdigest(),
        "options": {"layers": layers, "price": price, "effort": "medium", "input_tokens": usage[0], "output_tokens": usage[1], "failed": failed},
        "seconds": seconds,
        "cost": (usage[0] * price[0] + usage[1] * price[1]) / 1e6,
    })


def write_stage(out, probs, record):
    out.mkdir(parents=True, exist_ok=True)
    array = zarr.create_array(
        str(out / "map.zarr"), shape=probs.shape, chunks=(1, *probs.shape[1:]), dtype="float16", zarr_format=2, overwrite=True
    )
    array[:] = probs
    (out / "run.json").write_text(json.dumps({k: record[k] for k in KEYS}))


def read_stage(out, n_tiles, size):
    record = json.loads((out / "run.json").read_text())
    missing = [k for k in KEYS if k not in record]
    if missing:
        raise ValueError(f"{out}/run.json lacks {', '.join(missing)}")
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
        records = [json.loads((tif.parent / "run.json").read_text()) for tif in paths.values()]
        write_stage(c.out / board.key("villa", entry), np.stack(crops[entry]) / 255, {
            "model": "villa hybrid_3d2d",
            "checkpoint": [run.checkpoint(*p) for p in board.parse(entry)[0]],
            "commit": records[0]["villa_commit"],
            "input_hash": hashlib.sha256(b"".join(tif.read_bytes() for tif in paths.values())).hexdigest(),
            "options": {"run": entry},
            "seconds": sum(r["wall_seconds"] for r in records),
            "cost": sum(r["cost_usd"] for r in records),
        })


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
        urls = {s: re.sub(r"^s3://([^/]+)/", r"https://\1.s3.amazonaws.com/", src).rstrip("/") for s, src in srcs.items()}
        levels = {s: zarr.open_array(f"{url}/2", mode="r") for s, url in urls.items()}
        ask(client(), args.model, args.price, layers, levels, tiles, c)
    elif args.command == "crop":
        if args.contest == "b":
            parser.error("villa's model trained on PHerc. 0814, so it has no arm in contest b")
        crop(re.split(r",(?![^()]*\))", args.runs), read_tiles(c), c)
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
