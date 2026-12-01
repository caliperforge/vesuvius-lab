import argparse
import base64
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

import anthropic
import imagecodecs
import numpy as np
import tifffile
import zarr

from scrolllab import board, run, score

SEGMENT = "pherc1667-w029"
SIZE = 256
STRIDE = 64
PER_GROUP = 20
SPLIT = 0.10
H2H = Path("data/h2h")
TILES = H2H / "tiles.json"
RESULTS = Path("results/h2h.json")
KEYS = ("model", "checkpoint", "commit", "input_hash", "options", "seconds", "cost")
FIELDS = ("arm", "model", "seconds", "cost", "balanced_accuracy", "auc")
GRID = 16
TOOL = {
    "name": "ink_grid",
    "description": "Report the probability of ink in each 16 x 16 pixel cell of the tile.",
    "input_schema": {
        "type": "object",
        "properties": {
            "grid": {
                "type": "array",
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
    },
}
PROMPT = (
    "The 4 images are one 256 x 256 tile of a flattened papyrus scroll surface from a CT scan: first the mean over the"
    " depth window, then single slices a quarter, a half and three quarters of the way through it."
    " Give the probability of ink in each 16 x 16 pixel cell: grid[i][j] covers rows 16i-16i+15 and columns 16j-16j+15."
)


def read_sources(path):
    src = json.loads(path.read_text())[SEGMENT]
    labels, channel = score.read_zarr(Path(src["labels"]))
    mask = score.read_zarr(Path(src["mask"]), channel)[0]
    score.check_shapes(labels=labels, mask=mask)
    return labels, mask


def pick(labels, mask, seed):
    h, w = (d // STRIDE for d in mask.shape)
    cells = (mask[: h * STRIDE, : w * STRIDE] > 0).reshape(h, STRIDE, w, STRIDE).sum(axis=(1, 3))
    s = np.pad(cells.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    k = SIZE // STRIDE
    full = s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k] == SIZE * SIZE
    tiles, counts = [], [0, 0]
    for y, x in np.random.default_rng(seed).permutation(np.argwhere(full) * STRIDE):
        if any(abs(y - t["y"]) < SIZE and abs(x - t["x"]) < SIZE for t in tiles):
            continue
        share = float((labels[y : y + SIZE, x : x + SIZE] > 0).mean())
        if counts[share > SPLIT] == PER_GROUP:
            continue
        counts[share > SPLIT] += 1
        tiles.append({"x": int(x), "y": int(y), "label_share": share})
        if counts == [PER_GROUP, PER_GROUP]:
            return tiles
    raise ValueError(
        f"mask holds {counts[1]} tiles with label_share > {SPLIT} and {counts[0]} at or below; {PER_GROUP} of each are needed"
    )


def cut(array, tiles, what):
    if list(array.shape) != tiles["shape"]:
        raise ValueError(f"{what} has shape {array.shape}, not tiles.json's {tuple(tiles['shape'])}")
    return [array[t["y"] : t["y"] + SIZE, t["x"] : t["x"] + SIZE] for t in tiles["tiles"]]


def client():
    lines = (Path.home() / ".config/caliperforge/env").read_text().splitlines()
    env = {k: v for k, _, v in (line.partition("=") for line in lines)}
    return anthropic.Anthropic(api_key=env["ANTHROPIC_API_KEY"])


def render(level, tile, a, b):
    y, x = tile["y"], tile["x"]
    pooled = np.asarray(level[4 * a : 4 * b, y : y + SIZE, x : x + SIZE]).reshape(b - a, 4, SIZE, SIZE).mean(1)
    views = [pooled.mean(0), *(pooled[(b - a) * k // 4] for k in (1, 2, 3))]
    return [imagecodecs.png_encode(np.rint(v / np.iinfo(level.dtype).max * 255).astype(np.uint8)) for v in views]


def read_grid(response):
    blocks = [b for b in response.content if b.type == "tool_use" and b.name == TOOL["name"]]
    try:
        grid = np.asarray(blocks[0].input["grid"], dtype=float)
    except (IndexError, KeyError, TypeError, ValueError):
        return None
    return grid if grid.shape == (GRID, GRID) and ((grid >= 0) & (grid <= 1)).all() else None


def ask_tile(api, model, pngs, usage):
    images = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(p).decode()}} for p in pngs]
    messages = [{"role": "user", "content": [*images, {"type": "text", "text": PROMPT}]}]
    for _ in range(2):
        response = api.messages.create(
            model=model, max_tokens=4096, messages=messages, tools=[TOOL], tool_choice={"type": "tool", "name": TOOL["name"]}
        )
        usage[0] += response.usage.input_tokens
        usage[1] += response.usage.output_tokens
        grid = read_grid(response)
        if grid is not None:
            return grid
    return None


def ask(api, model, price, layers, level, tiles):
    usage, failed, maps, digest = [0, 0], [], [], hashlib.sha256()
    start = time.monotonic()
    for i, tile in enumerate(tiles["tiles"]):
        pngs = render(level, tile, *layers)
        for png in pngs:
            digest.update(png)
        grid = ask_tile(api, model, pngs, usage)
        if grid is None:
            failed.append(i)
            grid = np.zeros((GRID, GRID))
        maps.append(np.repeat(np.repeat(grid, SIZE // GRID, 0), SIZE // GRID, 1))
    seconds = time.monotonic() - start
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, check=True, capture_output=True, text=True)
    write_stage(H2H / model, np.stack(maps), {
        "model": model,
        "checkpoint": model,
        "commit": git.stdout.strip(),
        "input_hash": digest.hexdigest(),
        "options": {"layers": layers, "price": price, "input_tokens": usage[0], "output_tokens": usage[1], "failed": failed},
        "seconds": seconds,
        "cost": (usage[0] * price[0] + usage[1] * price[1]) / 1e6,
    })


def write_stage(out, probs, record):
    out.mkdir(parents=True, exist_ok=True)
    array = zarr.create_array(
        str(out / "map.zarr"), shape=probs.shape, chunks=(1, SIZE, SIZE), dtype="float16", zarr_format=2, overwrite=True
    )
    array[:] = probs
    (out / "run.json").write_text(json.dumps({k: record[k] for k in KEYS}))


def read_stage(out, n_tiles):
    record = json.loads((out / "run.json").read_text())
    missing = [k for k in KEYS if k not in record]
    if missing:
        raise ValueError(f"{out}/run.json lacks {', '.join(missing)}")
    probs = np.asarray(zarr.open_array(str(out / "map.zarr"), mode="r")[:])
    if probs.dtype != np.float16:
        raise ValueError(f"{out}/map.zarr is {probs.dtype}, not float16")
    if probs.shape != (n_tiles, SIZE, SIZE):
        raise ValueError(f"{out}/map.zarr has shape {probs.shape}, not {(n_tiles, SIZE, SIZE)}")
    if not ((probs >= 0) & (probs <= 1)).all():
        raise ValueError(f"{out}/map.zarr holds values outside [0, 1]")
    return probs, record


def crop(entries, tiles):
    names = {entry: board.key(SEGMENT, entry) for entry in entries}
    tifs = {entry: Path("data/runs", name, f"{name}.tif") for entry, name in names.items()}
    crops = {entry: cut(tifffile.imread(tif), tiles, tif) for entry, tif in tifs.items()}
    for entry, name in names.items():
        record = json.loads(Path("data/runs", name, "run.json").read_text())
        write_stage(H2H / name, np.stack(crops[entry]) / 255, {
            "model": "villa hybrid_3d2d",
            "checkpoint": [run.checkpoint(*p) for p in board.parse(entry)[0]],
            "commit": record["villa_commit"],
            "input_hash": hashlib.sha256(tifs[entry].read_bytes()).hexdigest(),
            "options": {"run": entry},
            "seconds": record["wall_seconds"],
            "cost": record["cost_usd"],
        })


def score_arms(tiles, labels, mask, seed):
    truth = [np.hstack(cut(a, tiles, what)) for a, what in ((labels, "labels"), (mask, "mask"))]
    lines = []
    for out in sorted(p.parent for p in H2H.glob("*/run.json")):
        probs, record = read_stage(out, len(tiles["tiles"]))
        pred = np.hstack(list(np.rint(probs.astype(np.float32) * 255).astype(np.uint8)))
        mask = truth[1].copy()
        for i in record["options"].get("failed", ()):
            mask[:, i * SIZE : (i + 1) * SIZE] = 0
        ranges = score.bootstrap(pred, truth[0], mask, block=SIZE, n=1000, seed=seed)
        lines.append({"arm": out.name, **{k: record[k] for k in FIELDS[1:4]}, **score.score(pred, truth[0], mask), **ranges})
    return lines


def table(lines):
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in [FIELDS, *([board.cell(line, k) for k in FIELDS] for line in lines)]]
    return "\n".join([rows[0], "|" + "---|" * len(FIELDS), *rows[1:]])


def main():
    parser = argparse.ArgumentParser(description="Pick w029 tiles, crop arm C's maps to them and score every arm on them.")
    parser.add_argument("--sources", type=Path, default=Path("data/holdbacks.json"))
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
    if args.command == "ask":
        src = json.loads(args.sources.read_text())[SEGMENT]["src"]
        d = board.depth(src)
        layers = args.layers or [0, d]
        if len(args.price) != 2:
            parser.error(f"--price takes <in>,<out>, got {args.price}")
        if len(layers) != 2 or not layers[0] < layers[1] <= d:
            parser.error(f"--layers {layers} needs A < B <= {d}, the depth of {SEGMENT}")
        url = re.sub(r"^s3://([^/]+)/", r"https://\1.s3.amazonaws.com/", src).rstrip("/")
        level = zarr.open_array(f"{url}/2", mode="r")
        ask(client(), args.model, args.price, layers, level, json.loads(TILES.read_text()))
    elif args.command == "crop":
        crop(re.split(r",(?![^()]*\))", args.runs), json.loads(TILES.read_text()))
    elif args.command == "score" and args.table:
        print(table(json.loads(RESULTS.read_text())))
    elif args.command == "tiles":
        labels, mask = read_sources(args.sources)
        tiles = pick(labels, mask, args.seed)
        TILES.parent.mkdir(parents=True, exist_ok=True)
        TILES.write_text(json.dumps({"segment": SEGMENT, "seed": args.seed, "size": SIZE, "shape": list(mask.shape), "tiles": tiles}))
    else:
        lines = score_arms(json.loads(TILES.read_text()), *read_sources(args.sources), args.seed)
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(lines))


if __name__ == "__main__":
    main()
