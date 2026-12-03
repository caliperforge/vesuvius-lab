import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

from scrolllab import board, h2h, modal_app, models, render, score

C = h2h.CONTESTS["a"]
SAMPLE = 4
DETECTORS = Path("detectors")
RESULTS = Path("results/coder")
CODE_SCHEMA = {
    "type": "object",
    "properties": {"code": {"type": "string"}, "note": {"type": "string"}},
    "required": ["code", "note"],
    "additionalProperties": False,
}
TASK = (
    "Write a Python module whose detect(crop) finds ink on a carbonized papyrus scroll from a CT scan. crop is a uint8 array of shape"
    " (layers, {view}, {view}): one flattened scroll surface per depth layer, brighter is denser. Return a {grid} x {grid} array of ink"
    " probabilities in [0, 1] for the centre {size} x {size} square at rows and columns {start}-{end}: cell [i][j] covers its rows"
    " {cell}i-{cell}i+{last} and columns {cell}j-{cell}j+{last}. The module may import only numpy and scipy and gets {seconds} s of CPU"
    " per crop. A version is kept only when it raises the AUC over the practice tiles."
)


class Tiles(NamedTuple):
    crops: list
    labels: list
    masks: list
    truths: list


def folds(srcs):
    return sorted({s.split("-")[0] for s in srcs})


def split(srcs, fold):
    return {s: v for s, v in srcs.items() if s.split("-")[0] != fold}, {s: v for s, v in srcs.items() if s.split("-")[0] == fold}


def load(srcs, seed):
    d = min(board.depth(src) for src in srcs.values())
    arrays, _ = h2h.read_bank(srcs, (0, d))
    levels = h2h.open_levels(srcs)
    tiles = h2h.pick(arrays, seed, C)
    crops = [np.rint(render.window(levels[t["segment"]], t, 0, d, C.size, C.view)).astype(np.uint8) for t in tiles]
    cut = [[np.asarray(a[t["y"] : t["y"] + C.size, t["x"] : t["x"] + C.size]) for a in arrays[t["segment"]]] for t in tiles]
    truths = [h2h.truth(arrays[t["segment"]][0], t, C.size) for t in tiles]
    return Tiles(crops, [c[0] for c in cut], [c[1] for c in cut], truths)


def evaluate(code, data):
    try:
        grids = [h2h.read_grid({"grid": g}) for g in modal_app.sandbox.remote(code, data.crops)]
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return None
    grids = [g for g in grids if g is not None]
    if len(grids) < len(data.crops):
        return None
    k = C.size // h2h.GRID
    pred = np.hstack([np.rint(np.repeat(np.repeat(g, k, 0), k, 1) * 255).astype(np.uint8) for g in grids])
    return score.score(pred, np.hstack(data.labels), np.hstack(data.masks))["auc"], grids


def rescore(fold, n, data):
    result = evaluate((DETECTORS / fold / f"v{n}.py").read_text(), data)
    if result is None:
        raise RuntimeError(f"{DETECTORS / fold}/v{n}.py fails on these tiles")
    return result


def latest(fold):
    return max((int(p.stem[1:]) for p in (DETECTORS / fold).glob("v*.py")), default=0)


def prompt(code, auc, grids, data):
    start, cell = (C.view - C.size) // 2, C.size // h2h.GRID
    task = TASK.format(
        view=C.view, grid=h2h.GRID, size=C.size, start=start, end=start + C.size - 1, cell=cell, last=cell - 1, seconds=modal_app.CPU_SECONDS
    )
    errors = [float(np.abs(g - t).mean()) for g, t in zip(grids, data.truths)]
    parts = [task, f"Current detector, practice AUC {auc:.4f}:\n{code}" if code else "Current detector: none yet."]
    for i in np.argsort(errors)[::-1][:SAMPLE]:
        crop = data.crops[i]
        square = crop[:, start : start + C.size, start : start + C.size].reshape(len(crop), h2h.GRID, cell, h2h.GRID, cell).mean((2, 4))
        parts.append(
            f"Practice tile {i}, mean |grid - truth| {errors[i]:.3f}. Mean of each {cell} x {cell} cell of the square, per layer:\n"
            f"{json.dumps(np.rint(square).astype(int).tolist())}\nDetector grid:\n{json.dumps(np.round(grids[i], 2).tolist())}\n"
            f"True grid (share of ink pixels):\n{json.dumps(np.round(data.truths[i], 2).tolist())}"
        )
    parts.append("Reply with the whole new module as code and one line on what it changes as note.")
    return "\n\n".join(parts)


def run_pass(fold, n, auc, grids, data, model, price, backend):
    code = (DETECTORS / fold / f"v{n}.py").read_text() if n else ""
    content = [{"type": "text", "text": prompt(code, auc, grids, data)}]
    answer, _ = models.ask(model, content, CODE_SCHEMA, backend=backend, price=price, stage=f"coder/{fold}")
    if answer is None:
        return n, auc, grids
    result = evaluate(answer["code"], data)
    if result is None or auc is not None and result[0] <= auc:
        return n, auc, grids
    out = DETECTORS / fold
    out.mkdir(parents=True, exist_ok=True)
    (out / f"v{n + 1}.py").write_text(answer["code"])
    (out / f"v{n + 1}.json").write_text(json.dumps({"parent": n or None, "auc": result[0], "note": answer["note"]}))
    return n + 1, *result


def passes(fold, count, data, model, price, backend):
    n = latest(fold)
    auc, grids = rescore(fold, n, data) if n else (None, [np.zeros((h2h.GRID, h2h.GRID))] * len(data.crops))
    for i in range(count):
        n, auc, grids = run_pass(fold, n, auc, grids, data, model, price, backend)
        print(f"pass {i + 1}: v{n}, practice AUC {auc}")


def main():
    parser = argparse.ArgumentParser(description="Have a model write an ink detector and keep each version that raises its practice AUC.")
    parser.add_argument("--fold", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--passes", type=int)
    mode.add_argument("--final", action="store_true")
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument("--price", required=True, type=lambda s: [float(v) for v in s.split(",")], help="USD per million input,output tokens")
    parser.add_argument("--backend", choices=["api", "sdk", "auto"], default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--bank-sources", type=Path, default=Path("data/bank/sources.json"))
    args = parser.parse_args()
    srcs = {s: v["src"] for s, v in json.loads(args.bank_sources.read_text()).items()}
    if args.fold not in folds(srcs):
        parser.error(f"--fold takes one of {', '.join(folds(srcs))}, got {args.fold!r}")
    if len(args.price) != 2:
        parser.error(f"--price takes <in>,<out>, got {args.price}")
    practice, graded = split(srcs, args.fold)
    out, n = RESULTS / f"{args.fold}.json", latest(args.fold)
    if args.final and out.exists():
        parser.error(f"{out} exists: each fold is graded once")
    if args.final and not n:
        parser.error(f"{DETECTORS / args.fold} holds no kept version")
    with modal_app.app.run():
        if args.final:
            auc, _ = rescore(args.fold, n, load(graded, args.seed))
            RESULTS.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"version": n, "auc": auc, "segments": sorted(graded), "seed": args.seed}))
        else:
            passes(args.fold, args.passes, load(practice, args.seed), args.model, args.price, args.backend)


if __name__ == "__main__":
    main()
