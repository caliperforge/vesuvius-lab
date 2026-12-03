import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import zarr

from scrolllab import records, run

RESULTS = Path("results/board.jsonl")
HOLDBACKS = ("pherc1667-w029", "pherc0814-46527")
PAIR = r"\d+@\d+"
RUN = re.compile(rf"(?:(\d+|ensemble|{run.TRAINED})@(\d+)|ens\(({PAIR}(?:,{PAIR})+)\))(\+tta)?(?:\+layers=(\d+)-(\d+))?")
FIELDS = ("segment", "run", "villa_commit", "card", "wall_seconds", "cost_usd", "balanced_accuracy", "auc")
RANGES = ("bacc_lo", "bacc_hi", "auc_lo", "auc_hi", "blocks")
SCORES = {"balanced_accuracy": "bacc", "auc": "auc"}


def parse(entry):
    m = RUN.fullmatch(entry)
    if not m:
        raise ValueError(entry)
    seed, step, ens, tta, a, b = m.groups()
    if ens:
        pairs, flags = tuple((int(s), int(t)) for s, t in re.findall(r"(\d+)@(\d+)", ens)), ["--ens", ens]
    elif seed == "ensemble":
        pairs, flags = ((42, int(step)), (43, int(step))), ["--step", step, "--ensemble"]
    elif seed == run.TRAINED:
        pairs, flags = ((run.TRAINED, int(step)),), ["--step", step, "--trained"]
    else:
        pairs, flags = ((int(seed), int(step)),), ["--step", step, "--seed", seed]
    layers = (int(a), int(b)) if a else None
    return pairs, bool(tta), layers, [*flags, *(["--tta"] if tta else []), *(["--layers", f"{a}-{b}"] if a else [])]


def key(segment, entry):
    pairs, tta, layers, _ = parse(entry)
    return run.name(pairs, segment, tta, layers)


def read():
    lines = [json.loads(line) for line in RESULTS.read_text().splitlines()] if RESULTS.exists() else []
    for line in lines:
        if "run" not in line:
            line["run"] = f"{line['seeds'][0]}@{line['step']}" if len(line["seeds"]) == 1 else f"ensemble@{line['step']}"
    return {key(line["segment"], line["run"]): line for line in lines}


def depth(src):
    url = re.sub(r"^s3://([^/]+)/", r"https://\1.s3.amazonaws.com/", src).rstrip("/")
    return zarr.open_array(f"{url}/2", mode="r").shape[0] // 4


def write(board):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text("".join(json.dumps(line) + "\n" for line in board.values()))


def cell(line, k):
    lo, hi = f"{SCORES.get(k)}_lo", f"{SCORES.get(k)}_hi"
    return f"{line[k]:.2f} ({line[lo]:.2f}–{line[hi]:.2f})" if lo in line else line[k]


def table(lines):
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in [FIELDS, *([cell(line, k) for k in FIELDS] for line in lines)]]
    return "\n".join([rows[0], "|" + "---|" * len(FIELDS), *rows[1:]])


def score_run(name, source):
    pred = f"data/runs/{name}/{name}.tif"
    scorer = [sys.executable, "-m", "scrolllab.score", "--pred", pred, "--labels", source["labels"], "--mask", source["mask"]]
    return json.loads(subprocess.run(scorer, check=True, capture_output=True, text=True).stdout)


def infer_and_score(segment, entry, source):
    name = key(segment, entry)
    modal = ["uv", "run", "modal", "run", "scrolllab/modal_app.py", "--segment", segment, "--src", source["src"]]
    subprocess.run([*modal, *parse(entry)[3]], check=True)
    record = records.to_board(records.read_run(Path("data/runs", name, "run.json")))
    score = score_run(name, source)
    return {"segment": segment, "run": entry} | {k: (record | score)[k] for k in FIELDS[2:] + RANGES}


def main():
    parser = argparse.ArgumentParser(description="Infer and score each run on each hold-back segment.")
    parser.add_argument("--runs")
    parser.add_argument("--sources", type=Path, default=Path("data/holdbacks.json"))
    parser.add_argument("--again", action="store_true")
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    board = read()
    if args.table:
        print(table(board.values()))
        return
    if not (args.runs or args.rescore):
        parser.error("--runs is required without --table or --rescore")
    entries = re.split(r",(?![^()]*\))", args.runs) if args.runs else []
    try:
        runs = [parse(entry) for entry in entries]
    except ValueError:
        parser.error(
            "--runs takes <seed>@<step>, ensemble@<step> or ens(<seed>@<step>,<seed>@<step>[,...]),"
            f" then +tta and +layers=<A>-<B>, got {args.runs!r}"
        )
    sources = json.loads(args.sources.read_text())
    missing = [s for s in HOLDBACKS if not {"src", "labels", "mask"} <= set(sources.get(s, ()))]
    if missing:
        parser.error(f"--sources needs src, labels and mask for {', '.join(missing)}")
    if args.rescore:
        for name, line in board.items():
            score = score_run(name, sources[line["segment"]])
            line.update({k: score[k] for k in (*SCORES, *RANGES)})
            write(board)
        return
    windows = sorted({layers for _, _, layers, _ in runs if layers})
    for segment in HOLDBACKS if windows else ():
        d = depth(sources[segment]["src"])
        bad = [f"{a}-{b}" for a, b in windows if not a < b <= d]
        if bad:
            parser.error(f"+layers={', '.join(bad)} needs A < B <= {d}, the depth of {segment}")
    for segment in HOLDBACKS:
        for entry in entries:
            name = key(segment, entry)
            if name in board and not args.again:
                continue
            board[name] = infer_and_score(segment, entry, sources[segment])
            write(board)


if __name__ == "__main__":
    main()
