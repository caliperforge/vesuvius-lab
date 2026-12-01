import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from scrolllab import run

RESULTS = Path("results/board.jsonl")
HOLDBACKS = ("pherc1667-w029", "pherc0814-46527")
RUN = re.compile(r"(\d+|ensemble)@(\d+)")
FIELDS = ("segment", "seeds", "step", "villa_commit", "card", "wall_seconds", "cost_usd", "balanced_accuracy", "auc")


def read():
    lines = [json.loads(line) for line in RESULTS.read_text().splitlines()] if RESULTS.exists() else []
    return {run.name(tuple(line["seeds"]), line["step"], line["segment"]): line for line in lines}


def table(lines):
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in [FIELDS, *([line[k] for k in FIELDS] for line in lines)]]
    return "\n".join([rows[0], "|" + "---|" * len(FIELDS), *rows[1:]])


def infer_and_score(segment, seeds, step, source):
    name = run.name(seeds, step, segment)
    flags = ["--ensemble"] if len(seeds) > 1 else ["--seed", str(seeds[0])]
    modal = ["uv", "run", "modal", "run", "scrolllab/modal_app.py", "--segment", segment, "--src", source["src"], "--step", str(step)]
    subprocess.run([*modal, *flags], check=True)
    record = json.loads(Path("data/runs", name, "run.json").read_text())
    pred = f"data/runs/{name}/{name}.tif"
    scorer = [sys.executable, "-m", "scrolllab.score", "--pred", pred, "--labels", source["labels"], "--mask", source["mask"]]
    score = json.loads(subprocess.run(scorer, check=True, capture_output=True, text=True).stdout)
    return {"segment": segment, "seeds": list(seeds), "step": step} | {k: (record | score)[k] for k in FIELDS[3:]}


def main():
    parser = argparse.ArgumentParser(description="Infer and score each run on each hold-back segment.")
    parser.add_argument("--runs")
    parser.add_argument("--sources", type=Path, default=Path("data/holdbacks.json"))
    parser.add_argument("--again", action="store_true")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    board = read()
    if args.table:
        print(table(board.values()))
        return
    if not args.runs:
        parser.error("--runs is required without --table")
    matches = [RUN.fullmatch(entry) for entry in args.runs.split(",")]
    if not all(matches):
        parser.error(f"--runs takes <seed>@<step> or ensemble@<step>, got {args.runs!r}")
    runs = [((42, 43) if m[1] == "ensemble" else (int(m[1]),), int(m[2])) for m in matches if m]
    sources = json.loads(args.sources.read_text())
    missing = [s for s in HOLDBACKS if not {"src", "labels", "mask"} <= set(sources.get(s, ()))]
    if missing:
        parser.error(f"--sources needs src, labels and mask for {', '.join(missing)}")
    for segment in HOLDBACKS:
        for seeds, step in runs:
            name = run.name(seeds, step, segment)
            if name in board and not args.again:
                continue
            board[name] = infer_and_score(segment, seeds, step, sources[segment])
            RESULTS.parent.mkdir(parents=True, exist_ok=True)
            RESULTS.write_text("".join(json.dumps(line) + "\n" for line in board.values()))


if __name__ == "__main__":
    main()
