import argparse
import hashlib
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zarr

from scrolllab import records

SCHEMA = pa.schema(
    [("window_id", pa.int64()), ("x", pa.int64()), ("y", pa.int64()), ("w", pa.int64()), ("h", pa.int64())]
    + [("p_a", pa.float32()), ("p_b", pa.float32()), ("verdict", pa.string()), ("reason", pa.string())]
)


def verdict(p_a, p_b, threshold, margin):
    if np.isnan(p_a) or np.isnan(p_b):
        return "unsure", "masked_out"
    if abs(p_a - threshold) < margin or abs(p_b - threshold) < margin:
        return "unsure", "near_threshold"
    if p_a >= threshold and p_b >= threshold:
        return "agree_ink", "both_high"
    if p_a < threshold and p_b < threshold:
        return "agree_blank", "both_low"
    return "disagree", "split"


def agree(A, B, window, threshold, margin):
    rows = []
    for y in range(0, A.shape[0], window):
        for x in range(0, A.shape[1], window):
            a, b = (m[y : y + window, x : x + window].astype(np.float32) for m in (A, B))
            p_a, p_b = a.mean(), b.mean()
            rows.append((len(rows), x, y, a.shape[1], a.shape[0], p_a, p_b, *verdict(p_a, p_b, threshold, margin)))
    return pa.table({name: [row[i] for row in rows] for i, name in enumerate(SCHEMA.names)}, schema=SCHEMA)


def read(path):
    return np.asarray(zarr.open_array(str(path), mode="r")[:]), records.read_run(path.parent / "run.json")


def main():
    parser = argparse.ArgumentParser(description="Tabulate, window by window, where two probability maps agree.")
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=0.1)
    args = parser.parse_args()
    start = time.monotonic()
    (A, run_a), (B, run_b) = read(args.a), read(args.b)
    if A.shape != B.shape or A.ndim != 2:
        raise ValueError(f"{args.a} has shape {A.shape}, {args.b} has shape {B.shape}")
    table = agree(A, B, args.window, args.threshold, args.margin)
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, check=True, capture_output=True, text=True)
    args.out.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, args.out / "agree.parquet")
    records.write_run(args.out / "run.json", {
        "model": "scrolllab.agree",
        "checkpoint": [run_a["checkpoint"], run_b["checkpoint"]],
        "commit": git.stdout.strip(),
        "input_hash": [hashlib.sha256(m.tobytes()).hexdigest() for m in (A, B)],
        "options": {"window": args.window, "threshold": args.threshold, "margin": args.margin, "a": str(args.a), "b": str(args.b)}
        | {"models": [run_a["model"], run_b["model"]]},
        "seconds": time.monotonic() - start,
        "cost": 0,
    })


if __name__ == "__main__":
    main()
