import argparse
import json
import sys
from pathlib import Path

import numpy as np

from scrolllab import board, crop, score

LABELS = Path("data/labels")
REMOTE = "ink_9um"
MASKS = f"{REMOTE}/labels/aligned-scrollprizeorg-21slices"


def fetch_supervision(segment):
    name = f"{segment}_supervision_mask.zarr"
    if (LABELS / name / ".zgroup").exists():
        return
    group = f"{MASKS}/{segment}/{name}"
    entries = [e for e in crop.list_bucket_tree(crop.BUCKET, prefix=group, recursive=True) if e.type == "file"]
    if not entries:
        sys.exit(f"no supervision mask files under hf://buckets/{crop.BUCKET}/{group}")
    files = [(e, LABELS / name / e.path.removeprefix(f"{group}/")) for e in entries]
    for _, local in files:
        local.parent.mkdir(parents=True, exist_ok=True)
    crop.download_bucket_files(crop.BUCKET, files=[(e, str(local)) for e, local in files])


def check(segment):
    validation = score.read_zarr(LABELS / f"{segment}_validation_mask.zarr")[0]
    supervision = score.read_zarr(LABELS / f"{segment}_supervision_mask.zarr")[0]
    return {
        "segment": segment,
        "validation_pixels": int(np.count_nonzero(validation > 0)),
        "supervision_pixels": int(np.count_nonzero(supervision > 0)),
        "shared_pixels": score.shared(validation, supervision),
    }


def main():
    parser = argparse.ArgumentParser(description="Count the pixels each hold-back's validation and supervision masks share.")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check:
        parser.error("--check is required")
    results = []
    for segment in board.HOLDBACKS:
        fetch_supervision(segment)
        results.append(check(segment))
        print(json.dumps(results[-1]))
    if any(r["shared_pixels"] > 0 for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
