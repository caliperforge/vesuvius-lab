import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import zarr

log = logging.getLogger(__name__)


def pool(src, segment, out):
    level = zarr.open_array(f"{src}/2", mode="r")
    depth, h, w = level.shape
    d = depth // 4
    if d == 0:
        raise ValueError(f"level 2 depth {depth} is under 4 slices")
    if depth % 4:
        log.warning("dropping the last %d of %d slices", depth % 4, depth)
    root = Path(out) / f"{segment}_9um.zarr"
    (root / "0").mkdir(parents=True, exist_ok=True)
    (root / ".zgroup").write_text(json.dumps({"zarr_format": 2}, indent=2))
    (root / ".zattrs").write_text(json.dumps({
        "multiscales": [{
            "version": "0.4",
            "axes": [{"name": a, "type": "space"} for a in "zyx"],
            "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]}],
        }],
    }, indent=2))
    (root / "0" / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": [d, h, w], "chunks": list(level.chunks), "dtype": level.dtype.str,
        "compressor": {"id": "blosc", "cname": "zstd", "clevel": 5, "shuffle": 1, "blocksize": 0},
        "fill_value": 0, "order": "C", "filters": None, "dimension_separator": ".",
    }, indent=2))
    dst = zarr.open_array(str(root / "0"), mode="r+")
    cy = level.chunks[1]
    for y in range(0, h, cy):
        block = np.asarray(level[:4 * d, y:y + cy]).reshape(d, 4, -1, w)
        dst[:, y:y + cy] = np.rint(block.mean(1)).astype(level.dtype)
    return root, dst.shape


def main():
    parser = argparse.ArgumentParser(description="Pool a segment's level 2 to 4x thicker z-slices.")
    parser.add_argument("--segment", required=True)
    parser.add_argument("--src", required=True, help="segment zarr: local path, https:// or s3:// URL")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    src = re.sub(r"^s3://([^/]+)/", r"https://\1.s3.amazonaws.com/", args.src)
    root, shape = pool(src, args.segment, args.out)
    print(f"{root} {shape}")


if __name__ == "__main__":
    main()
