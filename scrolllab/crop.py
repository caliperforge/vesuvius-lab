import argparse
import json
import tempfile
from datetime import date
from pathlib import Path

import huggingface_hub
import numpy as np
import tifffile
from huggingface_hub import download_bucket_files, list_bucket_tree

BUCKET = "scrollprize/datasets"


def plan(shape, chunks, window):
    y0, x0, h, w = window
    if y0 < 0 or x0 < 0 or h <= 0 or w <= 0 or y0 + h > shape[1] or x0 + w > shape[2]:
        raise ValueError(f"window {tuple(window)} does not fit shape {tuple(shape)}")
    cz, cy, cx = chunks
    sy, sx = y0 // cy * cy, x0 // cx * cx
    ey = min(-(-(y0 + h) // cy) * cy, shape[1])
    ex = min(-(-(x0 + w) // cx) * cx, shape[2])
    keys = [
        f"{z}.{y}.{x}"
        for z in range(-(-shape[0] // cz))
        for y in range(sy // cy, -(-ey // cy))
        for x in range(sx // cx, -(-ex // cx))
    ]
    return (sy, sx, ey - sy, ex - sx), keys


def fetch(segment, level, window, out_dir):
    seg_id = segment.rsplit("/", 1)[-1]
    seg_root = f"ink/{segment}"
    root = f"{seg_root}/{seg_id}.zarr/{level}"
    tifs = [f"{seg_id}_inklabels.tif", f"{seg_id}_supervision_mask.tif"]
    out = Path(out_dir)
    (out / "0").mkdir(parents=True, exist_ok=True)
    written = []

    def put(name, meta):
        written.append(out / name)
        written[-1].write_text(json.dumps(meta, indent=2))

    with tempfile.TemporaryDirectory() as tmp:
        download_bucket_files(
            BUCKET,
            files=[(f"{root}/.zarray", f"{tmp}/.zarray"), *((f"{seg_root}/{n}", f"{tmp}/{n}") for n in tifs)],
            raise_on_missing_files=True,
        )
        zarray = json.loads(Path(tmp, ".zarray").read_text())
        snapped, keys = plan(zarray["shape"], zarray["chunks"], window)
        y0, x0, h, w = snapped
        level_h, level_w = zarray["shape"][1:]

        tif_sizes = {}
        for name in tifs:
            tif = tifffile.imread(Path(tmp, name))
            tif_sizes[name] = list(tif.shape[:2])
            rows = np.arange(y0, y0 + h) * tif.shape[0] // level_h
            cols = np.arange(x0, x0 + w) * tif.shape[1] // level_w
            tifffile.imwrite(out / name, tif[np.ix_(rows, cols)])
            written.append(out / name)

    put(".zgroup", {"zarr_format": 2})
    put(".zattrs", {
        "multiscales": [{
            "version": "0.4",
            "axes": [{"name": a, "type": "space"} for a in "zyx"],
            "datasets": [{"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]}],
        }],
    })
    put("0/.zarray", zarray | {"shape": [zarray["shape"][0], h, w]})

    present = {f.path: f for f in list_bucket_tree(BUCKET, prefix=root)}
    _, cy, cx = zarray["chunks"]
    pairs = []
    for key in keys:
        z, y, x = map(int, key.split("."))
        local = out / "0" / f"{z}.{y - y0 // cy}.{x - x0 // cx}"
        if f"{root}/{key}" in present and not local.exists():
            pairs.append((present[f"{root}/{key}"], str(local)))
    download_bucket_files(BUCKET, files=pairs)
    written += [Path(local) for _, local in pairs]

    put("crop.json", {
        "source": f"hf://buckets/{BUCKET}/{root}",
        "level": level,
        "window": list(snapped),
        "window_level0": [v * 2**level for v in snapped],
        "tif_sizes": tif_sizes,
        "huggingface_hub": huggingface_hub.__version__,
        "fetched": date.today().isoformat(),
    })
    return snapped, len(pairs), sum(p.stat().st_size for p in written)


def main():
    parser = argparse.ArgumentParser(description="Fetch a chunk-aligned crop of one segment level.")
    parser.add_argument("--segment", required=True)
    parser.add_argument("--level", type=int, required=True)
    parser.add_argument("--window", type=lambda s: tuple(map(int, s.split(","))), required=True, help="y0,x0,h,w")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    snapped, count, size = fetch(args.segment, args.level, args.window, args.out)
    print(f"window {snapped}, {count} chunks, {size} bytes")


if __name__ == "__main__":
    main()
