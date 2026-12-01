import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile
import zarr

# Points of the scored array: the label group's /0, on the segment's 2.399 µm level-2 y,x grid (pool keeps
# level 2's y and x). DESIGN_2026-11-25 measured letters at 250-325 points on that grid.
BLOCK = 256


def check_shapes(**arrays):
    if len({a.shape for a in arrays.values()}) > 1:
        raise ValueError(" != ".join(f"{name} {a.shape}" for name, a in arrays.items()))


def rates(pos, neg):
    n_ink, n_no_ink = pos.sum(axis=-1), neg.sum(axis=-1)
    tpr = pos[..., 128:].sum(axis=-1) / n_ink
    tnr = neg[..., :128].sum(axis=-1) / n_no_ink
    auc = (pos * (np.cumsum(neg, axis=-1) - neg + neg / 2)).sum(axis=-1) / (n_ink * n_no_ink)
    return (tpr + tnr) / 2, auc


def score(pred, labels, mask):
    check_shapes(prediction=pred, labels=labels, mask=mask)
    inside = mask > 0
    ink = labels[inside] > 0
    values = pred[inside]
    n_ink, n_no_ink = int(ink.sum()), int((~ink).sum())
    if not n_ink or not n_no_ink:
        raise ValueError(f"mask holds {n_ink} ink and {n_no_ink} no-ink pixels; both must be nonzero")
    bacc, auc = rates(np.bincount(values[ink], minlength=256), np.bincount(values[~ink], minlength=256))
    return {"ink_pixels": n_ink, "no_ink_pixels": n_no_ink, "balanced_accuracy": float(bacc), "auc": float(auc)}


def bootstrap(pred, labels, mask, block=BLOCK, n=1000, seed=0):
    inside = mask > 0
    y, x = np.nonzero(inside)
    ny, nx = -(-pred.shape[0] // block), -(-pred.shape[1] // block)
    nblocks = ny * nx
    ids = (y // block) * nx + x // block
    values, ink = pred[inside].astype(np.int64), labels[inside] > 0
    kept = np.unique(ids)
    pos, neg = (np.bincount(ids[s] * 256 + values[s], minlength=nblocks * 256).reshape(nblocks, 256)[kept] for s in (ink, ~ink))
    k = len(kept)
    draws = np.random.default_rng(seed).integers(0, k, (n, k))
    weights = np.bincount((np.arange(n)[:, None] * k + draws).ravel(), minlength=n * k).reshape(n, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        resampled = np.stack(rates(weights @ pos, weights @ neg))
    lo, hi = np.nanpercentile(resampled, [2.5, 97.5], axis=-1)
    return {"bacc_lo": float(lo[0]), "bacc_hi": float(hi[0]), "auc_lo": float(lo[1]), "auc_hi": float(hi[1]), "blocks": k}


def shared(a, b):
    check_shapes(a=a, b=b)
    return int(np.count_nonzero((a > 0) & (b > 0)))


def read_zarr(path, channel=None):
    array_path = path
    if (path / ".zgroup").exists():
        array_path = path / "0"
        if channel is None:
            channel = json.loads((path / ".zattrs").read_text()).get("annotation_center_channel")
    array = np.asarray(zarr.open_array(str(array_path), mode="r")[:])
    if array.ndim == 3:
        if channel is None:
            raise ValueError(f"{path} is 3D with no annotation_center_channel; --channel is needed")
        array = array[channel]
    return array, channel


def main():
    parser = argparse.ArgumentParser(description="Score a prediction against a segment's ink labels inside a mask.")
    parser.add_argument("--pred", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--check-disjoint", type=Path, nargs=2, metavar=("SUPERVISION", "VALIDATION"))
    parser.add_argument("--channel", type=int)
    args = parser.parse_args()
    if args.check_disjoint:
        sup, val = args.check_disjoint
        print(json.dumps({"supervision": sup.name, "validation": val.name, "shared_pixels": shared(read_zarr(sup)[0], read_zarr(val)[0])}))
        return
    if not (args.pred and args.labels and args.mask):
        parser.error("--pred, --labels and --mask are required without --check-disjoint")
    segment = args.labels.name.removesuffix("_inklabels.zarr")
    mask = args.mask.name.removeprefix(f"{segment}_").removesuffix(".zarr")
    labels, channel = read_zarr(args.labels, args.channel)
    arrays = (tifffile.imread(args.pred), labels, read_zarr(args.mask, channel)[0])
    result = score(*arrays)
    print(json.dumps({"segment": segment, "mask": mask, "channel": channel, **result, **bootstrap(*arrays), "pred_sha256": hashlib.sha256(args.pred.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
