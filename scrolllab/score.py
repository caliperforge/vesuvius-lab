import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tifffile
import zarr


def check_shapes(**arrays):
    if len({a.shape for a in arrays.values()}) > 1:
        raise ValueError(" != ".join(f"{name} {a.shape}" for name, a in arrays.items()))


def score(pred, labels, mask):
    check_shapes(prediction=pred, labels=labels, mask=mask)
    inside = mask > 0
    ink = labels[inside] > 0
    values = pred[inside]
    n_ink, n_no_ink = int(ink.sum()), int((~ink).sum())
    if not n_ink or not n_no_ink:
        raise ValueError(f"mask holds {n_ink} ink and {n_no_ink} no-ink pixels; both must be nonzero")
    called = values >= 128
    tpr = (called & ink).sum() / n_ink
    tnr = (~called & ~ink).sum() / n_no_ink
    pos = np.bincount(values[ink], minlength=256)
    neg = np.bincount(values[~ink], minlength=256)
    auc = (pos * (np.cumsum(neg) - neg + neg / 2)).sum() / (n_ink * n_no_ink)
    return {"ink_pixels": n_ink, "no_ink_pixels": n_no_ink, "balanced_accuracy": float((tpr + tnr) / 2), "auc": float(auc)}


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
    result = score(tifffile.imread(args.pred), labels, read_zarr(args.mask, channel)[0])
    print(json.dumps({"segment": segment, "mask": mask, "channel": channel, **result, "pred_sha256": hashlib.sha256(args.pred.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
