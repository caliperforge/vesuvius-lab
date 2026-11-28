import hashlib
import json
import sys

import numpy as np
import pytest
import tifffile

from scrolllab import score

LABELS = np.array([[1, 1, 0, 0]] * 4, np.uint8)
MASK = np.zeros((4, 4), np.uint8)
MASK[1:3] = 1
PERFECT = np.where(LABELS > 0, 255, 0).astype(np.uint8)


def write_zarr(path, array):
    path.mkdir()
    (path / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": array.shape, "chunks": array.shape, "dtype": "|u1", "compressor": None,
        "fill_value": 0, "order": "C", "filters": None, "dimension_separator": ".",
    }))
    (path / "0.0").write_bytes(array.tobytes())
    return path


def test_perfect_prediction_scores_one():
    assert score.score(PERFECT, LABELS, MASK) == {"ink_pixels": 4, "no_ink_pixels": 4, "balanced_accuracy": 1.0, "auc": 1.0}


def test_inverted_prediction_scores_zero():
    result = score.score(255 - PERFECT, LABELS, MASK)
    assert (result["balanced_accuracy"], result["auc"]) == (0.0, 0.0)


def test_pixels_outside_mask_do_not_count():
    pred = np.random.default_rng(0).integers(0, 4, (4, 4), dtype=np.uint8) * 85
    result = score.score(pred, LABELS, MASK)
    inside = MASK > 0
    pos, neg = pred[inside & (LABELS > 0)].astype(int), pred[inside & (LABELS == 0)].astype(int)
    assert result["auc"] == pytest.approx(((np.sign(pos[:, None] - neg[None, :]) + 1) / 2).mean())
    pred[~inside], labels = 255 - pred[~inside], LABELS.copy()
    labels[~inside] = 1 - labels[~inside]
    assert score.score(pred, labels, MASK) == result


def test_mask_without_ink_refused():
    mask = np.zeros((4, 4), np.uint8)
    mask[:, 2:] = 1
    with pytest.raises(ValueError, match="mask holds 0 ink and 8 no-ink pixels"):
        score.score(PERFECT, LABELS, mask)


def test_shape_mismatch_refused():
    with pytest.raises(ValueError, match=r"prediction \(4, 3\) != labels \(4, 4\)"):
        score.score(PERFECT[:, :3], LABELS, MASK)


def test_check_disjoint_counts_shared_pixels(tmp_path, monkeypatch, capsys):
    a, b = np.zeros((4, 4), np.uint8), np.zeros((4, 4), np.uint8)
    a[0], b[:, 0], b[0, 1:3] = 1, 2, 1
    sup, val = write_zarr(tmp_path / "SEG_supervision.zarr", a), write_zarr(tmp_path / "SEG_validation.zarr", b)
    monkeypatch.setattr(sys, "argv", ["score", "--check-disjoint", str(sup), str(val)])
    score.main()
    out = capsys.readouterr().out.splitlines()
    assert [json.loads(line) for line in out] == [
        {"supervision": "SEG_supervision.zarr", "validation": "SEG_validation.zarr", "shared_pixels": 3}
    ]


def test_cli_prints_one_json_line(tmp_path, monkeypatch, capsys):
    tifffile.imwrite(tmp_path / "pred.tif", PERFECT)
    labels = write_zarr(tmp_path / "SEG_inklabels.zarr", LABELS)
    mask = write_zarr(tmp_path / "SEG_validation_mask.zarr", MASK)
    monkeypatch.setattr(
        sys, "argv", ["score", "--pred", str(tmp_path / "pred.tif"), "--labels", str(labels), "--mask", str(mask)]
    )
    score.main()
    out = capsys.readouterr().out.splitlines()
    assert [json.loads(line) for line in out] == [{
        "segment": "SEG",
        "mask": "validation_mask",
        "ink_pixels": 4,
        "no_ink_pixels": 4,
        "balanced_accuracy": 1.0,
        "auc": 1.0,
        "pred_sha256": hashlib.sha256((tmp_path / "pred.tif").read_bytes()).hexdigest(),
    }]


@pytest.mark.parametrize("missing", ["--pred", "--labels", "--mask"])
def test_cli_refuses_missing_path(missing, monkeypatch):
    flags = {"--pred": "p.tif", "--labels": "SEG_inklabels.zarr", "--mask": "SEG_validation_mask.zarr"}
    del flags[missing]
    monkeypatch.setattr(sys, "argv", ["score", *(x for kv in flags.items() for x in kv)])
    with pytest.raises(SystemExit) as exit_info:
        score.main()
    assert exit_info.value.code == 2
