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
    (path / ".".join("0" * array.ndim)).write_bytes(array.tobytes())
    return path


def write_group(path, array, attrs):
    path.mkdir()
    (path / ".zgroup").write_text(json.dumps({"zarr_format": 2}))
    (path / ".zattrs").write_text(json.dumps(attrs))
    write_zarr(path / "0", array)
    return path


def stack(center):
    array = np.repeat((1 - center)[None], 21, axis=0)
    array[10] = center
    return array


def score_groups(tmp_path, monkeypatch, capsys, mask, attrs, *flags):
    tifffile.imwrite(tmp_path / "pred.tif", PERFECT)
    labels = write_group(tmp_path / "SEG_inklabels.zarr", stack(LABELS), attrs)
    mask = write_group(tmp_path / "SEG_validation_mask.zarr", mask, attrs)
    monkeypatch.setattr(
        sys, "argv", ["score", "--pred", str(tmp_path / "pred.tif"), "--labels", str(labels), "--mask", str(mask), *flags]
    )
    score.main()
    [line] = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    return [line[k] for k in ("channel", "ink_pixels", "no_ink_pixels", "balanced_accuracy", "auc")]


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
        "channel": None,
        "ink_pixels": 4,
        "no_ink_pixels": 4,
        "balanced_accuracy": 1.0,
        "auc": 1.0,
        "bacc_lo": 1.0,
        "bacc_hi": 1.0,
        "auc_lo": 1.0,
        "auc_hi": 1.0,
        "blocks": 1,
        "pred_sha256": hashlib.sha256((tmp_path / "pred.tif").read_bytes()).hexdigest(),
    }]


def noisy(spread):
    rng = np.random.default_rng(0)
    labels = (rng.random(spread.shape) < 0.3).astype(np.uint8)
    pred = np.clip(labels * 100.0 + 78 + rng.normal(0, 1, spread.shape) * spread, 0, 255).astype(np.uint8)
    return pred, labels, np.ones_like(labels)


def test_bootstrap_range_contains_point_score():
    pred, labels, mask = noisy(np.full((1024, 1024), 60.0))
    point, ranges = score.score(pred, labels, mask), score.bootstrap(pred, labels, mask)
    assert ranges["bacc_lo"] <= point["balanced_accuracy"] <= ranges["bacc_hi"]
    assert ranges["auc_lo"] <= point["auc"] <= ranges["auc_hi"]
    assert ranges["blocks"] == 16


def test_bootstrap_perfect_prediction_range_is_one():
    ranges = score.bootstrap(PERFECT, LABELS, MASK)
    assert [ranges[k] for k in ("bacc_lo", "bacc_hi", "auc_lo", "auc_hi")] == [1.0] * 4


def test_bootstrap_same_seed_same_range():
    pred, labels, mask = noisy(np.full((1024, 1024), 60.0))
    assert score.bootstrap(pred, labels, mask, seed=7) == score.bootstrap(pred, labels, mask, seed=7)


def test_block_range_wider_than_pixel_range():
    rng = np.random.default_rng(1)
    pred, labels, mask = noisy(np.kron(rng.uniform(10, 150, (8, 8)), np.ones((128, 128))))
    ranges = score.bootstrap(pred, labels, mask)
    pixel = [
        score.score(pred.ravel()[i], labels.ravel()[i], mask.ravel()[i])["auc"]
        for i in (rng.integers(0, pred.size, pred.size) for _ in range(20))
    ]
    lo, hi = np.percentile(pixel, [2.5, 97.5])
    assert ranges["auc_hi"] - ranges["auc_lo"] > 5 * (hi - lo)


def test_cli_scores_group_on_center_channel(tmp_path, monkeypatch, capsys):
    assert score_groups(tmp_path, monkeypatch, capsys, stack(MASK), {"annotation_center_channel": 10}) == [10, 4, 4, 1.0, 1.0]


def test_cli_channel_picks_labels_and_mask_slice(tmp_path, monkeypatch, capsys):
    mask = stack(MASK)
    mask[3] = 1
    flags = ("--channel", "3")
    assert score_groups(tmp_path, monkeypatch, capsys, mask, {"annotation_center_channel": 10}, *flags) == [3, 8, 8, 0.0, 0.0]


def test_cli_refuses_3d_group_without_channel(tmp_path, monkeypatch, capsys):
    with pytest.raises(ValueError, match="SEG_inklabels.zarr is 3D with no annotation_center_channel; --channel is needed"):
        score_groups(tmp_path, monkeypatch, capsys, stack(MASK), {})
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("missing", ["--pred", "--labels", "--mask"])
def test_cli_refuses_missing_path(missing, monkeypatch):
    flags = {"--pred": "p.tif", "--labels": "SEG_inklabels.zarr", "--mask": "SEG_validation_mask.zarr"}
    del flags[missing]
    monkeypatch.setattr(sys, "argv", ["score", *(x for kv in flags.items() for x in kv)])
    with pytest.raises(SystemExit) as exit_info:
        score.main()
    assert exit_info.value.code == 2
