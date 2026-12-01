import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
import zarr

from scrolllab import h2h, run, score

SHAPE = (3072, 3072)
RECORD = {"villa_commit": "abc123", "card": "Tesla T4", "wall_seconds": 10.0, "cost_usd": 0.5}
ARM_C = {"43@75000": ("pherc1667-w029_seed43_step75000", (43,)), "ensemble@75000": ("pherc1667-w029_ensemble_step75000", (42, 43))}


def write_zarr(path, a):
    zarr.create_array(str(path), shape=a.shape, chunks=a.shape, dtype=a.dtype, zarr_format=2, overwrite=True)[:] = a


def run_h2h(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["h2h", *flags])
    h2h.main()


def windows(a, tiles):
    return [a[t["y"] : t["y"] + 256, t["x"] : t["x"] + 256] for t in tiles["tiles"]]


def read_tiles():
    return json.loads(Path("data/h2h/tiles.json").read_text())


@pytest.fixture
def labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    labels = (rng.random(SHAPE) < np.where(np.arange(SHAPE[1]) < SHAPE[1] // 2, 0.3, 0.02)).astype(np.uint8)
    Path("data").mkdir()
    sources = {"src": "s3://bucket/w029.zarr/", "labels": "labels.zarr", "mask": "mask.zarr"}
    Path("data/holdbacks.json").write_text(json.dumps({h2h.SEGMENT: sources}))
    write_zarr("labels.zarr", labels)
    write_zarr("mask.zarr", np.ones(SHAPE, np.uint8))
    return labels


@pytest.fixture
def preds(labels, monkeypatch):
    run_h2h(monkeypatch, "tiles")
    rng = np.random.default_rng(1)
    preds = {}
    for name, _ in ARM_C.values():
        out = Path("data/runs", name)
        out.mkdir(parents=True)
        preds[name] = (labels * 100 + rng.integers(0, 156, SHAPE)).astype(np.uint8)
        tifffile.imwrite(out / f"{name}.tif", preds[name])
        (out / "run.json").write_text(json.dumps(RECORD))
    return preds


def test_same_seed_picks_same_tiles_inside_mask(labels, monkeypatch):
    mask = np.ones(SHAPE, np.uint8)
    mask[1000:1100] = 0
    write_zarr("mask.zarr", mask)
    picks = []
    for seed in (0, 0, 1):
        run_h2h(monkeypatch, "tiles", "--seed", str(seed))
        picks.append(read_tiles())
    first = picks[0]
    assert first == picks[1]
    assert first["tiles"] != picks[2]["tiles"]
    assert {k: first[k] for k in ("segment", "seed", "size", "shape")} == {"segment": h2h.SEGMENT, "seed": 0, "size": 256, "shape": list(SHAPE)}
    assert len(first["tiles"]) == 40
    assert sum(t["label_share"] > 0.10 for t in first["tiles"]) == 20
    for i, (t, m, lab) in enumerate(zip(first["tiles"], windows(mask, first), windows(labels, first))):
        assert t["y"] % 64 == t["x"] % 64 == 0
        assert m.shape == (256, 256) and m.all()
        assert t["label_share"] == (lab > 0).mean()
        assert all(abs(t["y"] - u["y"]) >= 256 or abs(t["x"] - u["x"]) >= 256 for u in first["tiles"][:i])


def test_too_small_mask_refused(labels, monkeypatch):
    mask = np.zeros(SHAPE, np.uint8)
    mask[:1024, :1024] = 1
    write_zarr("mask.zarr", mask)
    with pytest.raises(ValueError, match=r"mask holds \d+ tiles with label_share > 0.1 and 0 at or below"):
        run_h2h(monkeypatch, "tiles")
    assert not Path("data/h2h/tiles.json").exists()


def test_arm_c_output_parses_as_stage_contract(preds, monkeypatch):
    name = ARM_C["ensemble@75000"][0]
    tifffile.imwrite(Path("data/runs", name, f"{name}.tif"), np.zeros((3072, 3000), np.uint8))
    with pytest.raises(ValueError, match=r"has shape \(3072, 3000\), not tiles.json's \(3072, 3072\)"):
        run_h2h(monkeypatch, "crop")
    assert not Path("data/h2h", ARM_C["43@75000"][0]).exists()
    tifffile.imwrite(Path("data/runs", name, f"{name}.tif"), preds[name])
    run_h2h(monkeypatch, "crop")
    tiles = read_tiles()
    for entry, (name, seeds) in ARM_C.items():
        probs, record = h2h.read_stage(Path("data/h2h", name), 40)
        assert np.array_equal(np.rint(probs.astype(np.float32) * 255), np.stack(windows(preds[name], tiles)))
        assert record == {
            "model": "villa hybrid_3d2d",
            "checkpoint": [run.checkpoint(seed, 75000) for seed in seeds],
            "commit": "abc123",
            "input_hash": hashlib.sha256(Path("data/runs", name, f"{name}.tif").read_bytes()).hexdigest(),
            "options": {"run": entry},
            "seconds": 10.0,
            "cost": 0.5,
        }


@pytest.mark.parametrize(
    "n, value, dtype, drop, match",
    [
        (40, 0.5, "float16", "cost", "lacks cost"),
        (40, 0.5, "float32", None, "is float32, not float16"),
        (39, 0.5, "float16", None, r"has shape \(39, 256, 256\), not \(40, 256, 256\)"),
        (40, 1.5, "float16", None, r"outside \[0, 1\]"),
        (40, -0.5, "float16", None, r"outside \[0, 1\]"),
        (40, np.nan, "float16", None, r"outside \[0, 1\]"),
    ],
)
def test_contract_reader_refuses_bad_map_or_record(n, value, dtype, drop, match, tmp_path):
    write_zarr(tmp_path / "map.zarr", np.full((n, 256, 256), value, dtype))
    (tmp_path / "run.json").write_text(json.dumps({k: 0 for k in h2h.KEYS if k != drop}))
    with pytest.raises(ValueError, match=match):
        h2h.read_stage(tmp_path, 40)


def test_score_range_contains_point_score(preds, labels, monkeypatch):
    run_h2h(monkeypatch, "crop")
    run_h2h(monkeypatch, "score")
    lines = json.loads(Path("results/h2h.json").read_text())
    run_h2h(monkeypatch, "score")
    assert json.loads(Path("results/h2h.json").read_text()) == lines
    assert [line["arm"] for line in lines] == sorted(name for name, _ in ARM_C.values())
    tiles = read_tiles()
    truth = np.hstack(windows(labels, tiles)), np.ones((256, 40 * 256), np.uint8)
    for line in lines:
        assert line["auc_lo"] <= line["auc"] <= line["auc_hi"]
        assert line["bacc_lo"] <= line["balanced_accuracy"] <= line["bacc_hi"]
        assert line["blocks"] == 40
        assert {k: line[k] for k in ("model", "seconds", "cost")} == {"model": "villa hybrid_3d2d", "seconds": 10.0, "cost": 0.5}
        expected = score.score(np.hstack(windows(preds[line["arm"]], tiles)), *truth)
        assert {k: line[k] for k in expected} == expected


def test_table_prints_one_row_per_arm(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    ranges = {"bacc_lo": 0.7, "bacc_hi": 0.8, "auc_lo": 0.7, "auc_hi": 0.9, "blocks": 40}
    lines = [
        {"arm": arm, "model": "m", "seconds": 10.0, "cost": 0.5, "balanced_accuracy": 0.75, "auc": 0.8, **ranges}
        for arm in ("a", "b")
    ]
    Path("results").mkdir()
    Path("results/h2h.json").write_text(json.dumps(lines))
    run_h2h(monkeypatch, "score", "--table")
    assert capsys.readouterr().out.splitlines() == [
        "| arm | model | seconds | cost | balanced_accuracy | auc |",
        "|---|---|---|---|---|---|",
        "| a | m | 10.0 | 0.5 | 0.75 (0.70–0.80) | 0.80 (0.70–0.90) |",
        "| b | m | 10.0 | 0.5 | 0.75 (0.70–0.80) | 0.80 (0.70–0.90) |",
    ]
