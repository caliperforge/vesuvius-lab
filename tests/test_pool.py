import json
import logging
import sys

import numpy as np
import pytest
import zarr

from scrolllab import pool


def make_source(path, depth):
    rng = np.random.default_rng(0)
    for level, (h, w) in {"0": (36, 28), "2": (9, 7)}.items():
        arr = zarr.create_array(
            str(path / level), shape=(depth, h, w), chunks=(4, 4, 4), dtype="uint8", zarr_format=2
        )
        arr[:] = rng.integers(0, 256, (depth, h, w), dtype=np.uint8)
    return zarr.open_array(str(path / "2"), mode="r")


def test_pool_means_groups_of_four(tmp_path, caplog):
    level2 = make_source(tmp_path / "src", 10)
    with caplog.at_level(logging.WARNING):
        root, shape = pool.pool(str(tmp_path / "src"), "SEG", tmp_path / "out")
    assert root == tmp_path / "out" / "SEG_9um.zarr"
    assert "dropping the last 2 of 10 slices" in caplog.text
    out = zarr.open_array(str(root / "0"), mode="r")
    expected = np.rint(np.asarray(level2[:8]).reshape(2, 4, 9, 7).mean(1)).astype(np.uint8)
    assert shape == out.shape == (2, 9, 7)
    np.testing.assert_array_equal(out[:], expected)
    assert (out.dtype, out.chunks) == (level2.dtype, level2.chunks)
    assert json.loads((root / ".zgroup").read_text()) == {"zarr_format": 2}
    assert json.loads((root / ".zattrs").read_text())["multiscales"][0]["datasets"] == [
        {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1, 1, 1]}]}
    ]


def test_pool_refuses_under_four_slices(tmp_path):
    make_source(tmp_path / "src", 3)
    with pytest.raises(ValueError, match="depth 3"):
        pool.pool(str(tmp_path / "src"), "SEG", tmp_path / "out")
    assert not (tmp_path / "out" / "SEG_9um.zarr" / "0" / ".zarray").exists()


def test_main_writes_local_source(tmp_path, monkeypatch, capsys):
    make_source(tmp_path / "src", 8)
    monkeypatch.setattr(
        sys, "argv", ["pool", "--segment", "SEG", "--src", str(tmp_path / "src"), "--out", str(tmp_path / "out")]
    )
    pool.main()
    assert capsys.readouterr().out == f"{tmp_path / 'out' / 'SEG_9um.zarr'} (2, 9, 7)\n"


def test_main_rewrites_s3_to_https(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pool, "pool", lambda *a: calls.append(a) or (tmp_path, (1, 1, 1)))
    monkeypatch.setattr(sys, "argv", ["pool", "--segment", "SEG", "--src", "s3://bkt/a/SEG.zarr", "--out", "o"])
    pool.main()
    assert calls[0][0] == "https://bkt.s3.amazonaws.com/a/SEG.zarr"
