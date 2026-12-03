import hashlib
import itertools
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scrolllab import agree, records
from tests.test_h2h import write_zarr
from tests.test_records import RUN


def write_map(path, a):
    path.mkdir()
    write_zarr(path / "map.zarr", a)
    records.write_run(path / "run.json", RUN)
    return path / "map.zarr"


def run_agree(monkeypatch, a, b, out, *flags):
    monkeypatch.setattr(sys, "argv", ["agree", "--a", str(a), "--b", str(b), "--out", str(out), *flags])
    agree.main()


@pytest.fixture
def maps(tmp_path):
    a, b = np.zeros((2, 160, 256), dtype=np.float16)
    a[:64, :64] = b[:64, :64] = 0.9
    a[:64, 64:128], b[:64, 64:128] = 0.9, 0.1
    a[:64, 128:192], b[:64, 128:192] = 0.55, 0.9
    b[150, 100] = np.nan
    return write_map(tmp_path / "a", a), write_map(tmp_path / "b", b), a, b


def test_planted_windows_get_their_verdicts(maps, tmp_path, monkeypatch):
    run_agree(monkeypatch, *maps[:2], tmp_path / "out")
    rows = pq.read_table(tmp_path / "out" / "agree.parquet").to_pylist()
    planted = {0: ("agree_ink", "both_high"), 1: ("disagree", "split"), 2: ("unsure", "near_threshold"), 9: ("unsure", "masked_out")}
    corners = itertools.product(range(0, 160, 64), range(0, 256, 64))
    expected = [(i, x, y, 64, min(64, 160 - y), *planted.get(i, ("agree_blank", "both_low"))) for i, (y, x) in enumerate(corners)]
    assert [(r["window_id"], r["x"], r["y"], r["w"], r["h"], r["verdict"], r["reason"]) for r in rows] == expected
    assert rows[-1]["h"] == 32


def test_mismatched_shapes_refused_before_writing(tmp_path, monkeypatch):
    a = write_map(tmp_path / "a", np.zeros((128, 128), dtype=np.float16))
    b = write_map(tmp_path / "b", np.zeros((128, 192), dtype=np.float16))
    with pytest.raises(ValueError, match=r"has shape \(128, 128\), .* has shape \(128, 192\)$"):
        run_agree(monkeypatch, a, b, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_run_names_both_maps_and_options(maps, tmp_path, monkeypatch):
    run_agree(monkeypatch, *maps[:2], tmp_path / "out", "--window", "32", "--threshold", "0.4", "--margin", "0.05")
    run = records.read_run(tmp_path / "out" / "run.json")
    assert run["input_hash"] == [hashlib.sha256(m.tobytes()).hexdigest() for m in maps[2:]]
    assert {k: run["options"][k] for k in ("window", "threshold", "margin")} == {"window": 32, "threshold": 0.4, "margin": 0.05}


def test_parquet_schema_is_fixed(maps, tmp_path, monkeypatch):
    run_agree(monkeypatch, *maps[:2], tmp_path / "out")
    assert pq.read_table(tmp_path / "out" / "agree.parquet").schema == pa.schema(
        [("window_id", pa.int64()), ("x", pa.int64()), ("y", pa.int64()), ("w", pa.int64()), ("h", pa.int64())]
        + [("p_a", pa.float32()), ("p_b", pa.float32()), ("verdict", pa.string()), ("reason", pa.string())]
    )
