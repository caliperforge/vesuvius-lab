import json
import re
from pathlib import Path

import numpy as np
import pytest
import zarr

from scrolllab import modal_app

SOURCE = "s3://bkt/SEG.zarr/2/"


def corrupt_level(path):
    path.mkdir()
    (path / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": [4, 32, 32], "chunks": [4, 16, 16], "dtype": "|u1",
        "compressor": {"id": "blosc", "cname": "zstd", "clevel": 5, "shuffle": 1, "blocksize": 0},
        "fill_value": 0, "order": "C", "filters": None, "dimension_separator": ".",
    }))
    data = np.arange(4 * 32 * 32, dtype=np.uint8).reshape(4, 32, 32)
    zarr.open_array(str(path), mode="r+")[:] = data
    chunk = path / "0.1.0"
    good = chunk.read_bytes()
    chunk.write_bytes(good[: len(good) // 2])
    return data, chunk, good


def stub_cp(monkeypatch, payload):
    calls = []

    def cp(args, check):
        calls.append(args)
        Path(args[-1]).write_bytes(payload)

    monkeypatch.setattr(modal_app.subprocess, "run", cp)
    return calls


def test_fetch_resyncs_corrupt_chunk(tmp_path, monkeypatch):
    data, chunk, good = corrupt_level(tmp_path / "2")
    calls = stub_cp(monkeypatch, good)
    modal_app._resync(SOURCE, str(tmp_path / "2"))
    assert calls == [["aws", "s3", "cp", "--no-sign-request", f"{SOURCE}0.1.0", str(chunk)]]
    np.testing.assert_array_equal(zarr.open_array(str(tmp_path / "2"), mode="r")[:], data)


def test_fetch_refuses_chunk_corrupt_after_two_resyncs(tmp_path, monkeypatch):
    _, chunk, _ = corrupt_level(tmp_path / "2")
    calls = stub_cp(monkeypatch, chunk.read_bytes())
    with pytest.raises(RuntimeError, match=re.escape(str(chunk))):
        modal_app._resync(SOURCE, str(tmp_path / "2"))
    assert len(calls) == 2
