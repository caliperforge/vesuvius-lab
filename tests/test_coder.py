import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scrolllab import board, coder, h2h, modal_app, models

CONST = "import numpy as np\n\ndef detect(crop):\n    return np.full({}, {})\n"
BRIGHT = "def detect(crop):\n    return crop[0, 96:160:4, 96:160:4] / 255\n"
DARK = "def detect(crop):\n    return 1 - crop[0, 96:160:4, 96:160:4] / 255\n"
ZEROS = [np.zeros((16, 16))] * 2


def practice():
    crop = np.full((2, 256, 256), 50, np.uint8)
    crop[:, :, :128] = 200
    labels = np.zeros((64, 64), np.uint8)
    labels[:, :32] = 1
    truth = h2h.truth(labels, {"y": 0, "x": 0}, 64)
    return coder.Tiles([crop, crop], [labels, labels], [np.ones_like(labels)] * 2, [truth, truth])


def stub(monkeypatch, *replies):
    answers = iter(replies)
    monkeypatch.setattr(modal_app, "sandbox", SimpleNamespace(remote=lambda code, crops: [modal_app._detect(code, c) for c in crops]))
    monkeypatch.setattr(models, "ask", lambda *a, **k: (next(answers), {}))


def test_folds_are_scroll_prefixes_and_practice_excludes_graded_scroll():
    srcs = json.loads((Path(__file__).parents[1] / "data/bank/sources.json").read_text())
    assert coder.folds(srcs) == sorted({s.split("-")[0] for s in srcs}) == ["pherc0139", "pherc0814", "pherc1667", "phercparis4"]
    for fold in coder.folds(srcs):
        practice, graded = coder.split(srcs, fold)
        assert graded and {s.split("-")[0] for s in graded} == {fold}
        assert fold not in {s.split("-")[0] for s in practice}
        assert sorted([*practice, *graded]) == sorted(srcs)


def test_reply_that_runs_becomes_v1_with_parent_and_score(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stub(monkeypatch, {"code": CONST.format((16, 16), 0.5), "note": "flat"})
    assert coder.run_pass("pherc0139", 0, None, ZEROS, practice(), "m", [1, 1], "api")[:2] == (1, 0.5)
    assert (tmp_path / "detectors/pherc0139/v1.py").read_text() == CONST.format((16, 16), 0.5)
    assert json.loads((tmp_path / "detectors/pherc0139/v1.json").read_text()) == {"parent": None, "auc": 0.5, "note": "flat"}


def test_v2_is_kept_only_on_strictly_higher_auc(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    codes = [CONST.format((16, 16), 0.5), DARK, CONST.format((16, 16), 0.9), BRIGHT]
    stub(monkeypatch, *({"code": c, "note": str(i)} for i, c in enumerate(codes)))
    coder.passes("pherc0139", 4, practice(), "m", [1, 1], "api")
    assert sorted(p.name for p in (tmp_path / "detectors/pherc0139").iterdir()) == ["v1.json", "v1.py", "v2.json", "v2.py"]
    assert (tmp_path / "detectors/pherc0139/v2.py").read_text() == BRIGHT
    assert json.loads((tmp_path / "detectors/pherc0139/v2.json").read_text()) == {"parent": 1, "auc": 1.0, "note": "3"}


def test_detect_kills_infinite_loop_and_refuses_socket():
    crop = np.zeros((2, 256, 256), np.uint8)
    with pytest.raises(RuntimeError):
        modal_app._detect("def detect(crop):\n    while True:\n        pass\n", crop, limit=1)
    with pytest.raises(RuntimeError, match="socket is refused"):
        modal_app._detect("import socket\n\ndef detect(crop):\n    return crop\n", crop)


@pytest.mark.parametrize("reply", [
    {"code": CONST.format((8, 8), 0.5), "note": ""},
    {"code": CONST.format((16, 16), 1.5), "note": ""},
    {"code": "def detect(crop):\n    raise ValueError\n", "note": ""},
    None,
])
def test_bad_grid_or_missing_reply_writes_no_file(tmp_path, monkeypatch, reply):
    monkeypatch.chdir(tmp_path)
    stub(monkeypatch, reply)
    assert coder.run_pass("pherc0139", 0, None, ZEROS, practice(), "m", [1, 1], "api") == (0, None, ZEROS)
    assert not (tmp_path / "detectors").exists()


@pytest.fixture
def loaded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    srcs = {s: {"src": f"s3://bkt/{s}.zarr"} for s in ("pherc0139-a", "pherc0139-b", "pherc1667-c", "phercparis4-d")}
    (tmp_path / "sources.json").write_text(json.dumps(srcs))
    calls = []
    monkeypatch.setattr(coder, "load", lambda srcs, seed: calls.append(sorted(srcs)) or practice())
    monkeypatch.setattr(modal_app, "app", SimpleNamespace(run=contextlib.nullcontext))
    return calls


def main(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["coder", "--fold", "pherc0139", "--price", "1,1", "--bank-sources", "sources.json", *argv])
    coder.main()


def test_only_final_loads_graded_segments_and_grades_once(tmp_path, monkeypatch, loaded):
    stub(monkeypatch, {"code": BRIGHT, "note": "bright"})
    main(monkeypatch, "--passes", "1")
    assert loaded == [["pherc1667-c", "phercparis4-d"]]
    main(monkeypatch, "--final")
    assert loaded[1:] == [["pherc0139-a", "pherc0139-b"]]
    assert json.loads((tmp_path / "results/coder/pherc0139.json").read_text())["auc"] == 1.0
    with pytest.raises(SystemExit):
        main(monkeypatch, "--final")
    assert len(loaded) == 2


def test_final_refuses_fold_with_no_kept_version(monkeypatch, loaded):
    with pytest.raises(SystemExit):
        main(monkeypatch, "--final")
    assert loaded == []


def test_crops_are_uint8_view_wide_and_under_2_5_mm(monkeypatch):
    labels = np.zeros((640, 640), np.uint8)
    labels[:, :320] = 1
    layers = []
    monkeypatch.setattr(board, "depth", {"s3://a": 3, "s3://b": 2}.get)
    monkeypatch.setattr(h2h, "read_bank", lambda srcs, l: layers.append(l) or ({s: (labels, np.ones_like(labels)) for s in srcs}, []))
    monkeypatch.setattr(h2h, "open_levels", lambda srcs: {s: np.full((12, 640, 640), 7, np.uint8) for s in srcs})
    data = coder.load({"pherc0139-a": "s3://a", "pherc1667-b": "s3://b"}, 0)
    assert layers == [(0, 2)] and len(data.crops) == 60
    for crop in data.crops:
        assert crop.dtype == np.uint8 and crop.shape == (2, 256, 256)
        assert crop.shape[2] * 2.399 < 2500
