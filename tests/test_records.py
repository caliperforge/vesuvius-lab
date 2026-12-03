import json
import re

import pytest

from scrolllab import records

RUN = {
    "model": "villa hybrid_3d2d",
    "checkpoint": ["a.pth", "b.pth"],
    "commit": "abc123",
    "input_hash": "0" * 64,
    "options": {"run": "ensemble@75000"},
    "seconds": 30.0,
    "cost": 1.5,
    "note": "rerun after OOM",
}
BOARD = {"villa_commit": "abc123", "checkpoint": "a.pth", "input_hash": "0" * 64, "card": "Tesla T4", "wall_seconds": 10.0, "cost_usd": 0.5, "batch_size": 4}


@pytest.mark.parametrize("record", [RUN, {k: v for k, v in RUN.items() if k != "note"}, RUN | {"cost": None}, RUN | {"input_hash": ["0" * 64, "1" * 64]}])
def test_record_round_trips(record, tmp_path):
    records.write_run(tmp_path / "run.json", record)
    assert records.read_run(tmp_path / "run.json") == record


@pytest.mark.parametrize(
    "bad, match",
    [
        ({k: v for k, v in RUN.items() if k != "cost"}, "lacks cost"),
        (RUN | {"seconds": "30"}, "holds seconds as str"),
        (RUN | {"note": 3}, "holds note as int"),
        (RUN | {"input_hash": 3}, "holds input_hash as int"),
        (RUN | {"card": "Tesla T4"}, "holds card, not a Run field"),
    ],
)
def test_bad_record_refused_on_write_and_read(bad, match, tmp_path):
    path = tmp_path / "run.json"
    with pytest.raises(ValueError, match=rf"^{re.escape(str(path))} {match}"):
        records.write_run(path, bad)
    assert not path.exists()
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match=rf"^{re.escape(str(path))} {match}"):
        records.read_run(path)


def test_board_keys_survive_from_board_and_back(tmp_path):
    records.write_run(tmp_path / "run.json", records.from_board(BOARD))
    run = records.read_run(tmp_path / "run.json")
    assert (run["model"], run["checkpoint"], run["input_hash"]) == ("villa hybrid_3d2d", "a.pth", "0" * 64)
    assert records.to_board(run) == {k: v for k, v in BOARD.items() if k not in ("checkpoint", "input_hash")}
