import json
import subprocess
import sys
from pathlib import Path

import pytest

from scrolllab import board, run

SOURCES = {
    seg: {"src": f"s3://bucket/{seg}.zarr/", "labels": f"{seg}_inklabels.zarr", "mask": f"{seg}_validation_mask.zarr"}
    for seg in board.HOLDBACKS
}
RECORD = {"villa_commit": "abc123", "card": "Tesla T4", "wall_seconds": 10.0, "cost_usd": 0.5}
SCORE = {"balanced_accuracy": 0.75, "auc": 0.8}
RUNS = ("--runs", "42@20000,ensemble@20000", "--sources", "sources.json")


@pytest.fixture
def calls(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(board, "RESULTS", tmp_path / "results" / "board.jsonl")
    (tmp_path / "sources.json").write_text(json.dumps(SOURCES))
    calls = []

    def fake(argv, check, **kwargs):
        calls.append(argv)
        if argv[0] != "uv":
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"segment": "SEG", **SCORE}) + "\n")
        seeds = (42, 43) if "--ensemble" in argv else (int(argv[argv.index("--seed") + 1]),)
        out = Path("data/runs", run.name(seeds, int(argv[argv.index("--step") + 1]), argv[argv.index("--segment") + 1]))
        out.mkdir(parents=True, exist_ok=True)
        (out / "run.json").write_text(json.dumps({**RECORD, "batch_size": 4}))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(board.subprocess, "run", fake)
    return calls


def run_board(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["board", *flags])
    board.main()


def lines():
    return [json.loads(line) for line in board.RESULTS.read_text().splitlines()]


def test_fresh_board_writes_one_line_per_segment_and_run(calls, monkeypatch):
    run_board(monkeypatch, *RUNS)
    assert len(calls) == 8
    assert lines() == [
        {"segment": seg, "seeds": seeds, "step": 20000, **RECORD, **SCORE} for seg in board.HOLDBACKS for seeds in ([42], [42, 43])
    ]
    seg = "pherc1667-w029"
    modal = ["uv", "run", "modal", "run", "scrolllab/modal_app.py", "--segment", seg, "--src", f"s3://bucket/{seg}.zarr/", "--step", "20000"]
    scorer = [sys.executable, "-m", "scrolllab.score", "--pred"]
    labels = ["--labels", f"{seg}_inklabels.zarr", "--mask", f"{seg}_validation_mask.zarr"]
    assert calls[:4] == [
        [*modal, "--seed", "42"],
        [*scorer, f"data/runs/{seg}_seed42_step20000/{seg}_seed42_step20000.tif", *labels],
        [*modal, "--ensemble"],
        [*scorer, f"data/runs/{seg}_ensemble_step20000/{seg}_ensemble_step20000.tif", *labels],
    ]


def test_run_on_board_is_skipped(calls, monkeypatch):
    run_board(monkeypatch, *RUNS)
    before = board.RESULTS.read_text()
    run_board(monkeypatch, *RUNS)
    assert len(calls) == 8
    assert board.RESULTS.read_text() == before


def test_again_replaces_lines(calls, monkeypatch):
    run_board(monkeypatch, *RUNS)
    monkeypatch.setitem(RECORD, "card", "NVIDIA L4")
    run_board(monkeypatch, *RUNS, "--again")
    assert len(calls) == 16
    assert [line["card"] for line in lines()] == ["NVIDIA L4"] * 4


def test_table_prints_one_row_per_line(calls, monkeypatch, capsys):
    run_board(monkeypatch, *RUNS)
    run_board(monkeypatch, "--table")
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 6
    assert out[:2] == ["| " + " | ".join(board.FIELDS) + " |", "|" + "---|" * len(board.FIELDS)]
    assert out[2] == "| pherc1667-w029 | [42] | 20000 | abc123 | Tesla T4 | 10.0 | 0.5 | 0.75 | 0.8 |"


@pytest.mark.parametrize("flags, used", [((), "data/holdbacks.json"), (("--sources", "sources.json"), "sources.json")])
def test_sources_default_to_data_holdbacks_json(flags, used, calls, monkeypatch):
    Path("data").mkdir()
    Path("data/holdbacks.json").write_text((Path(__file__).parents[1] / "data/holdbacks.json").read_text())
    run_board(monkeypatch, "--runs", "42@20000", *flags)
    sources = json.loads(Path(used).read_text())
    assert [call[call.index("--src") + 1] for call in calls[::2]] == [sources[s]["src"] for s in board.HOLDBACKS]
    assert [call[-4:] for call in calls[1::2]] == [
        ["--labels", sources[s]["labels"], "--mask", sources[s]["mask"]] for s in board.HOLDBACKS
    ]


@pytest.mark.parametrize(
    "flags",
    [
        ("--runs", "42", "--sources", "sources.json"),
        ("--runs", "x@1", "--sources", "sources.json"),
        ("--runs", "42@20000", "--sources", "partial.json"),
        ("--runs", "42@20000", "--sources", "nomask.json"),
        ("--sources", "sources.json"),
    ],
)
def test_bad_arguments_refused_before_any_call(flags, calls, monkeypatch):
    Path("partial.json").write_text(json.dumps({"pherc1667-w029": SOURCES["pherc1667-w029"]}))
    nomask = {"src": "s3://bucket/pherc0814-46527.zarr/", "labels": "pherc0814-46527_inklabels.zarr"}
    Path("nomask.json").write_text(json.dumps({**SOURCES, "pherc0814-46527": nomask}))
    with pytest.raises(SystemExit) as exit_info:
        run_board(monkeypatch, *flags)
    assert exit_info.value.code == 2
    assert calls == []


@pytest.mark.parametrize("program", ["uv", sys.executable])
def test_failed_call_leaves_board_unchanged(program, calls, monkeypatch):
    run_board(monkeypatch, "--runs", "42@20000", "--sources", "sources.json")
    before = board.RESULTS.read_text()
    fake = board.subprocess.run

    def failing(argv, **kwargs):
        if argv[0] == program:
            raise subprocess.CalledProcessError(1, argv)
        return fake(argv, **kwargs)

    monkeypatch.setattr(board.subprocess, "run", failing)
    with pytest.raises(subprocess.CalledProcessError):
        run_board(monkeypatch, *RUNS)
    assert board.RESULTS.read_text() == before
