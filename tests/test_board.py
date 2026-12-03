import json
import subprocess
import sys
from pathlib import Path

import pytest
import zarr

from scrolllab import board, records, run

SOURCES = {
    seg: {"src": f"s3://bucket/{seg}.zarr/", "labels": f"{seg}_inklabels.zarr", "mask": f"{seg}_validation_mask.zarr"}
    for seg in board.HOLDBACKS
}
RECORD = {"villa_commit": "abc123", "card": "Tesla T4", "wall_seconds": 10.0, "cost_usd": 0.5}
SCORE = {"balanced_accuracy": 0.75, "auc": 0.8, "bacc_lo": 0.7, "bacc_hi": 0.8, "auc_lo": 0.7, "auc_hi": 0.9, "blocks": 12}
RUNS = ("--runs", "42@20000,ensemble@20000", "--sources", "sources.json")
DEPTHS = {SOURCES["pherc1667-w029"]["src"]: 30, SOURCES["pherc0814-46527"]["src"]: 20}


@pytest.fixture
def calls(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(board, "RESULTS", tmp_path / "results" / "board.jsonl")
    monkeypatch.setattr(board, "depth", DEPTHS.__getitem__)
    (tmp_path / "sources.json").write_text(json.dumps(SOURCES))
    calls = []

    def fake(argv, check, **kwargs):
        calls.append(argv)
        if argv[0] != "uv":
            return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"segment": "SEG", **SCORE}) + "\n")

        def flag(name):
            return argv[argv.index(name) + 1]

        if "--ens" in argv:
            pairs = tuple(tuple(map(int, pair.split("@"))) for pair in flag("--ens").split(","))
        elif "--trained" in argv:
            pairs = ((run.TRAINED, int(flag("--step"))),)
        else:
            step = int(flag("--step"))
            pairs = ((42, step), (43, step)) if "--ensemble" in argv else ((int(flag("--seed")), step),)
        layers = tuple(map(int, flag("--layers").split("-"))) if "--layers" in argv else None
        out = Path("data/runs", run.name(pairs, flag("--segment"), "--tta" in argv, layers))
        out.mkdir(parents=True, exist_ok=True)
        records.write_run(out / "run.json", records.from_board({**RECORD, "checkpoint": "a.pth", "input_hash": "0" * 64, "batch_size": 4}))
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(board.subprocess, "run", fake)
    return calls


def run_board(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["board", *flags])
    board.main()


def lines():
    return [json.loads(line) for line in board.RESULTS.read_text().splitlines()]


def drop_ranges(start=0):
    rows = lines()
    rows[start:] = [{k: v for k, v in line.items() if k not in board.RANGES} for line in rows[start:]]
    board.RESULTS.write_text("".join(json.dumps(line) + "\n" for line in rows))
    return rows


def test_fresh_board_writes_one_line_per_segment_and_run(calls, monkeypatch):
    run_board(monkeypatch, *RUNS)
    assert len(calls) == 8
    assert lines() == [
        {"segment": seg, "run": entry, **RECORD, **SCORE} for seg in board.HOLDBACKS for entry in ("42@20000", "ensemble@20000")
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
    drop_ranges(3)
    run_board(monkeypatch, "--table")
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 6
    assert out[:2] == ["| " + " | ".join(board.FIELDS) + " |", "|" + "---|" * len(board.FIELDS)]
    assert out[2] == "| pherc1667-w029 | 42@20000 | abc123 | Tesla T4 | 10.0 | 0.5 | 0.75 (0.70–0.80) | 0.80 (0.70–0.90) |"
    assert out[5] == "| pherc0814-46527 | ensemble@20000 | abc123 | Tesla T4 | 10.0 | 0.5 | 0.75 | 0.8 |"


def test_rescore_fills_ranges_with_scorer_calls_only(calls, monkeypatch):
    run_board(monkeypatch, *RUNS)
    old = drop_ranges()
    calls.clear()
    run_board(monkeypatch, "--rescore", "--sources", "sources.json")
    assert [call[0] for call in calls] == [sys.executable] * 4
    assert lines() == [line | SCORE for line in old]


@pytest.mark.parametrize(
    "entry, flags, name",
    [
        ("42@75000+tta", ["--step", "75000", "--seed", "42", "--tta"], "seed42_step75000_tta"),
        ("42@75000+layers=4-17", ["--step", "75000", "--seed", "42", "--layers", "4-17"], "seed42_step75000_layers4-17"),
        ("ensemble@75000+tta+layers=0-20", ["--step", "75000", "--ensemble", "--tta", "--layers", "0-20"], "ensemble_step75000_tta_layers0-20"),
        (
            "ens(42@20000,42@75000,43@20000,43@75000)",
            ["--ens", "42@20000,42@75000,43@20000,43@75000"],
            "ens_42-20000_42-75000_43-20000_43-75000",
        ),
        ("no0814@5000", ["--step", "5000", "--trained"], "no0814_step5000"),
    ],
)
def test_run_options_reach_modal(entry, flags, name, calls, monkeypatch):
    run_board(monkeypatch, "--runs", entry, "--sources", "sources.json")
    seg = "pherc1667-w029"
    assert calls[0][calls[0].index("--src") + 2:] == flags
    assert calls[1][4] == f"data/runs/{seg}_{name}/{seg}_{name}.tif"
    assert [line["run"] for line in lines()] == [entry, entry]


def test_options_get_their_own_lines(calls, monkeypatch):
    run_board(monkeypatch, "--runs", "42@75000,ensemble@75000", "--sources", "sources.json")
    run_board(monkeypatch, "--runs", "42@75000,42@75000+tta,ens(42@75000,43@75000)", "--sources", "sources.json")
    assert len(calls) == 12
    assert all("--tta" in call for call in calls[8::2])
    assert [(line["segment"], line["run"]) for line in lines()] == [
        *((seg, entry) for seg in board.HOLDBACKS for entry in ("42@75000", "ensemble@75000")),
        *((seg, "42@75000+tta") for seg in board.HOLDBACKS),
    ]


@pytest.mark.parametrize("seeds, entry", [([42], "42@20000"), ([42, 43], "ensemble@20000")])
def test_legacy_line_is_skipped_and_tabled(seeds, entry, calls, monkeypatch, capsys):
    board.RESULTS.parent.mkdir()
    board.RESULTS.write_text(json.dumps({"segment": "pherc1667-w029", "seeds": seeds, "step": 20000, **RECORD, **SCORE}) + "\n")
    run_board(monkeypatch, "--runs", entry, "--sources", "sources.json")
    assert [call[call.index("--segment") + 1] for call in calls[::2]] == ["pherc0814-46527"]
    run_board(monkeypatch, "--table")
    assert capsys.readouterr().out.splitlines()[2] == (
        f"| pherc1667-w029 | {entry} | abc123 | Tesla T4 | 10.0 | 0.5 | 0.75 (0.70–0.80) | 0.80 (0.70–0.90) |"
    )


def test_depth_reads_pooled_level_2(tmp_path, monkeypatch):
    zarr.create_array(str(tmp_path / "src" / "2"), shape=(10, 3, 3), chunks=(4, 3, 3), dtype="uint8", zarr_format=2)
    assert board.depth(str(tmp_path / "src") + "/") == 2
    opened = []
    monkeypatch.setattr(board.zarr, "open_array", lambda url, mode: opened.append(url) or zarr.zeros((8,)))
    assert board.depth("s3://bkt/a/SEG.zarr/") == 2
    assert opened == ["https://bkt.s3.amazonaws.com/a/SEG.zarr/2"]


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
        ("--runs", "42@75000+foo", "--sources", "sources.json"),
        ("--runs", "ens(42@20000)", "--sources", "sources.json"),
        ("--runs", "42@75000+layers=4", "--sources", "sources.json"),
        ("--runs", "ens(42@20000,x@1)", "--sources", "sources.json"),
        ("--runs", "42@20000,42@75000+layers=4-21", "--sources", "sources.json"),
        ("--runs", "42@75000+layers=17-4", "--sources", "sources.json"),
        ("--runs", "42@75000+layers=4-4", "--sources", "sources.json"),
        ("--runs", "42@20000", "--sources", "partial.json"),
        ("--runs", "42@20000", "--sources", "nomask.json"),
        ("--sources", "sources.json"),
        ("--rescore", "--sources", "partial.json"),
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


@pytest.mark.parametrize(
    "program, flags", [("uv", RUNS), (sys.executable, RUNS), (sys.executable, ("--rescore", "--sources", "sources.json"))]
)
def test_failed_call_leaves_board_unchanged(program, flags, calls, monkeypatch):
    run_board(monkeypatch, "--runs", "42@20000", "--sources", "sources.json")
    before = board.RESULTS.read_text()
    fake = board.subprocess.run

    def failing(argv, **kwargs):
        if argv[0] == program:
            raise subprocess.CalledProcessError(1, argv)
        return fake(argv, **kwargs)

    monkeypatch.setattr(board.subprocess, "run", failing)
    with pytest.raises(subprocess.CalledProcessError):
        run_board(monkeypatch, *flags)
    assert board.RESULTS.read_text() == before
