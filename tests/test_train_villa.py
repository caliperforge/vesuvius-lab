import json
from pathlib import Path

import pytest

from scrolllab import train_villa

SOURCES = json.loads((Path(__file__).parents[1] / "data/bank/sources.json").read_text())


def block(scroll, names):
    return {
        "segments_path": "/data/ink", "segments": names, "surface_volume_paths": {s: f"/data/{s}.zarr" for s in names},
        "volume_scale": 0, "sampling_scroll": scroll,
        "sampling_physical_segment_keys": {s: s for s in names}, "sampling_representation_keys": {s: "2um" for s in names},
    }


VILLA = {
    "batch_size": 64, "num_iterations": 78125, "save_every": 5000, "sampling_audit_every": 200, "out_dir": "/runs/villa",
    "fixed_scroll_prior": {"target_batch_counts": {"0139": 29, "1667": 22, "Paris4": 11, "0814": 2}},
    "datasets": [
        *(block(scroll, [s for s in SOURCES if s.startswith(prefix)])
          for scroll, prefix in (("0139", "pherc0139"), ("1667", "pherc1667"), ("Paris4", "phercparis4"))),
        block("0814", ["pherc0814-46527"]),
        block("0139", ["w035", "w039", "w040", "w041", "w044"]),
    ],
}
KEYS = ("segments", "surface_volume_paths", "sampling_physical_segment_keys", "sampling_representation_keys")


def test_config_leaves_out_0814_while_sources_lists_it():
    assert train_villa.EXCLUDED in SOURCES
    segments = train_villa.segments(SOURCES)
    config = train_villa.config(VILLA, segments, "/vol/villa_no0814/full", "/v2/ink_9um")
    for key in KEYS:
        assert sorted(s for b in config["datasets"] for s in b[key]) == segments
    assert [b["sampling_scroll"] for b in config["datasets"]] == ["0139", "1667", "Paris4"]
    assert config["fixed_scroll_prior"]["target_batch_counts"] == {"0139": 29, "1667": 22, "Paris4": 11}
    assert config["batch_size"] == 62
    assert config["out_dir"] == "/vol/villa_no0814/full"
    assert {b["segments_path"] for b in config["datasets"]} == {"/v2/ink_9um"}
    assert config["datasets"][0]["surface_volume_paths"]["pherc0139-w016"] == "/vol/pherc0139-w016/pherc0139-w016_9um.zarr"
    assert (config["num_iterations"], config["save_every"]) == (78125, 5000)
    assert (VILLA["batch_size"], len(VILLA["datasets"])) == (64, 5)


def test_config_refuses_list_holding_0814():
    with pytest.raises(ValueError, match=train_villa.EXCLUDED):
        train_villa.config(VILLA, [*train_villa.segments(SOURCES), train_villa.EXCLUDED], "/out", "/labels")


def test_split_is_seeded_and_leaves_out_0814():
    segments = train_villa.segments(SOURCES)
    held = train_villa.split(segments, 0)
    assert (len(segments), len(held)) == (23, 3)
    assert set(held) <= set(segments)
    assert train_villa.EXCLUDED not in held
    assert held == sorted(held) == train_villa.split(segments, 0)
    assert train_villa.split(segments, 1) != held


def test_choose_scores_only_held_segments_once_by_mean_auc():
    held = train_villa.split(train_villa.segments(SOURCES), 0)
    table = {(5000, s): v for s, v in zip(held, (0.9, 0.5, 0.5))} | {(10000, s): 0.7 for s in held}
    calls = []
    step, means = train_villa.choose([5000, 10000], held, lambda k, s: calls.append((k, s)) or table[k, s])
    assert sorted(calls) == sorted(table)
    assert step == 10000
    assert means == pytest.approx({5000: 1.9 / 3, 10000: 0.7})


def test_choose_refuses_held_holding_0814():
    held = [*train_villa.split(train_villa.segments(SOURCES), 0), train_villa.EXCLUDED]
    with pytest.raises(ValueError, match=train_villa.EXCLUDED):
        train_villa.choose([5000], held, lambda k, s: pytest.fail("scored before refusing"))


def dry_run(tmp_path, monkeypatch, seconds_per_step):
    clock = [0.0]

    def sleep(seconds):
        clock[0] += seconds
        (tmp_path / "sampling_observed.json").write_text(json.dumps({"training_step_completed": int(clock[0] / seconds_per_step)}))

    monkeypatch.setattr(train_villa.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(train_villa.time, "sleep", sleep)
    return train_villa.measure(tmp_path, 78125)


def test_measure_returns_projection_under_24_hours(tmp_path, monkeypatch, capsys):
    assert dry_run(tmp_path, monkeypatch, 1.0) == pytest.approx((1.0, 78125 / 3600))
    assert capsys.readouterr().out == "1.000 s/step, 21.7 GPU-hours projected for 78125 steps\n"


def test_measure_refuses_projection_over_24_hours(tmp_path, monkeypatch, capsys):
    with pytest.raises(RuntimeError, match="26.0 GPU-hours"):
        dry_run(tmp_path, monkeypatch, 1.2)
    assert capsys.readouterr().out == "1.200 s/step, 26.0 GPU-hours projected for 78125 steps\n"


def test_measure_refuses_run_that_adds_no_steps(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="inf GPU-hours"):
        dry_run(tmp_path, monkeypatch, 10**6)
