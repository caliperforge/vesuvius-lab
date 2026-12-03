import hashlib
import importlib
import json
import os
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import modal
import numpy as np
import pytest
import zarr

from scrolllab import chunks, h2h, modal_app, run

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


def raw_level(path, filters=None):
    path.mkdir()
    (path / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": [4, 32, 32], "chunks": [4, 16, 16], "dtype": "|u1", "compressor": None,
        "fill_value": 0, "order": "C", "filters": filters, "dimension_separator": ".",
    }))
    data = np.arange(4 * 32 * 32, dtype=np.uint8).reshape(4, 32, 32)
    for y in range(2):
        for x in range(2):
            (path / f"0.{y}.{x}").write_bytes(data[:, y * 16:(y + 1) * 16, x * 16:(x + 1) * 16].tobytes())
    chunk = path / "0.1.0"
    chunk.write_bytes(chunk.read_bytes()[:-1])
    return chunk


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
    assert not (tmp_path / "2" / ".checked").exists()


def test_resync_writes_checked_and_skips_check_while_count_matches(tmp_path, monkeypatch):
    _, chunk, good = corrupt_level(tmp_path / "2")
    chunk.write_bytes(good)
    assert modal_app._resync(SOURCE, str(tmp_path / "2")) == (4, 0, 0)
    assert (tmp_path / "2" / ".checked").read_text() == "4"
    monkeypatch.setattr(chunks, "bad", lambda root: pytest.fail("checked again"))
    assert modal_app._resync(SOURCE, str(tmp_path / "2")) == (4, 0, 0)


def test_resync_checks_again_when_chunk_count_changes(tmp_path, monkeypatch):
    _, chunk, good = corrupt_level(tmp_path / "2")
    chunk.write_bytes(good)
    modal_app._resync(SOURCE, str(tmp_path / "2"))
    chunk.unlink()
    checked = []
    monkeypatch.setattr(chunks, "bad", lambda root: checked.append(root) or [])
    assert modal_app._resync(SOURCE, str(tmp_path / "2")) == (3, 0, 0)
    assert checked == [str(tmp_path / "2")]
    assert (tmp_path / "2" / ".checked").read_text() == "3"


def test_bad_returns_only_truncated_chunk_through_32_workers(tmp_path, monkeypatch):
    _, chunk, _ = corrupt_level(tmp_path / "2")
    workers = []

    def spy(max_workers):
        workers.append(max_workers)
        return ThreadPoolExecutor(max_workers)

    monkeypatch.setattr(chunks, "ThreadPoolExecutor", spy)
    assert chunks.bad(tmp_path / "2") == [chunk]
    assert workers == [32]


def test_bad_returns_only_truncated_raw_chunk(tmp_path):
    chunk = raw_level(tmp_path / "2")
    assert chunks.bad(tmp_path / "2") == [chunk]


def test_bad_refuses_zarray_with_filters(tmp_path):
    raw_level(tmp_path / "2", [{"id": "delta", "dtype": "|u1"}])
    with pytest.raises(ValueError, match=re.escape(str(tmp_path / "2" / ".zarray"))):
        chunks.bad(tmp_path / "2")


def test_input_hash_digests_sorted_paths_and_bytes_then_reads_cache(tmp_path):
    root = tmp_path / "seg_9um.zarr"
    (root / "0").mkdir(parents=True)
    files = {".zgroup": b"{}", "0/0.0.0": b"chunk", "0/.zarray": b"meta"}
    for rel, data in files.items():
        (root / rel).write_bytes(data)
    expected = hashlib.sha256(b"".join(rel.encode() + files[rel] for rel in sorted(files))).hexdigest()
    assert modal_app._input_hash(str(root)) == expected
    assert Path(f"{root}.sha256").read_text() == expected
    (root / "0/0.0.0").write_bytes(b"changed")
    assert modal_app._input_hash(str(root)) == expected


def train_main(tmp_path, monkeypatch, steps):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/h2h_b").mkdir(parents=True)
    (tmp_path / "data/holdbacks.json").write_text(json.dumps({"pherc0814-46527": {"src": "s3://bkt/c.zarr"}}))
    (tmp_path / "data/h2h_b/tiles.json").write_text(json.dumps({"segment": "pherc0814-46527"}))
    calls, events, runs = [], [], []

    def starmap(inputs):
        calls.append(list(inputs))
        for _ in calls[-1]:
            yield events.append("fetch")

    def tiny_run(*args):
        events.append("tiny_run")
        runs.append(args)
        return "probs", {}

    monkeypatch.setattr(modal_app, "tiny_steps", SimpleNamespace(remote=lambda train: steps))
    monkeypatch.setattr(modal_app, "fetch", SimpleNamespace(starmap=starmap))
    monkeypatch.setattr(modal_app, "tiny_run", SimpleNamespace(remote=tiny_run))
    monkeypatch.setattr(modal_app.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="abc\n"))
    monkeypatch.setattr(h2h, "write_stage", lambda *a: None)
    modal_app.main(train="pherc0139-a=s3://bkt/a.zarr,pherc1667-b=s3://bkt/b.zarr", contest="b")
    return calls, events, runs


def test_train_fetches_all_segments_in_one_starmap_before_tiny_run(tmp_path, monkeypatch):
    calls, events, runs = train_main(tmp_path, monkeypatch, 0)
    assert calls == [[
        ("pherc0139-a", "s3://bkt/a.zarr/2/", "/vol/pherc0139-a/pherc0139-a.zarr/2", ()),
        ("pherc1667-b", "s3://bkt/b.zarr/2/", "/vol/pherc1667-b/pherc1667-b.zarr/2", ()),
        ("pherc0814-46527", "s3://bkt/c.zarr/2/", "/vol/pherc0814-46527/pherc0814-46527.zarr/2", ()),
    ]]
    assert events == ["fetch", "fetch", "fetch", "tiny_run"]
    assert runs[0][-1] == 0


def test_train_skips_training_when_checkpoint_exists(tmp_path, monkeypatch):
    calls, events, runs = train_main(tmp_path, monkeypatch, 1200)
    assert calls == [[("pherc0814-46527", "s3://bkt/c.zarr/2/", "/vol/pherc0814-46527/pherc0814-46527.zarr/2", ())]]
    assert events == ["fetch", "tiny_run"]
    assert runs[0][-1] == 1200


def test_villa_full_writes_train_json(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/bank").mkdir(parents=True)
    srcs = {s: {"src": f"s3://bkt/{s}.zarr"} for s in ("pherc1667-b", "pherc0814-46527", "pherc0139-a")}
    (tmp_path / "data/bank/sources.json").write_text(json.dumps(srcs))
    trained = []
    monkeypatch.setattr(modal_app, "fetch", SimpleNamespace(starmap=list))
    monkeypatch.setattr(modal_app, "villa_train", SimpleNamespace(remote=lambda segs, dry: trained.append((segs, dry)) or 7200.0))
    modal_app.main(villa="full")
    assert trained == [(["pherc0139-a", "pherc1667-b"], False)]
    assert json.loads((tmp_path / "data/villa_no0814/train.json").read_text()) == {
        "segments": ["pherc0139-a", "pherc1667-b"], "seconds": 7200.0, "cost": run.cost("T4", 7200.0),
    }


def test_villa_dry_puts_labels_and_output_on_v2_volume_and_never_commits(tmp_path, monkeypatch):
    block = {
        "segments_path": "/data/ink", "segments": ["pherc0139-a", "pherc1667-b"], "sampling_scroll": "0139",
        "sampling_physical_segment_keys": {"pherc0139-a": "a", "pherc1667-b": "b"},
        "sampling_representation_keys": {"pherc0139-a": "2um", "pherc1667-b": "2um"},
    }
    villa = {"num_iterations": 78125, "fixed_scroll_prior": {"target_batch_counts": {"0139": 29}}, "datasets": [block]}
    (tmp_path / "villa.json").write_text(json.dumps(villa))
    labels, out = tmp_path / "ink_9um", tmp_path / "villa_no0814/dry"
    out.mkdir(parents=True)
    (out / "sampling_observed.json").write_text(json.dumps({"training_step_completed": 400}))
    fetched, measured, terminated = [], [], []

    def fetch_labels(seg, root):
        fetched.append((seg, root))
        root.mkdir(parents=True)

    def volume_commit():
        raise AssertionError("committed /vol")

    monkeypatch.setattr(modal_app, "V2", str(tmp_path))
    monkeypatch.setattr(modal_app, "TRAIN_CONFIG", str(tmp_path / "villa.json"))
    monkeypatch.setattr(modal_app, "VOLUME", SimpleNamespace(commit=volume_commit))
    monkeypatch.setattr(modal_app.tiny, "fetch_labels", fetch_labels)
    monkeypatch.setattr(modal_app.subprocess, "Popen", lambda *a, **k: SimpleNamespace(terminate=lambda: terminated.append(1)))
    monkeypatch.setattr(modal_app.train_villa, "measure", lambda out, n: measured.append((out, n)) or (1.0, 21.7))
    assert modal_app.villa_train.local(["pherc0139-a", "pherc1667-b"], True) == (1.0, 21.7)
    assert not (out / "sampling_observed.json").exists()
    assert fetched == [("pherc0139-a", labels / "pherc0139-a"), ("pherc1667-b", labels / "pherc1667-b")]
    config = json.loads((out / "config.json").read_text())
    assert [b["segments_path"] for b in config["datasets"]] == [str(labels)]
    assert config["out_dir"] == str(out)
    assert (measured, terminated) == ([(out, 78125)], [1])


def test_follow_commits_after_each_new_or_rewritten_checkpoint_and_raises_on_nonzero_exit(tmp_path, monkeypatch):
    events, ckpt = [], tmp_path / "ckpt_005000.pth"
    polls = iter([None, None, None, 1])
    steps = iter([lambda: ckpt.write_bytes(b"a"), lambda: None, lambda: os.utime(ckpt, (1, 1))])
    monkeypatch.setattr(modal_app.time, "sleep", lambda s: events.append(f"sleep {s}") or next(steps)())
    monkeypatch.setattr(modal_app, "VOLUME", SimpleNamespace(commit=lambda: events.append("commit")))
    proc = SimpleNamespace(poll=lambda: next(polls), returncode=1, args=["train"])
    with pytest.raises(subprocess.CalledProcessError):
        modal_app._follow(proc, tmp_path)
    assert events == ["sleep 60", "commit", "sleep 60", "sleep 60", "commit", "commit"]


def test_tiny_run_declares_three_hours_and_32_gb(monkeypatch):
    declared, function = {}, modal.App.function

    def spy(self, **kwargs):
        decorate = function(self, **kwargs)

        def record(f):
            declared[f.__name__] = kwargs
            return decorate(f)

        return record

    monkeypatch.setattr(modal.App, "function", spy)
    importlib.reload(modal_app)
    assert (declared["tiny_run"]["timeout"], declared["tiny_run"]["memory"]) == (10800, 32768)


def test_villa_train_mounts_v2_volume_beside_scrolls(monkeypatch):
    declared, function, from_name, named = {}, modal.App.function, modal.Volume.from_name, []

    def spy(self, **kwargs):
        decorate = function(self, **kwargs)

        def record(f):
            declared[f.__name__] = kwargs
            return decorate(f)

        return record

    monkeypatch.setattr(modal.App, "function", spy)
    monkeypatch.setattr(modal.Volume, "from_name", lambda name, **kw: named.append((name, kw)) or from_name(name, **kw))
    importlib.reload(modal_app)
    assert ("scrolls-v2", {"create_if_missing": True, "version": 2}) in named
    assert declared["villa_train"]["volumes"] == {"/vol": modal_app.VOLUME, "/v2": modal_app.V2_VOLUME}
