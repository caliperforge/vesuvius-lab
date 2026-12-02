import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zarr

from scrolllab import crop, h2h, score, tiny
from tests.test_records import RUN

SHAPE = (256, 512)
TILES = {"shape": list(SHAPE), "size": 64, "view": 256, "tiles": [{"y": y, "x": x} for y in range(0, SHAPE[0], 64) for x in range(0, SHAPE[1], 64)]}
SEGMENT = "phercparis4-w07"
NAMES = (f"{SEGMENT}_inklabels.zarr", f"{SEGMENT}_supervision_mask.zarr")
REMOTE = f"ink_9um/labels/aligned-scrollprizeorg-21slices/{SEGMENT}"


def planted(seed):
    rng = np.random.default_rng(seed)
    labels = np.kron(rng.random((8, 16)) < 0.4, np.ones((32, 32))).astype(np.uint8)
    z, y, x = np.indices((tiny.DEPTH + 4, *SHAPE))
    texture = np.where((z + y + x) % 2, 40, -40) * labels
    volume = np.clip(128 + texture + rng.normal(0, 10, z.shape), 0, 255).astype(np.uint8)
    return volume, labels


@pytest.fixture(scope="module")
def predicted():
    data = {segment: (*planted(seed), np.ones(SHAPE, np.uint8)) for seed, segment in enumerate(("s1-a", "s2-b"))}
    net, steps = tiny.train(data, steps=30, seconds=60, seed=0, device="cpu")
    volume, labels = planted(2)
    return net, steps, volume, labels, tiny.predict(net, volume, TILES, "cpu")


def test_training_on_planted_texture_beats_chance(predicted):
    _, steps, _, labels, probs = predicted
    pred = np.hstack(list(np.rint(probs.astype(np.float32) * 255).astype(np.uint8)))
    truth = np.hstack([labels[t["y"] : t["y"] + 64, t["x"] : t["x"] + 64] for t in TILES["tiles"]])
    assert steps == 30
    assert score.score(pred, truth, np.ones_like(truth))["auc"] > 0.75


def test_prediction_parses_as_stage_contract(predicted, tmp_path):
    net, _, volume, _, probs = predicted
    assert probs.dtype == np.float16 and probs.shape == (32, 64, 64)
    assert ((probs >= 0) & (probs <= 1)).all()
    h2h.write_stage(tmp_path, probs, RUN)
    assert np.array_equal(h2h.read_stage(tmp_path, 32, 64)[0], probs)
    with pytest.raises(ValueError, match=r"has \(h, w\) \(256, 500\), not tiles.json's \(256, 512\)"):
        tiny.predict(net, volume[:, :, :500], TILES, "cpu")


def test_slabs_are_view_sized_centred_and_padded():
    volume, _ = planted(0)
    view, o = TILES["view"], (TILES["view"] - TILES["size"]) // 2
    padded = np.pad(tiny.slab(volume), ((0, 0), (o, view), (o, view)), constant_values=0.5)
    slabs = tiny.slabs(volume, TILES)
    assert len(slabs) == len(TILES["tiles"])
    for s, t in zip(slabs, TILES["tiles"]):
        assert s.shape == (tiny.DEPTH, view, view)
        assert np.array_equal(s, padded[:, t["y"] : t["y"] + view, t["x"] : t["x"] + view])
    assert (slabs[0][:, :o, :o] == 0.5).all()


def test_train_budget_counts_from_first_step(monkeypatch):
    clock, slab = [0], tiny.slab

    def monotonic():
        clock[0] += 10
        return clock[0]

    def slow(volume):
        clock[0] += 1000
        return slab(volume)

    monkeypatch.setattr(tiny.time, "monotonic", monotonic)
    monkeypatch.setattr(tiny, "slab", slow)
    data = {segment: (*planted(seed), np.ones(SHAPE, np.uint8)) for seed, segment in enumerate(("s1-a", "s2-b"))}
    assert tiny.train(data, steps=3, seconds=60, seed=0, device="cpu")[1] == 3
    assert tiny.train(data, steps=10**9, seconds=60, seed=0, device="cpu")[1] == 5


@pytest.mark.parametrize("segment", tiny.HELD_OUT)
def test_held_out_segment_refused_before_training(segment):
    with pytest.raises(ValueError, match=f"{segment} is held out"):
        tiny.train({"s1-a": None, segment: None}, steps=1, seconds=1, seed=0, device="cpu")


@pytest.mark.parametrize(
    "segments, match",
    [
        (["s1-a", "s1-b"], "s1-a and s1-b come from one scroll"),
        (["s1-a"], "two segments, got 1"),
        (["s1-a", "s2-b", "s3-c"], "two segments, got 3"),
    ],
)
def test_check_refuses_pair_from_one_scroll_or_other_count(segments, match):
    with pytest.raises(ValueError, match=match):
        tiny.check(segments)


def truncated_group(group):
    level = group / "0"
    level.mkdir(parents=True)
    (level / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": [4, 16, 16], "chunks": [4, 16, 16], "dtype": "|u1",
        "compressor": {"id": "blosc", "cname": "zstd", "clevel": 5, "shuffle": 1, "blocksize": 0},
        "fill_value": 0, "order": "C", "filters": None, "dimension_separator": ".",
    }))
    zarr.open_array(str(level), mode="r+")[:] = np.arange(4 * 16 * 16, dtype=np.uint8).reshape(4, 16, 16)
    chunk = level / "0.0.0"
    good = chunk.read_bytes()
    chunk.write_bytes(good[: len(good) // 2])
    return {".zarray": (level / ".zarray").read_bytes(), "0.0.0": good}, chunk


@pytest.fixture
def bucket(monkeypatch):
    calls = SimpleNamespace(prefixes=[], downloads=[], empty=False, served={"0.0.0": b""})

    def list_bucket_tree(bucket_id, prefix, **_):
        assert bucket_id == crop.BUCKET
        calls.prefixes.append(prefix)
        if calls.empty:
            return []
        if prefix.endswith("/0"):
            return [SimpleNamespace(type="file", path=f"{prefix}/{name}") for name in calls.served]
        return [SimpleNamespace(type="file", path=f"{prefix}/.zgroup"), SimpleNamespace(type="directory", path=f"{prefix}/0")]

    def download_bucket_files(bucket_id, files, **_):
        assert bucket_id == crop.BUCKET
        calls.downloads.extend((e.path, local) for e, local in files)
        for e, local in files:
            Path(local).write_bytes(calls.served.get(Path(e.path).name, b""))

    monkeypatch.setattr(crop, "list_bucket_tree", list_bucket_tree)
    monkeypatch.setattr(crop, "download_bucket_files", download_bucket_files)
    return calls


def test_fetch_labels_reads_21slices_groups_into_root(bucket, tmp_path):
    tiny.fetch_labels(SEGMENT, tmp_path)
    assert bucket.prefixes == [p for name in NAMES for p in (f"{REMOTE}/{name}", f"{REMOTE}/{name}/0")]
    assert bucket.downloads == [
        (f"{REMOTE}/{name}/{rest}", str(tmp_path / name / rest)) for name in NAMES for rest in (".zgroup", "0/0.0.0")
    ]


def test_fetch_labels_skips_group_already_on_disk(bucket, tmp_path):
    (tmp_path / NAMES[0]).mkdir()
    tiny.fetch_labels(SEGMENT, tmp_path)
    assert bucket.prefixes == [f"{REMOTE}/{NAMES[1]}", f"{REMOTE}/{NAMES[1]}/0"]
    assert [path for path, _ in bucket.downloads] == [f"{REMOTE}/{NAMES[1]}/.zgroup", f"{REMOTE}/{NAMES[1]}/0/0.0.0"]


def test_fetch_labels_empty_listing_raises_naming_path_and_leaves_no_folder(bucket, tmp_path):
    bucket.empty = True
    with pytest.raises(ValueError, match=re.escape(f"hf://buckets/scrollprize/datasets/{REMOTE}/{NAMES[0]}")):
        tiny.fetch_labels(SEGMENT, tmp_path)
    assert not (tmp_path / NAMES[0]).exists()
    assert bucket.downloads == []


def test_fetch_labels_redownloads_truncated_cached_group(bucket, tmp_path):
    bucket.served, _ = truncated_group(tmp_path / NAMES[0])
    tiny.fetch_labels(SEGMENT, tmp_path)
    assert [path for path, _ in bucket.downloads if NAMES[0] in path] == [
        f"{REMOTE}/{NAMES[0]}/{rest}" for rest in (".zgroup", "0/.zarray", "0/0.0.0")
    ]
    volume = zarr.open_array(str(tmp_path / NAMES[0] / "0"), mode="r")[:]
    np.testing.assert_array_equal(volume, np.arange(4 * 16 * 16, dtype=np.uint8).reshape(4, 16, 16))


def test_fetch_labels_refuses_group_truncated_after_two_downloads(bucket, tmp_path):
    served, chunk = truncated_group(tmp_path / NAMES[0])
    bucket.served = served | {"0.0.0": chunk.read_bytes()}
    with pytest.raises(RuntimeError, match=re.escape(str(chunk))):
        tiny.fetch_labels(SEGMENT, tmp_path)
    assert bucket.downloads.count((f"{REMOTE}/{NAMES[0]}/0/0.0.0", str(chunk))) == 2
