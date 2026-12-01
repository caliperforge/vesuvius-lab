import numpy as np
import pytest

from scrolllab import h2h, score, tiny

SHAPE = (256, 512)
TILES = {"shape": list(SHAPE), "size": 256, "tiles": [{"y": 0, "x": 0}, {"y": 0, "x": 256}]}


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
    assert steps == 30
    assert score.score(pred, labels, np.ones_like(labels))["auc"] > 0.75


def test_prediction_parses_as_stage_contract(predicted, tmp_path):
    net, _, volume, _, probs = predicted
    assert probs.dtype == np.float16 and probs.shape == (2, 256, 256)
    assert ((probs >= 0) & (probs <= 1)).all()
    h2h.write_stage(tmp_path, probs, {k: 0 for k in h2h.KEYS})
    assert np.array_equal(h2h.read_stage(tmp_path, 2)[0], probs)
    with pytest.raises(ValueError, match=r"has \(h, w\) \(256, 500\), not tiles.json's \(256, 512\)"):
        tiny.predict(net, volume[:, :, :500], TILES, "cpu")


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
