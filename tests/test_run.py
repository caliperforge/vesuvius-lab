import imagecodecs
import numpy as np
import pytest

from scrolllab import run


def test_command():
    assert run.command(((42, 20000),), 4) == [
        "uv", "run", "--extra", "models", "--no-sync", "python", "-m", "vesuvius.ink_detection.inference.infer",
        "/vol/w035/w035_9um.zarr",
        "/vol/checkpoints/ink_9um/hybrid_3d2d-seed42/step-020000.pth",
        "/vol/predictions/w035_seed42_step20000.tif",
        "--overlap", "0.5", "--blend-mode", "hann", "--batch-size", "4",
    ]


@pytest.mark.parametrize(
    "tta, layers, name, tail",
    [
        (True, None, "seed42_step75000_tta", ["--tta-mirror"]),
        (False, (4, 17), "seed42_step75000_layers4-17", ["--layer-start", "4", "--layer-end", "17"]),
        (True, (4, 17), "seed42_step75000_tta_layers4-17", ["--tta-mirror", "--layer-start", "4", "--layer-end", "17"]),
    ],
)
def test_command_options(tta, layers, name, tail):
    command = run.command(((42, 75000),), 4, "pherc0814-46527", tta, layers)
    assert command[10] == f"/vol/predictions/pherc0814-46527_{name}.tif"
    assert command[-len(tail) - 6:] == ["--overlap", "0.5", "--blend-mode", "hann", "--batch-size", "4", *tail]


def test_mixed_step_ensemble_command():
    pairs = ((42, 20000), (42, 75000), (43, 20000), (43, 75000))
    command = run.command(pairs, 4)
    assert command[9:17] == [
        run.checkpoint(42, 20000),
        "/vol/predictions/w035_ens_42-20000_42-75000_43-20000_43-75000.tif",
        "--ensemble-checkpoint", run.checkpoint(42, 75000),
        "--ensemble-checkpoint", run.checkpoint(43, 20000),
        "--ensemble-checkpoint", run.checkpoint(43, 75000),
    ]


@pytest.mark.parametrize(
    "pairs, name",
    [
        (((42, 20000),), "w035_seed42_step20000"),
        (((42, 20000), (43, 20000)), "w035_ensemble_step20000"),
        (((43, 20000), (42, 20000)), "w035_ens_43-20000_42-20000"),
        (((42, 20000), (43, 75000)), "w035_ens_42-20000_43-75000"),
        (((run.TRAINED, 5000),), "w035_no0814_step5000"),
    ],
)
def test_name(pairs, name):
    assert run.name(pairs) == name


def test_trained_checkpoint():
    assert run.checkpoint(run.TRAINED, 5000) == "/vol/villa_no0814/full/ckpt_005000.pth"


def test_ensemble_command():
    command = run.command(((42, 20000), (43, 20000)), 4)
    assert command == [
        "uv", "run", "--extra", "models", "--no-sync", "python", "-m", "vesuvius.ink_detection.inference.infer",
        "/vol/w035/w035_9um.zarr",
        "/vol/checkpoints/ink_9um/hybrid_3d2d-seed42/step-020000.pth",
        "/vol/predictions/w035_ensemble_step20000.tif",
        "--ensemble-checkpoint", "/vol/checkpoints/ink_9um/hybrid_3d2d-seed43/step-020000.pth",
        "--overlap", "0.5", "--blend-mode", "hann", "--batch-size", "4",
    ]
    assert command.count(run.checkpoint(42, 20000)) == 1
    assert command.count(run.checkpoint(43, 20000)) == 1


@pytest.mark.parametrize("src", ["s3://b/x.zarr/", "s3://b/x.zarr"])
def test_segment_paths(src):
    assert run.sync("w035", "") == (run.W035, "/vol/w035/w035_9um.zarr")
    assert run.sync("pherc1667-w029", src) == ("s3://b/x.zarr/2/", "/vol/pherc1667-w029/pherc1667-w029.zarr/2")
    assert run.input_path("pherc1667-w029") == "/vol/pherc1667-w029/pherc1667-w029_9um.zarr"
    command = run.command(((42, 75000),), 4, "pherc0814-46527")
    assert command[8:11] == [
        "/vol/pherc0814-46527/pherc0814-46527_9um.zarr",
        "/vol/checkpoints/ink_9um/hybrid_3d2d-seed42/step-075000.pth",
        "/vol/predictions/pherc0814-46527_seed42_step75000.tif",
    ]
    assert run.name(((42, 75000), (43, 75000)), "pherc0814-46527") == "pherc0814-46527_ensemble_step75000"


@pytest.mark.parametrize("segment, src", [("w035", "s3://b/x.zarr/"), ("pherc1667-w029", "")])
def test_sync_refuses_unpaired_src(segment, src):
    with pytest.raises(ValueError, match="--src"):
        run.sync(segment, src)


def test_rescale():
    out = run.rescale(np.array([0, 64, 128, 191, 255], dtype=np.uint8))
    assert out.dtype == np.uint8
    assert out.tolist() == [0, 0, 128, 254, 255]


def test_shrink():
    out = run.shrink(np.zeros((5820, 5240), dtype=np.uint8))
    assert out.shape == (1940, 1747)
    assert out.dtype == np.uint8
    assert out.flags.c_contiguous
    imagecodecs.png_encode(out)


@pytest.mark.parametrize("width", [2000, 1999, 1])
def test_shrink_keeps_narrow_array(width):
    assert run.shrink(np.zeros((300, width), dtype=np.uint8)).shape == (300, width)


@pytest.mark.parametrize("gpu, seconds, usd", [("T4", 100, 0.0164), ("H100", 3600, 3.9492)])
def test_cost(gpu, seconds, usd):
    assert run.cost(gpu, seconds) == pytest.approx(usd)


def test_cost_refuses_unpriced_card():
    with pytest.raises(KeyError, match="A100"):
        run.cost("A100", 10)


def test_record():
    pairs = ((42, 20000), (43, 75000))
    record = run.record(pairs, "L4", "NVIDIA L4", 1, True, 50.0, 9000, 300, 4000, "0" * 64, tta=True)
    assert record.keys() == {
        "villa_commit", "seeds", "checkpoint", "input", "input_hash", "card", "batch_size", "oom_retry", "command",
        "wall_seconds", "peak_memory_mib", "height", "width", "price_per_second", "cost_usd",
    }
    assert record["input_hash"] == "0" * 64
    assert record["seeds"] == [42, 43]
    assert record["checkpoint"] == run.checkpoint(42, 20000)
    assert record["cost_usd"] == run.cost("L4", 50.0)
    assert record["command"] == run.command(pairs, 1, tta=True)
