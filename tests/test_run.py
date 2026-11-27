import imagecodecs
import numpy as np
import pytest

from scrolllab import run


def test_command():
    assert run.command((42,), 20000, 4) == [
        "uv", "run", "--extra", "models", "--no-sync", "python", "-m", "vesuvius.ink_detection.inference.infer",
        "/vol/w035/w035_9um.zarr",
        "/vol/checkpoints/ink_9um/hybrid_3d2d-seed42/step-020000.pth",
        "/vol/predictions/w035_seed42_step20000.tif",
        "--overlap", "0.5", "--blend-mode", "hann", "--batch-size", "4",
    ]


def test_ensemble_command():
    command = run.command((42, 43), 20000, 4)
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
    record = run.record((42, 43), 20000, "L4", "NVIDIA L4", 1, True, 50.0, 9000, 300, 4000)
    assert record.keys() == {
        "villa_commit", "seeds", "checkpoint", "input", "card", "batch_size", "oom_retry", "command",
        "wall_seconds", "peak_memory_mib", "height", "width", "price_per_second", "cost_usd",
    }
    assert record["seeds"] == [42, 43]
    assert record["cost_usd"] == run.cost("L4", 50.0)
    assert record["command"] == run.command((42, 43), 20000, 1)
