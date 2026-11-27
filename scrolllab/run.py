VILLA_COMMIT = "0bcb84ad62a0144460972780feb62e7ff707f2f2"
INPUT = "/vol/w035/w035_9um.zarr"
PRICES = {"T4": 0.000164, "L4": 0.000222, "A10": 0.000306, "H100": 0.001097}


def checkpoint(seed, step):
    return f"/vol/checkpoints/ink_9um/hybrid_3d2d-seed{seed}/step-{step:06d}.pth"


def name(seeds, step):
    return f"w035_seed{seeds[0]}_step{step}" if len(seeds) == 1 else f"w035_ensemble_step{step}"


def output(seeds, step):
    return f"/vol/predictions/{name(seeds, step)}.tif"


def command(seeds, step, batch_size):
    return [
        "uv", "run", "--extra", "models", "--no-sync", "python", "-m", "vesuvius.ink_detection.inference.infer",
        INPUT, checkpoint(seeds[0], step), output(seeds, step),
        *(arg for seed in seeds[1:] for arg in ("--ensemble-checkpoint", checkpoint(seed, step))),
        "--overlap", "0.5", "--blend-mode", "hann", "--batch-size", str(batch_size),
    ]


def cost(gpu, seconds):
    return PRICES[gpu] * seconds


def record(seeds, step, gpu, card, batch_size, oom_retry, wall_seconds, peak_memory_mib, height, width):
    return {
        "villa_commit": VILLA_COMMIT,
        "seeds": list(seeds),
        "checkpoint": checkpoint(seeds[0], step),
        "input": INPUT,
        "card": card,
        "batch_size": batch_size,
        "oom_retry": oom_retry,
        "command": command(seeds, step, batch_size),
        "wall_seconds": wall_seconds,
        "peak_memory_mib": peak_memory_mib,
        "height": height,
        "width": width,
        "price_per_second": PRICES[gpu],
        "cost_usd": cost(gpu, wall_seconds),
    }


def rescale(p):
    # Truncation, not rounding: 64, 128 and 191 land on exact halves.
    return (((p / 255 - 0.25) / 0.5).clip(0, 1) * 255).astype("uint8")


def shrink(a, max_width=2000):
    k = -(-a.shape[1] // max_width)
    return a[::k, ::k].copy()
