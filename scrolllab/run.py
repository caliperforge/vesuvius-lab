VILLA_COMMIT = "0bcb84ad62a0144460972780feb62e7ff707f2f2"
W035 = (
    "s3://vesuvius-challenge-open-data/PHerc0139/segments/20260317000000-w035_2026031718/"
    "surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr/"
)
PRICES = {"T4": 0.000164, "L4": 0.000222, "A10": 0.000306, "H100": 0.001097}


def input_path(segment="w035"):
    return f"/vol/{segment}/{segment}_9um.zarr"


def sync(segment, src):
    if (segment == "w035") == bool(src):
        raise ValueError(f"--src goes with a segment other than w035, got {segment!r} and {src!r}")
    if segment == "w035":
        return W035, input_path(segment)
    return f"{src.rstrip('/')}/2/", f"/vol/{segment}/{segment}.zarr/2"


def checkpoint(seed, step):
    return f"/vol/checkpoints/ink_9um/hybrid_3d2d-seed{seed}/step-{step:06d}.pth"


def name(seeds, step, segment="w035"):
    return f"{segment}_seed{seeds[0]}_step{step}" if len(seeds) == 1 else f"{segment}_ensemble_step{step}"


def output(seeds, step, segment="w035"):
    return f"/vol/predictions/{name(seeds, step, segment)}.tif"


def command(seeds, step, batch_size, segment="w035"):
    return [
        "uv", "run", "--extra", "models", "--no-sync", "python", "-m", "vesuvius.ink_detection.inference.infer",
        input_path(segment), checkpoint(seeds[0], step), output(seeds, step, segment),
        *(arg for seed in seeds[1:] for arg in ("--ensemble-checkpoint", checkpoint(seed, step))),
        "--overlap", "0.5", "--blend-mode", "hann", "--batch-size", str(batch_size),
    ]


def cost(gpu, seconds):
    return PRICES[gpu] * seconds


def record(seeds, step, gpu, card, batch_size, oom_retry, wall_seconds, peak_memory_mib, height, width, segment="w035"):
    return {
        "villa_commit": VILLA_COMMIT,
        "seeds": list(seeds),
        "checkpoint": checkpoint(seeds[0], step),
        "input": input_path(segment),
        "card": card,
        "batch_size": batch_size,
        "oom_retry": oom_retry,
        "command": command(seeds, step, batch_size, segment),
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
