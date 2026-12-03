VILLA_COMMIT = "0bcb84ad62a0144460972780feb62e7ff707f2f2"
W035 = (
    "s3://vesuvius-challenge-open-data/PHerc0139/segments/20260317000000-w035_2026031718/"
    "surface-volumes/9.362um-1.2m-113keV-volume-20250728140407.zarr/"
)
PRICES = {"T4": 0.000164, "L4": 0.000222, "A10": 0.000306, "H100": 0.001097}
TRAINED = "no0814"


def input_path(segment="w035"):
    return f"/vol/{segment}/{segment}_9um.zarr"


def sync(segment, src):
    if (segment == "w035") == bool(src):
        raise ValueError(f"--src goes with a segment other than w035, got {segment!r} and {src!r}")
    if segment == "w035":
        return W035, input_path(segment)
    return f"{src.rstrip('/')}/2/", f"/vol/{segment}/{segment}.zarr/2"


def checkpoint(seed, step):
    if seed == TRAINED:
        return f"/vol/villa_no0814/full/ckpt_{step:06d}.pth"
    return f"/vol/checkpoints/ink_9um/hybrid_3d2d-seed{seed}/step-{step:06d}.pth"


def name(pairs, segment="w035", tta=False, layers=None):
    (seed, step), *rest = pairs
    if not rest:
        base = f"{TRAINED}_step{step}" if seed == TRAINED else f"seed{seed}_step{step}"
    elif pairs == ((42, step), (43, step)):
        base = f"ensemble_step{step}"
    else:
        base = "ens_" + "_".join(f"{s}-{t}" for s, t in pairs)
    window = f"_layers{layers[0]}-{layers[1]}" if layers else ""
    return f"{segment}_{base}{'_tta' if tta else ''}{window}"


def output(pairs, segment="w035", tta=False, layers=None):
    return f"/vol/predictions/{name(pairs, segment, tta, layers)}.tif"


def command(pairs, batch_size, segment="w035", tta=False, layers=None):
    return [
        "uv", "run", "--extra", "models", "--no-sync", "python", "-m", "vesuvius.ink_detection.inference.infer",
        input_path(segment), checkpoint(*pairs[0]), output(pairs, segment, tta, layers),
        *(arg for pair in pairs[1:] for arg in ("--ensemble-checkpoint", checkpoint(*pair))),
        "--overlap", "0.5", "--blend-mode", "hann", "--batch-size", str(batch_size),
        *(["--tta-mirror"] if tta else []),
        *(["--layer-start", str(layers[0]), "--layer-end", str(layers[1])] if layers else []),
    ]


def cost(gpu, seconds):
    return PRICES[gpu] * seconds


def record(
    pairs, gpu, card, batch_size, oom_retry, wall_seconds, peak_memory_mib, height, width, input_hash, segment="w035", tta=False, layers=None
):
    return {
        "villa_commit": VILLA_COMMIT,
        "seeds": [seed for seed, _ in pairs],
        "checkpoint": checkpoint(*pairs[0]),
        "input": input_path(segment),
        "input_hash": input_hash,
        "card": card,
        "batch_size": batch_size,
        "oom_retry": oom_retry,
        "command": command(pairs, batch_size, segment, tta, layers),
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
