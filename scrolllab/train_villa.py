import json
import math
import random
import statistics
import time
from pathlib import Path

from scrolllab import run

EXCLUDED = "pherc0814-46527"
KEYED = ("sampling_physical_segment_keys", "sampling_representation_keys")
SHARE = 0.10


def segments(sources):
    return sorted(s for s in sources if s != EXCLUDED)


def split(segments, seed):
    return sorted(random.Random(seed).sample(segments, math.ceil(len(segments) * SHARE)))


def choose(steps, held, auc):
    if EXCLUDED in held:
        raise ValueError(f"held segments include {EXCLUDED}")
    means = {k: statistics.mean(auc(k, s) for s in held) for k in steps}
    return max(means, key=means.__getitem__), means


def config(villa, segments, out_dir, labels):
    if EXCLUDED in segments:
        raise ValueError(f"training segments include {EXCLUDED}")
    blocks = []
    for block in villa["datasets"]:
        if names := [s for s in block["segments"] if s in segments]:
            blocks.append(block | {k: {s: block[k][s] for s in names} for k in KEYED} | {
                "segments_path": labels,
                "segments": names,
                "surface_volume_paths": {s: run.input_path(s) for s in names},
            })
    scrolls = {b["sampling_scroll"] for b in blocks}
    prior = villa["fixed_scroll_prior"]
    quotas = {k: n for k, n in prior["target_batch_counts"].items() if k in scrolls}
    return villa | {
        "datasets": blocks,
        "fixed_scroll_prior": prior | {"target_batch_counts": quotas},
        "batch_size": sum(quotas.values()),
        "out_dir": out_dir,
    }


def measure(out_dir, num_iterations):
    audit = Path(out_dir, "sampling_observed.json")
    while not audit.exists():
        time.sleep(10)
    start, first = time.monotonic(), json.loads(audit.read_text())["training_step_completed"]
    time.sleep(1200)
    seconds, steps = time.monotonic() - start, json.loads(audit.read_text())["training_step_completed"] - first
    per_step = seconds / steps if steps > 0 else math.inf
    hours = per_step * num_iterations / 3600
    print(f"{per_step:.3f} s/step, {hours:.1f} GPU-hours projected for {num_iterations} steps")
    if hours > 24:
        raise RuntimeError(f"dry run projects {hours:.1f} GPU-hours, over 24")
    return per_step, hours
