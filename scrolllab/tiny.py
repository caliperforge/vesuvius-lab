import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scrolllab import chunks, crop, holdbacks

WINDOW = 64
DEPTH = 16
HELD_OUT = ("pherc0139-w016", "pherc0814-46527", "pherc1667-w029")


def check(segments):
    if len(segments) != 2:
        raise ValueError(f"training takes two segments, got {len(segments)}: {', '.join(segments)}")
    for segment in segments:
        if segment in HELD_OUT:
            raise ValueError(f"{segment} is held out")
    if len({segment.split("-")[0] for segment in segments}) == 1:
        raise ValueError(f"{' and '.join(segments)} come from one scroll")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv3d(16, 16, 3, padding=1), nn.ReLU(), nn.Conv3d(16, 1, 1)
        )

    def forward(self, x):
        return self.layers(x).mean(dim=2)[:, 0]


def slab(volume):
    d = volume.shape[0]
    if d < DEPTH:
        raise ValueError(f"volume has {d} slices, under {DEPTH}")
    z = (d - DEPTH) // 2
    return np.asarray(volume[z : z + DEPTH], dtype=np.float32) / 255


def train(data, steps, seconds, seed, device):
    check(list(data))
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    t0 = time.monotonic()
    sets = []
    for volume, labels, mask in data.values():
        sets.append((slab(volume), labels > 0, mask > 0, np.flatnonzero(mask > 0)))
    start = time.monotonic()
    print(f"slab load: {start - t0:.0f} s")
    net = Net().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    step = 0
    while step < steps and time.monotonic() - start < seconds:
        x, ink, inside, points = sets[rng.integers(len(sets))]
        centre = divmod(int(points[rng.integers(len(points))]), ink.shape[1])
        y, x0 = (min(max(c - WINDOW // 2, 0), n - WINDOW) for c, n in zip(centre, ink.shape))
        win = np.s_[y : y + WINDOW, x0 : x0 + WINDOW]
        inputs, target, weight = (torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x[:, *win], ink[win], inside[win]))
        loss = F.binary_cross_entropy_with_logits(net(inputs[None, None])[0], target, weight=weight)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        step += 1
    print(f"training: {time.monotonic() - start:.0f} s, {step} steps")
    return net, step


def slabs(volume, tiles):
    if list(volume.shape[1:]) != tiles["shape"]:
        raise ValueError(f"volume has (h, w) {tuple(volume.shape[1:])}, not tiles.json's {tuple(tiles['shape'])}")
    view, (h, w) = tiles["view"], volume.shape[1:]
    o = (view - tiles["size"]) // 2
    out = []
    for t in tiles["tiles"]:
        y, x = t["y"] - o, t["x"] - o
        y0, y1, x0, x1 = max(y, 0), min(y + view, h), max(x, 0), min(x + view, w)
        pad = ((0, 0), (y0 - y, y + view - y1), (x0 - x, x + view - x1))
        out.append(np.pad(slab(volume[:, y0:y1, x0:x1]), pad, constant_values=0.5))
    return out


def predict(net, volume, tiles, device):
    size = tiles["size"]
    o = (tiles["view"] - size) // 2
    probs = []
    with torch.inference_mode():
        for s in slabs(volume, tiles):
            probs.append(torch.sigmoid(net(torch.as_tensor(s, device=device)[None, None])[0])[o : o + size, o : o + size])
    return torch.stack(probs).cpu().numpy().astype(np.float16)


def _download(segment, root, name):
    group = f"{holdbacks.MASKS}/{segment}/{name}"
    entries = [e for prefix in (group, f"{group}/0") for e in crop.list_bucket_tree(crop.BUCKET, prefix=prefix) if e.type == "file"]
    if not entries:
        raise ValueError(f"no label files under hf://buckets/{crop.BUCKET}/{group}")
    (root / name / "0").mkdir(parents=True)
    crop.download_bucket_files(crop.BUCKET, files=[(e, str(root / name / e.path.removeprefix(f"{group}/"))) for e in entries])


def fetch_labels(segment, root):
    for name in (f"{segment}_inklabels.zarr", f"{segment}_supervision_mask.zarr"):
        for tries in range(3):
            if not (root / name).exists():
                _download(segment, root, name)
            if not (bad := chunks.bad(root / name)):
                break
            shutil.rmtree(root / name)
            if tries == 2:
                raise RuntimeError(f"chunks fail to decode after 2 re-downloads: {', '.join(map(str, bad))}")
