import math

import imagecodecs
import numpy as np

from scrolllab import crop, holdbacks, render

CELL = 8


def segments(srcs, sealed):
    entries = list(crop.list_bucket_tree(crop.BUCKET, prefix=holdbacks.MASKS, recursive=False))
    listed = sorted(e.path.rsplit("/", 1)[-1] for e in entries if e.type == "directory")
    if not listed:
        raise ValueError(f"{holdbacks.MASKS} lists {len(entries)} entries and no segment folders")
    open_ = [s for s in listed if s not in sealed]
    missing = [s for s in open_ if "src" not in srcs.get(s, {})]
    if missing:
        raise ValueError(f"--bank-sources has no src for {', '.join(missing)}")
    return {s: srcs[s]["src"] for s in open_}


def refuse(tiles, sealed):
    hit = sorted({t["segment"] for t in tiles} & set(sealed))
    if hit:
        raise ValueError(f"bank examples lie on sealed {', '.join(hit)}")


def order(tiles, split):
    above, below = [t for t in tiles if t["label_share"] > split], [t for t in tiles if t["label_share"] <= split]
    return [t for pair in zip(above, below) for t in pair]


def panel(arrays, grid, number):
    places, x, y, row, right = [], 0, 0, 0, 0
    for a in arrays:
        h, w = a.shape[:2]
        if x and x + w > render.LONG_EDGE:
            x, y, row = 0, y + row + render.GUTTER, 0
        places.append((y, x))
        x, row, right = x + w + render.GUTTER, max(row, h), max(right, x + w)
    heat = render.VIRIDIS[np.rint(grid * 255).astype(int)].repeat(CELL, 0).repeat(CELL, 1)
    shape = (max(y + row, len(heat)), right + render.GUTTER + heat.shape[1])
    if max(shape) > render.LONG_EDGE:
        raise ValueError(f"a {shape[0]} x {shape[1]} panel passes the {render.LONG_EDGE} px long edge")
    out = np.zeros((*shape, 3), np.uint8)
    for (py, px), a in zip(places, arrays):
        out[py : py + a.shape[0], px : px + a.shape[1]] = np.atleast_3d(a)
    tag = render.label(number)
    out[: tag.shape[0], : tag.shape[1]] = tag[..., None]
    out[: len(heat), right + render.GUTTER :] = heat
    return out


def fit(shape):
    return [(render.LONG_EDGE + render.GUTTER) // (side + render.GUTTER) for side in shape[:2]]


def sizes(n, shape):
    rows, cols = fit(shape)
    used = [-(-min(n - i, rows * cols) // cols) for i in range(0, n, rows * cols)]
    return [(r * (shape[0] + render.GUTTER) - render.GUTTER, cols * (shape[1] + render.GUTTER) - render.GUTTER) for r in used]


def pack(panels):
    shape = panels[0].shape
    rows, cols = fit(shape)
    images = [np.zeros((*size, 3), np.uint8) for size in sizes(len(panels), shape)]
    for i, p in enumerate(panels):
        y, x = i % (rows * cols) // cols * (shape[0] + render.GUTTER), i % cols * (shape[1] + render.GUTTER)
        images[i // (rows * cols)][y : y + shape[0], x : x + shape[1]] = p
    render.check(images)
    return [imagecodecs.png_encode(image) for image in images]


def tokens(shape):
    return math.ceil(shape[0] * shape[1] / 750)


def most(budget, panel_shape, tile_tokens):
    n = 0
    while tile_tokens + sum(map(tokens, sizes(n + 2, panel_shape))) <= budget:
        n += 2
    if not n:
        raise ValueError(f"a budget of {budget} tokens holds no 2 examples beside the tile's {tile_tokens}")
    return n
