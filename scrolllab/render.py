import math

import imagecodecs
import numpy as np

MODES = ("flat", "xsec", "sheet", "stats")
FLAGS = (*MODES, "rgb")
STRETCH = 8
LONG_EDGE = 2576
GUTTER = 4
LEGEND = 16
SCALE = 4
FONT = (
    "111101101101111", "010110010010111", "111001111100111", "111001111001111", "101101111001001",
    "111100111001111", "111100111101111", "111001001001001", "111101111101111", "111101111001111",
)
ANCHORS = np.array([list(bytes.fromhex(h)) for h in ("440154", "3b528b", "21918c", "5ec962", "fde725")])
VIRIDIS = np.rint([np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(ANCHORS)), c) for c in ANCHORS.T]).T.astype(np.uint8)
SENTENCES = {
    "flat": "{the} 4 images are one {shown} x {shown} view of a flattened papyrus scroll surface from a CT scan: first the mean over the"
    " depth window, then single slices a quarter, a half and three quarters of the way through it.",
    "xsec": "{the} 6 images (xsec) are cross-sections through the depth of the {shown} x {shown} view, the first 3 along its rows {cuts}"
    " and the last 3 along its columns {cuts}: depth runs down at {stretch} px per layer from layer {a} at the top, the view runs across,"
    " brighter is denser, and white lines mark the outlined square's edges.",
    "sheet": "{the} image (sheet) is a contact sheet of layers {a}-{last}, one {p} x {p} panel of the view per layer, {cols} to a row,"
    " each numbered top left with its layer and outlining the square at rows and columns {pstart}-{pend}; {colour}.",
    "stats": "{the} 4 images (stats) colour each pixel of the {shown} x {shown} view by a statistic over layers {a}-{last}, from dark purple"
    " (low) to yellow (high) as on the strip beneath each: the standard deviation from 0 to half the grey range, the layer of the maximum"
    " from {a} to {last}, the range max - min from 0 to the full grey range, and the mean absolute change between neighbouring layers"
    " from 0 to the full grey range.",
}


def outline(size, view, shown):
    return (view - size) // 2 * shown // view, size * shown // view


def layout(n, shown):
    cols = math.ceil(math.sqrt(n))
    return cols, min(shown, (LONG_EDGE - GUTTER * (cols - 1)) // cols)


def window(level, tile, a, b, size, view):
    o, (h, w) = (view - size) // 2, level.shape[1:]
    y, x = tile["y"] - o, tile["x"] - o
    y0, y1, x0, x1 = max(y, 0), min(y + view, h), max(x, 0), min(x + view, w)
    pooled = np.asarray(level[4 * a : 4 * b, y0:y1, x0:x1]).reshape(b - a, 4, y1 - y0, x1 - x0).mean(1)
    return np.pad(pooled, ((0, 0), (y0 - y, y + view - y1), (x0 - x, x + view - x1)), constant_values=np.iinfo(level.dtype).max / 2)


def frame(image, start, square):
    lo, hi = start - 1, start + square
    image[[lo, hi], lo : hi + 1] = image[lo : hi + 1, [lo, hi]] = 255
    return image


def grey(v, m):
    return np.rint(v / m * 255).astype(np.uint8)


def label(number):
    glyphs = [np.pad(np.array([*map(int, FONT[int(d)])]).reshape(5, 3), ((0, 0), (0, 1))) for d in str(number)]
    return np.kron(np.pad(np.hstack(glyphs), ((1, 1), (1, 0))), np.ones((SCALE, SCALE), int)).astype(np.uint8) * 255


def flat(pooled, size, shown, m):
    n, view = len(pooled), pooled.shape[1]
    idx = np.arange(shown) * view // shown
    return [frame(grey(v[np.ix_(idx, idx)], m), *outline(size, view, shown)) for v in (pooled.mean(0), *(pooled[n * k // 4] for k in (1, 2, 3)))]


def xsec(pooled, size, shown, m):
    view = pooled.shape[1]
    start, square = outline(size, view, shown)
    at = [(view - size) // 2 + size * k // 4 for k in (1, 2, 3)]
    images = [grey(cut, m).repeat(STRETCH, 0).repeat(shown // view, 1) for cut in (*(pooled[:, i] for i in at), *(pooled[:, :, i] for i in at))]
    for image in images:
        image[:, [start - 1, start + square]] = 255
    return images


def sheet(pooled, size, shown, m, a, rgb):
    n, view = len(pooled), pooled.shape[1]
    cols, p = layout(n, shown)
    idx, k = np.arange(p) * view // p, np.arange(n)
    panels = grey(pooled[np.ix_(k, idx, idx)], m)
    panels = np.stack([panels[np.maximum(k - 1, 0)], panels, panels[np.minimum(k + 1, n - 1)]], -1) if rgb else panels[..., None]
    out = np.zeros((-(-n // cols) * (p + GUTTER) - GUTTER, cols * (p + GUTTER) - GUTTER, panels.shape[-1]), np.uint8)
    for i, panel in enumerate(panels):
        frame(panel, *outline(size, view, p))
        tag = label(a + i)
        panel[: tag.shape[0], : tag.shape[1]] = tag[..., None]
        y, x = i // cols * (p + GUTTER), i % cols * (p + GUTTER)
        out[y : y + p, x : x + p] = panel
    return out if rgb else out[..., 0]


def stats(pooled):
    return np.stack([pooled.std(0), pooled.argmax(0), pooled.max(0) - pooled.min(0), np.abs(np.diff(pooled, axis=0)).mean(0)])


def maps(pooled, size, shown, m):
    n, view = len(pooled), pooled.shape[1]
    idx = np.arange(shown) * view // shown
    scaled = np.clip(stats(pooled) / np.array([m / 2, n - 1, m, m])[:, None, None], 0, 1)
    legend = np.broadcast_to(VIRIDIS[np.arange(shown) * len(VIRIDIS) // shown], (LEGEND, shown, 3))
    return [np.vstack([frame(VIRIDIS[np.rint(v[np.ix_(idx, idx)] * 255).astype(int)], *outline(size, view, shown)), legend]) for v in scaled]


def check(arrays):
    if len(arrays) > 600:
        raise ValueError(f"{len(arrays)} images is more than the 600 one request takes")
    if len(arrays) > 20 and max(max(a.shape[:2]) for a in arrays) > 3000:
        raise ValueError(f"{len(arrays)} images is more than 20, so no side may pass 3000 px")


def arrays(level, tile, a, b, size, view, shown, modes):
    pooled, m = window(level, tile, a, b, size, view), np.iinfo(level.dtype).max
    build = {
        "flat": lambda: flat(pooled, size, shown, m),
        "xsec": lambda: xsec(pooled, size, shown, m),
        "sheet": lambda: [sheet(pooled, size, shown, m, a, "rgb" in modes)],
        "stats": lambda: maps(pooled, size, shown, m),
    }
    return [image for mode in MODES if mode in modes for image in build[mode]()]


def images(level, tile, a, b, size, view, shown, modes):
    views = arrays(level, tile, a, b, size, view, shown, modes)
    check(views)
    return [imagecodecs.png_encode(image) for image in views]


def describe(modes, a, b, size, view, shown):
    cols, p = layout(b - a, shown)
    pstart, psquare = outline(size, view, p)
    cuts = ", ".join(str(((view - size) // 2 + size * k // 4) * shown // view) for k in (1, 2, 3))
    colour = "red, green and blue show the layer before, the layer itself and the layer after" if "rgb" in modes else "brighter is denser"
    fields = {"shown": shown, "cuts": cuts, "stretch": STRETCH, "a": a, "last": b - 1, "p": p, "cols": cols, "pstart": pstart, "pend": pstart + psquare - 1, "colour": colour}
    return " ".join(SENTENCES[mode].format(the="The next" if i else "The", **fields) for i, mode in enumerate(m for m in MODES if m in modes))
