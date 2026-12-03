import numpy as np
import pytest

from scrolllab import render

A, B, SIZE, VIEW, SHOWN = 1, 4, 16, 32, 128
TILE = {"y": 8, "x": 8}
LEVEL = np.random.default_rng(0).integers(40, 61, (4 * B, VIEW, VIEW), np.uint8)
POOLED = LEVEL[4 * A :].reshape(B - A, 4, VIEW, VIEW).mean(1)
UNLABELLED = np.ones((VIEW, VIEW), bool)
UNLABELLED[:7, :5] = False


def views(level, modes):
    pooled = level[4 * A :].reshape(B - A, 4, VIEW, VIEW).mean(1)
    images = render.arrays(level, TILE, A, B, SIZE, VIEW, SHOWN, ["xsec", "sheet", "stats", *modes])
    cuts = [pooled[:, i] for i in (12, 16, 20)] + [pooled[:, :, i] for i in (12, 16, 20)]
    for image, cut in zip(images[:6], cuts, strict=True):
        yield image[::8, 2::4], cut, np.full(cut.shape, True), 255, np.arange(256)
    for k, v in enumerate(pooled):
        y, x = k // 2 * (SHOWN + render.GUTTER), k % 2 * (SHOWN + render.GUTTER)
        yield images[6][y + 2 : y + SHOWN : 4, x + 2 : x + SHOWN : 4], v, UNLABELLED, 255, np.arange(256)
    for image, v, scale in zip(images[7:], render.stats(pooled), (127.5, B - A - 1, 255, 255), strict=True):
        yield image[2:SHOWN:4, 2::4], v, np.full(v.shape, True), scale, render.VIRIDIS


def test_stretch_maps_each_views_1st_and_99th_percentiles_to_the_ends():
    assert (LEVEL.min(), LEVEL.max()) == (40, 60)
    for cells, v, shown, _, palette in views(LEVEL, ["stretch"]):
        lo, hi = np.percentile(v, (1, 99))
        assert (cells[(v <= lo) & shown] == palette[0]).all()
        assert (cells[(v >= hi) & shown] == palette[-1]).all()


def test_without_stretch_views_keep_the_fixed_scale():
    for cells, v, shown, scale, palette in views(LEVEL, []):
        assert np.array_equal(cells[shown], palette[np.rint(np.clip(v / scale, 0, 1) * 255).astype(int)][shown])


def test_stretched_stats_print_each_maps_low_and_high_end_under_its_strip():
    images = render.arrays(LEVEL, TILE, A, B, SIZE, VIEW, SHOWN, ["stats", "stretch"])
    for image, v, offset in zip(images, render.stats(POOLED), (0, A, 0, 0), strict=True):
        lo, hi = (render.label(round(end) + offset) for end in np.percentile(v, (1, 99)))
        band = np.zeros((28, SHOWN, 3), np.uint8)
        band[:, : lo.shape[1]] = lo[..., None]
        band[:, SHOWN - hi.shape[1] :] = hi[..., None]
        assert image.shape == (SHOWN + render.LEGEND + 28, SHOWN, 3)
        assert np.array_equal(image[SHOWN + render.LEGEND :], band)


@pytest.mark.filterwarnings("error")
def test_stretch_encodes_a_view_with_equal_percentiles_as_0():
    for cells, _, shown, _, palette in views(np.full((4 * B, VIEW, VIEW), 50, np.uint8), ["stretch"]):
        assert (cells[shown] == palette[0]).all()
