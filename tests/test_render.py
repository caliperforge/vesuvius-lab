import imagecodecs
import numpy as np
import pytest

from scrolllab import bank, render

A, B, SIZE, VIEW, SHOWN = 1, 4, 16, 32, 128
TILE = {"y": 8, "x": 8}
N, CENTRE = 27, {"y": 488, "x": 488}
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


@pytest.fixture(scope="module")
def noise():
    return np.random.default_rng(0).integers(0, 256, (4 * (A + N), 1040, 1040), np.uint8)


def sheets(noise):
    return render.images(noise, CENTRE, A, A + N, 64, 1040, 1040, ["sheet", "rgb"])


def test_noise_sheet_over_cap_shrinks_to_one_image(noise):
    [p0] = render.arrays(noise, CENTRE, A, A + N, 64, 1040, 1040, ["sheet", "rgb"])
    assert render.b64(imagecodecs.png_encode(p0)) > render.MAX_BASE64
    [png], fit = sheets(noise)
    assert fit == (260, 1)
    assert render.b64(png) <= render.MAX_BASE64
    assert imagecodecs.png_decode(png).shape == (5 * 264 - 4, 6 * 264 - 4, 3)


def test_two_sheets_split_layers_with_absolute_labels(noise, monkeypatch):
    monkeypatch.setattr(render, "MAX_BASE64", 5_500_000)
    pngs, fit = sheets(noise)
    assert fit == (307, 2)
    first, second = (imagecodecs.png_decode(png) for png in pngs)
    assert first.shape == second.shape == (4 * 311 - 4, 4 * 311 - 4, 3)
    assert all(render.b64(png) <= 5_500_000 for png in pngs)
    tag = render.label(A)
    assert (first[: tag.shape[0], : tag.shape[1], 0] == tag).all()
    for sheet, k, i in ((first, 13, 13), (second, 14, 0), (second, 26, 12)):
        panel = sheet[i // 4 * 311 :][:307, i % 4 * 311 :][:, :307]
        tag = render.label(A + k)
        assert (panel[: tag.shape[0], : tag.shape[1], 0] == tag).all()
    corner = np.s_[-20:, -20:]
    assert np.array_equal(second[:307, :307][corner][..., 0], first[3 * 311 :][:307, 311:][:, :307][corner][..., 1])
    assert render.describe(["sheet", "rgb"], A, A + N, 64, 1040, 1040, fit) == (
        "The 2 images (sheet) are a contact sheet of layers 1-27, layers 1-14 in the first and 15-27 in the second, one 307 x 307 panel of"
        " the view per layer, 4 to a row, each numbered top left with its layer and outlining the square at rows and columns 144-161; red,"
        " green and blue show the layer before, the layer itself and the layer after."
    )


def test_images_encode_and_pack_refuse_over_cap(noise, monkeypatch):
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="passes the 9000000 byte cap"):
        render.encode([rng.integers(0, 256, (2000, 2000, 3), np.uint8)])
    with pytest.raises(ValueError, match="passes the 9000000 byte cap"):
        bank.pack(list(rng.integers(0, 256, (4, 1000, 1000, 3), np.uint8)))
    small = rng.integers(0, 256, (10, 10), np.uint8)
    monkeypatch.setattr(render, "MAX_BASE64", render.b64(imagecodecs.png_encode(small)))
    render.encode([small])
    monkeypatch.setattr(render, "MAX_BASE64", render.MAX_BASE64 - 1)
    with pytest.raises(ValueError):
        render.encode([small])
    monkeypatch.setattr(render, "MAX_BASE64", 1_000_000)
    with pytest.raises(ValueError, match="even as 2 images of 260 px panels"):
        sheets(noise)
