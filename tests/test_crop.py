import json
import shutil
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile
import zarr

from scrolllab import crop

SHAPE, CHUNKS, FILL = (2, 300, 260), (2, 128, 128), 7
ROOT = "ink/PHercX/SEG/SEG.zarr/1"
ABSENT = "0.1.1"
WINDOW = (130, 140, 170, 120)


@pytest.mark.parametrize(
    "shape, window, snapped, keys",
    [
        ((65, 512, 512), (128, 256, 128, 128), (128, 256, 128, 128), ["0.1.2"]),
        ((65, 512, 512), (100, 50, 100, 300), (0, 0, 256, 384), ["0.0.0", "0.0.1", "0.0.2", "0.1.0", "0.1.1", "0.1.2"]),
        ((65, 32249, 1024), (32200, 0, 49, 128), (32128, 0, 121, 128), ["0.251.0"]),
    ],
)
def test_plan_snaps(shape, window, snapped, keys):
    assert crop.plan(shape, (65, 128, 128), window) == (snapped, keys)


@pytest.mark.parametrize(
    "window",
    [(-1, 0, 10, 10), (0, -1, 10, 10), (0, 0, 0, 10), (0, 0, 10, 0), (250, 0, 51, 10), (0, 200, 10, 61)],
)
def test_plan_refuses_window_outside_shape(window):
    with pytest.raises(ValueError, match=r"shape \(2, 300, 260\)"):
        crop.plan(SHAPE, CHUNKS, window)


@pytest.fixture
def bucket(tmp_path, monkeypatch):
    root = tmp_path / "bucket"
    level = root / ROOT
    level.mkdir(parents=True)
    src = np.random.default_rng(0).integers(0, 256, SHAPE, dtype=np.uint8)
    (level / ".zarray").write_text(json.dumps({
        "zarr_format": 2, "shape": SHAPE, "chunks": CHUNKS, "dtype": "|u1", "compressor": None,
        "fill_value": FILL, "order": "C", "filters": None, "dimension_separator": ".",
    }))
    padded = np.zeros((2, 384, 384), np.uint8)
    padded[:, :300, :260] = src
    for y in range(3):
        for x in range(3):
            if f"0.{y}.{x}" != ABSENT:
                (level / f"0.{y}.{x}").write_bytes(padded[:, y * 128:(y + 1) * 128, x * 128:(x + 1) * 128].tobytes())
    src[:, 128:256, 128:256] = FILL
    labels = np.random.default_rng(1).integers(0, 256, (600, 520), dtype=np.uint8)
    mask = np.random.default_rng(2).integers(0, 2, (300, 260), dtype=np.uint8)
    tifffile.imwrite(level.parents[1] / "SEG_inklabels.tif", labels)
    tifffile.imwrite(level.parents[1] / "SEG_supervision_mask.tif", mask)

    downloads = []

    def list_bucket_tree(bucket_id, prefix=None, **_):
        assert bucket_id == crop.BUCKET
        return [
            SimpleNamespace(type="file", path=f"{prefix}/{p.name}", size=p.stat().st_size)
            for p in (root / prefix).iterdir()
        ]

    def download_bucket_files(bucket_id, files, **_):
        assert bucket_id == crop.BUCKET
        for remote, local in files:
            path = remote if isinstance(remote, str) else remote.path
            downloads.append(path)
            shutil.copyfile(root / path, local)

    monkeypatch.setattr(crop, "list_bucket_tree", list_bucket_tree)
    monkeypatch.setattr(crop, "download_bucket_files", download_bucket_files)
    return SimpleNamespace(src=src, labels=labels, mask=mask, downloads=downloads)


def test_fetch_equals_source_slice(bucket, tmp_path):
    out = tmp_path / "out"
    snapped, count, size = crop.fetch("PHercX/SEG", 1, WINDOW, out)
    assert snapped == (128, 128, 172, 132)
    assert count == 3
    assert size == sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    arr = zarr.open(str(out / "0"), mode="r")
    assert isinstance(arr, zarr.Array)
    np.testing.assert_array_equal(arr[:], bucket.src[:, 128:300, 128:260])


def test_refetch_downloads_no_chunk(bucket, tmp_path):
    crop.fetch("PHercX/SEG", 1, WINDOW, tmp_path / "out")
    bucket.downloads.clear()
    assert crop.fetch("PHercX/SEG", 1, WINDOW, tmp_path / "out")[1] == 0
    assert [d for d in bucket.downloads if d.startswith(f"{ROOT}/0.")] == []


def test_labels_cropped_and_recorded(bucket, tmp_path):
    out = tmp_path / "out"
    (y0, x0, h, w), _, _ = crop.fetch("PHercX/SEG", 1, WINDOW, out)
    np.testing.assert_array_equal(
        tifffile.imread(out / "SEG_inklabels.tif"), bucket.labels[2 * y0:2 * (y0 + h):2, 2 * x0:2 * (x0 + w):2]
    )
    np.testing.assert_array_equal(tifffile.imread(out / "SEG_supervision_mask.tif"), bucket.mask[y0:y0 + h, x0:x0 + w])
    assert json.loads((out / "crop.json").read_text()) == {
        "source": f"hf://buckets/scrollprize/datasets/{ROOT}",
        "level": 1,
        "window": [128, 128, 172, 132],
        "window_level0": [256, 256, 344, 264],
        "tif_sizes": {"SEG_inklabels.tif": [600, 520], "SEG_supervision_mask.tif": [300, 260]},
        "huggingface_hub": "2.4.0",
        "fetched": date.today().isoformat(),
    }


@pytest.mark.live
def test_live_level5_chunk_decodes(tmp_path):
    crop.fetch("phercparis4/w00_20231016151002", 5, (0, 0, 128, 128), tmp_path)
    assert (tmp_path / "0" / "0.0.0").is_file()
    compressor = json.loads((tmp_path / "0" / ".zarray").read_text())["compressor"]
    assert (compressor["id"], compressor["cname"]) == ("blosc", "zstd")
    arr = np.asarray(zarr.open_array(str(tmp_path / "0"), mode="r")[:])
    assert (arr.shape, arr.dtype) == ((65, 128, 128), np.uint8)
