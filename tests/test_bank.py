import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import imagecodecs
import numpy as np
import pytest

from scrolllab import bank, crop, h2h, holdbacks, models, render, score
from tests import test_h2h
from tests.test_h2h import BANK, MODEL, number, run_h2h, write_bank

bucket, labels, scan = test_h2h.bucket, test_h2h.labels, test_h2h.scan
C = h2h.CONTESTS["a"]
SEALED = {"pherc1-a"}
SHALLOW = {"pherc5-e": (4, 512, 512)}
TILE = 4 * bank.tokens((1024, 1024))
PANEL = (256, 1168)


@pytest.fixture
def srcs(tmp_path, bucket, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_bank(bucket, BANK | SHALLOW, listed=SEALED)
    return bank.segments(json.loads(Path("data/bank/sources.json").read_text()), SEALED)


def build(srcs, examples, budget=400000, seed=0, out="out", sealed=SEALED):
    return h2h.build_bank(Path(out), [0, 2], C, ["flat"], examples, budget, seed, srcs, sealed)


def test_sealed_segment_never_listed_and_refused_on_tiles(srcs):
    assert srcs == {s: f"{s}_src" for s in BANK | SHALLOW}
    with pytest.raises(ValueError, match=r"^bank examples lie on sealed pherc4-d$"):
        build(srcs, "10", sealed={"pherc4-d"})
    assert not Path("out").exists()


def test_listed_segment_without_src_refused_before_any_call(scan, bucket, monkeypatch):
    write_bank(bucket, BANK, listed=["pherc6-f", "pherc7-g"])
    monkeypatch.setattr(models, "client", lambda: pytest.fail("a refused bank made a client"))
    with pytest.raises(ValueError, match=r"^--bank-sources has no src for pherc6-f, pherc7-g$"):
        run_h2h(monkeypatch, "ask", "--price", "5,25", "--examples", "10")
    assert not MODEL.exists()


def test_segments_lists_folders_non_recursively_and_refuses_empty_listing(monkeypatch):
    calls, folders = [], ["pherc1-a", "pherc4-d"]
    listing = {
        False: [SimpleNamespace(type="directory", path=f"{holdbacks.MASKS}/{s}") for s in folders],
        True: [SimpleNamespace(type="file", path=f"{holdbacks.MASKS}/{s}/0") for s in folders],
    }

    def list_bucket_tree(bucket_id, **kwargs):
        calls.append((bucket_id, kwargs))
        return listing[kwargs.get("recursive", True)]

    monkeypatch.setattr(crop, "list_bucket_tree", list_bucket_tree)
    assert bank.segments({"pherc4-d": {"src": "pherc4-d_src"}}, SEALED) == {"pherc4-d": "pherc4-d_src"}
    assert calls == [(crop.BUCKET, {"prefix": holdbacks.MASKS, "recursive": False})]
    for entries, n in ((listing[True], 2), ([], 0)):
        listing[False] = entries
        with pytest.raises(ValueError, match=rf"^{holdbacks.MASKS} lists {n} entries and no segment folders$"):
            bank.segments({}, SEALED)


@pytest.mark.parametrize("n", [10, 50, 200])
def test_bank_balances_above_and_below_split(n, srcs):
    _, tiles = build(srcs, str(n))
    assert [t["label_share"] > h2h.SPLIT for t in tiles] == [True, False] * (n // 2)


def test_short_supply_refused_by_pick(tmp_path, bucket, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_bank(bucket, {"pherc4-d": (8, 512, 512)})
    with pytest.raises(ValueError, match=r"^mask holds 32 tiles with label_share > 0.1 and 32 at or below; 100 of each are needed$"):
        build({"pherc4-d": "pherc4-d_src"}, "200")
    assert not Path("out").exists()


def test_packed_images_stay_within_limits_and_oversized_panel_refused(srcs):
    pngs, tiles = build(srcs, "200")
    sheets = [imagecodecs.png_decode(p) for p in pngs]
    assert [s.shape for s in sheets] == [(2336, 2340, 3)] * 11 + [(256, 2340, 3)]
    render.check(sheets)
    ink = score.read_zarr(holdbacks.LABELS / "pherc4-d_inklabels.zarr")[0]
    for i, x in enumerate((0, PANEL[1] + render.GUTTER)):
        first = sheets[0][:256, x : x + PANEL[1]]
        assert number(first[..., 0]) == i + 1
        heat = render.VIRIDIS[np.rint(h2h.truth(ink, tiles[i], C.size) * 255).astype(int)].repeat(8, 0).repeat(8, 1)
        assert np.array_equal(first[:128, -128:], heat)
    with pytest.raises(ValueError, match=r"^a 128 x 2632 panel passes the 2576 px long edge$"):
        bank.panel([np.zeros((16, 2500), np.uint8)], np.zeros((16, 16)), 1)


def test_max_stops_under_budget(srcs):
    pngs, tiles = build(srcs, "max", budget=10000)
    used = sum(bank.tokens(imagecodecs.png_decode(p).shape) for p in pngs)
    assert len(tiles) == 10
    assert used == sum(map(bank.tokens, bank.sizes(10, PANEL)))
    assert used + TILE <= 10000 < sum(map(bank.tokens, bank.sizes(12, PANEL))) + TILE
    with pytest.raises(ValueError, match=rf"^a budget of {TILE} tokens holds no 2 examples beside the tile's {TILE}$"):
        build(srcs, "max", budget=TILE, out="none")
    assert not Path("none").exists()


def test_manifest_stable_for_a_seed(srcs):
    manifests = []
    for seed, out in ((0, "a"), (0, "b"), (1, "c")):
        pngs, _ = build(srcs, "10", seed=seed, out=out)
        manifests.append(json.loads(Path(out, "bank.json").read_text()))
        assert manifests[-1]["sha256"] == [hashlib.sha256(p).hexdigest() for p in pngs]
    assert manifests[0] == manifests[1]
    assert manifests[0]["tiles"] != manifests[2]["tiles"]
    blank = {"tiles": None, "sha256": None}
    assert manifests[0] | blank == {"seed": 0, "examples": 10, "segments": list(BANK), "shallow": list(SHALLOW)} | blank
