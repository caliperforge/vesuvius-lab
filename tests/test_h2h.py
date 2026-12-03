import hashlib
import itertools
import json
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import imagecodecs
import numpy as np
import pytest
import tifffile
import zarr

from scrolllab import (
    board,
    h2h,
    holdbacks,
    models,
    records,
    render,
    run,
    score,
    train_villa,
)
from tests import test_holdbacks
from tests.test_holdbacks import ATTRS, group_files
from tests.test_models import RESULT, Sdk
from tests.test_records import RUN
from tests.test_score import stack, write_group

bucket = test_holdbacks.bucket
SHAPES = {"pherc1-a": (1024, 1536), "pherc2-b": (1536, 1024), "pherc3-c": (1280, 1280)}
SHAPE_B = (4096, 4096)
SCANS = {"pherc1-a": (8, 32, (112, 48, 176, 176)), "pherc2-b": (12, 20, (70, 30, 110, 110)), "pherc3-c": (16, 16, (56, 24, 88, 88))}
RECORD = {"model": "villa hybrid_3d2d", "checkpoint": "a.pth", "commit": "abc123", "input_hash": "0" * 64, "options": {"card": "Tesla T4"}, "seconds": 10.0, "cost": 0.5}
ARM_C = {"43@75000": ("seed43_step75000", (43,)), "ensemble@75000": ("ensemble_step75000", (42, 43))}
GRID = np.arange(256).reshape(16, 16) / 255
MODEL = Path("data/h2h/claude-opus-5-5")
BANK = {"pherc4-d": (8, 1024, 1024)}
UPLOADS = {}


def answer(*blocks):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_creation_input_tokens=0, cache_read_input_tokens=0)
    return SimpleNamespace(content=list(blocks), usage=usage)


def text(grid):
    return SimpleNamespace(type="text", text=json.dumps({"grid": grid}))


class Stub:
    def __init__(self, answers):
        self.answers, self.calls, self.messages, self.files = answers, [], self, self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.answers(len(self.calls) - 1)

    def upload(self, *, file, expires_in_seconds):
        UPLOADS[file[0]] = file[1]
        return SimpleNamespace(id=file[0])


def write_zarr(path, a):
    zarr.create_array(str(path), shape=a.shape, chunks=a.shape, dtype=a.dtype, zarr_format=2, overwrite=True)[:] = a


def run_h2h(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["h2h", *flags])
    h2h.main()


def windows(a, tiles):
    size = h2h.CONTESTS["b"].size
    return [a[t["y"] : t["y"] + size, t["x"] : t["x"] + size] for t in tiles["tiles"]]


def cuts(arrays, tiles):
    size = h2h.CONTESTS["a"].size
    return [arrays[t["segment"]][t["y"] : t["y"] + size, t["x"] : t["x"] + size] for t in tiles["tiles"]]


def read_tiles(out="data/h2h"):
    return json.loads(Path(out, "tiles.json").read_text())


def masks():
    rows = {s: np.arange(shape[0]) % 256 for s, shape in SHAPES.items()}
    return {s: np.broadcast_to(((rows[s] < 48) | (rows[s] >= 56))[:, None], shape).astype(np.uint8) for s, shape in SHAPES.items()}


def tif(segment, entry):
    name = f"{segment}_{ARM_C[entry][0]}"
    return Path("data/runs", name, f"{name}.tif")


def write_masks_b(validation, supervision):
    write_zarr("mask.zarr", validation)
    write_zarr(holdbacks.LABELS / f"{h2h.CONTESTS['b'].segment}_supervision_mask.zarr", supervision)
    return (validation > 0) | (supervision > 0)


def write_bank(bucket, scans, listed=()):
    rng = np.random.default_rng(2)
    for segment, (slices, *shape) in scans.items():
        labels = (rng.random(shape) < np.where(np.arange(shape[1]) < shape[1] // 2, 0.3, 0.02)).astype(np.uint8)
        write_zarr(holdbacks.LABELS / f"{segment}_inklabels.zarr", labels)
        write_zarr(holdbacks.LABELS / f"{segment}_supervision_mask.zarr", np.ones(shape, np.uint8))
        write_zarr(f"{segment}_src/2", np.broadcast_to((np.arange(slices) * 16).astype(np.uint8)[:, None, None], (slices, *shape)))
    for segment in (*scans, *listed):
        (bucket.root / holdbacks.MASKS / segment).mkdir(parents=True)
    Path("data/bank").mkdir(parents=True)
    Path("data/bank/sources.json").write_text(json.dumps({s: {"src": f"{s}_src"} for s in scans}))


@pytest.fixture
def labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    Path("data/h2h").mkdir(parents=True)
    labels, sources = {}, {}
    for segment, shape in SHAPES.items():
        labels[segment] = (rng.random(shape) < np.where(np.arange(shape[1]) < shape[1] // 2, 0.3, 0.02)).astype(np.uint8)
        sources[segment] = {"src": "s3://bucket/scan.zarr/", "labels": f"{segment}_inklabels.zarr", "mask": f"{segment}_validation_mask.zarr"}
        write_zarr(sources[segment]["labels"], labels[segment])
        write_zarr(sources[segment]["mask"], masks()[segment])
    *held, extra = SHAPES
    Path("data/holdbacks.json").write_text(json.dumps({s: sources[s] for s in held}))
    Path("data/h2h/sources.json").write_text(json.dumps({extra: sources[extra]}))
    return labels


@pytest.fixture
def preds(labels, monkeypatch):
    run_h2h(monkeypatch, "tiles")
    rng = np.random.default_rng(1)
    preds = {entry: {} for entry in ARM_C}
    for entry in ARM_C:
        for segment, lab in labels.items():
            tif(segment, entry).parent.mkdir(parents=True)
            preds[entry][segment] = (lab * 100 + rng.integers(0, 156, lab.shape)).astype(np.uint8)
            tifffile.imwrite(tif(segment, entry), preds[entry][segment])
            records.write_run(tif(segment, entry).parent / "run.json", RECORD)
    return preds


@pytest.fixture
def scan(labels, monkeypatch):
    for path in ("data/holdbacks.json", "data/h2h/sources.json"):
        sources = json.loads(Path(path).read_text())
        for segment in sources:
            slices, step, _ = SCANS[segment]
            sources[segment]["src"] = f"{segment}_src"
            write_zarr(f"{segment}_src/2", np.broadcast_to((np.arange(slices) * step).astype(np.uint8)[:, None, None], (slices, *SHAPES[segment])))
        Path(path).write_text(json.dumps(sources))
    run_h2h(monkeypatch, "tiles")


@pytest.fixture
def contest_b(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    holes = np.kron((np.indices((128, 128)) % 4 == 0).all(0), np.ones((32, 32), bool))
    labels = (rng.random(SHAPE_B) < np.where(np.arange(SHAPE_B[1]) < SHAPE_B[1] // 2, 0.3, 0.02)).astype(np.uint8)
    labels[holes] = 1
    Path("data").mkdir()
    sources = {"src": "src", "labels": "labels.zarr", "mask": "mask.zarr"}
    Path("data/holdbacks.json").write_text(json.dumps({h2h.CONTESTS["b"].segment: sources}))
    write_zarr("labels.zarr", labels)
    validation, supervision = np.zeros(SHAPE_B, np.uint8), np.zeros(SHAPE_B, np.uint8)
    validation[:, : SHAPE_B[1] // 2] = 1
    supervision[:, SHAPE_B[1] // 2 :] = 1
    validation[holes] = supervision[holes] = 0
    return labels, write_masks_b(validation, supervision)


def ask(monkeypatch, answers, *flags):
    stub = Stub(answers)
    monkeypatch.setattr(models, "client", lambda: stub)
    monkeypatch.setattr(models, "FLAG", Path.cwd() / "api_credit_out")
    run_h2h(monkeypatch, "ask", "--price", "5,25", *flags)
    return stub.calls


def images(call):
    return [UPLOADS[b["source"]["file_id"]] for b in call["messages"][0]["content"] if b["type"] == "image"]


def number(panel):
    cells = (panel[: 7 * render.SCALE : render.SCALE, :: render.SCALE] == 255).astype(int)
    glyphs = ("".join(map(str, cells[1:6, 1 + 4 * i : 4 + 4 * i].ravel())) for i in itertools.count())
    return int("".join(str(render.FONT.index(g)) for g in itertools.takewhile(render.FONT.__contains__, glyphs)))


def test_same_seed_picks_same_tiles_inside_mask(labels, monkeypatch):
    picks = []
    for seed in (0, 0, 1):
        run_h2h(monkeypatch, "tiles", "--seed", str(seed))
        picks.append(read_tiles())
    first = picks[0]
    assert first == picks[1]
    assert first["tiles"] != picks[2]["tiles"]
    assert {**first, "tiles": None} == {"seed": 0, "size": 64, "shapes": {s: list(shape) for s, shape in SHAPES.items()}, "tiles": None}
    assert len(first["tiles"]) == 60
    assert sum(t["label_share"] > 0.10 for t in first["tiles"]) == 30
    assert {t["segment"] for t in first["tiles"]} == set(SHAPES)
    covers = []
    for i, (t, m, lab) in enumerate(zip(first["tiles"], cuts(masks(), first), cuts(labels, first))):
        assert set(t) == {"segment", "y", "x", "label_share"}
        assert t["y"] % 64 == t["x"] % 64 == 0
        covers.append(m.mean())
        assert t["label_share"] == (lab[m > 0] > 0).mean()
        assert all(t["segment"] != u["segment"] or abs(t["y"] - u["y"]) >= 64 or abs(t["x"] - u["x"]) >= 64 for u in first["tiles"][:i])
    assert 0.75 <= min(covers) < 1


def test_too_small_mask_refused(labels, monkeypatch):
    first, *rest = SHAPES
    for segment in rest:
        write_zarr(f"{segment}_validation_mask.zarr", np.zeros(SHAPES[segment], np.uint8))
    mask = np.zeros(SHAPES[first], np.uint8)
    mask[:320, 384:1152] = 1
    mask[256:320, 1088:1152] = 0
    write_zarr(f"{first}_validation_mask.zarr", mask)
    with pytest.raises(ValueError, match=r"^masks hold 30 tiles with label_share > 0.1 and 29 at or below; 30 of each are needed$"):
        run_h2h(monkeypatch, "tiles")
    assert not Path("data/h2h/tiles.json").exists()
    mask[256:320, 1088:1152] = 1
    write_zarr(f"{first}_validation_mask.zarr", mask)
    run_h2h(monkeypatch, "tiles")
    tiles = read_tiles()["tiles"]
    assert len(tiles) == 60
    assert sum(t["label_share"] > 0.10 for t in tiles) == 30


def test_arm_c_output_parses_as_stage_contract(preds, monkeypatch):
    first = next(iter(SHAPES))
    tifffile.imwrite(tif(first, "ensemble@75000"), np.zeros((1024, 1500), np.uint8))
    with pytest.raises(ValueError, match=rf"^{re.escape(str(tif(first, 'ensemble@75000')))} has shape \(1024, 1500\), not tiles.json's \(1024, 1536\)$"):
        run_h2h(monkeypatch, "crop")
    assert not any(Path("data/h2h", f"villa_{name}").exists() for name, _ in ARM_C.values())
    tifffile.imwrite(tif(first, "ensemble@75000"), preds["ensemble@75000"][first])
    run_h2h(monkeypatch, "crop")
    tiles = read_tiles()
    for entry, (name, seeds) in ARM_C.items():
        probs, record = h2h.read_stage(Path("data/h2h", f"villa_{name}"), 60, 64)
        assert np.array_equal(np.rint(probs.astype(np.float32) * 255), np.stack(cuts(preds[entry], tiles)))
        assert record == {
            "model": "villa hybrid_3d2d",
            "checkpoint": [run.checkpoint(seed, 75000) for seed in seeds],
            "commit": "abc123",
            "input_hash": hashlib.sha256(b"".join(tif(s, entry).read_bytes() for s in sorted(SHAPES))).hexdigest(),
            "options": {"run": entry},
            "seconds": 30.0,
            "cost": 1.5,
        }


@pytest.mark.parametrize(
    "n, value, dtype, drop, match",
    [
        (60, 0.5, "float16", "cost", "lacks cost"),
        (60, 0.5, "float32", None, "is float32, not float16"),
        (59, 0.5, "float16", None, r"has shape \(59, 64, 64\), not \(60, 64, 64\)"),
        (60, 1.5, "float16", None, r"outside \[0, 1\]"),
        (60, -0.5, "float16", None, r"outside \[0, 1\]"),
        (60, np.nan, "float16", None, r"outside \[0, 1\]"),
    ],
)
def test_contract_reader_refuses_bad_map_or_record(n, value, dtype, drop, match, tmp_path):
    write_zarr(tmp_path / "map.zarr", np.full((n, 64, 64), value, dtype))
    (tmp_path / "run.json").write_text(json.dumps({k: v for k, v in RUN.items() if k != drop}))
    with pytest.raises(ValueError, match=match):
        h2h.read_stage(tmp_path, 60, 64)


def test_score_range_contains_point_score(preds, labels, monkeypatch):
    run_h2h(monkeypatch, "crop")
    run_h2h(monkeypatch, "score")
    lines = json.loads(Path("results/h2h.json").read_text())
    tiles = read_tiles()
    unmasked = np.stack(cuts(masks(), tiles)) == 0
    assert unmasked.any()
    for name, _ in ARM_C.values():
        probs, record = h2h.read_stage(Path("data/h2h", f"villa_{name}"), 60, 64)
        h2h.write_stage(Path("data/h2h", f"villa_{name}"), np.where(unmasked, 1 - probs, probs), record)
    run_h2h(monkeypatch, "score")
    assert json.loads(Path("results/h2h.json").read_text()) == lines
    arms = {f"villa_{name}": entry for entry, (name, _) in ARM_C.items()}
    assert [line["arm"] for line in lines] == sorted(arms)
    truth = np.hstack(cuts(labels, tiles)), np.hstack(cuts(masks(), tiles))
    for line in lines:
        assert line["auc_lo"] <= line["auc"] <= line["auc_hi"]
        assert line["bacc_lo"] <= line["balanced_accuracy"] <= line["bacc_hi"]
        assert line["blocks"] == 60
        assert {k: line[k] for k in ("model", "seconds", "cost")} == {"model": "villa hybrid_3d2d", "seconds": 30.0, "cost": 1.5}
        expected = score.score(np.hstack(cuts(preds[arms[line["arm"]]], tiles)), *truth)
        assert {k: line[k] for k in expected} == expected


def test_ask_output_parses_as_stage_contract(scan, monkeypatch):
    calls = ask(monkeypatch, lambda n: answer(text(GRID.tolist())))
    assert len(calls) == 60
    assert h2h.GRID_SCHEMA["additionalProperties"] is False
    assert not any(f'"{key}"' in json.dumps(h2h.GRID_SCHEMA) for key in ("minItems", "maxItems", "minimum", "maximum"))
    for call, tile in zip(calls, read_tiles()["tiles"]):
        assert call["model"] == "claude-opus-5-5"
        assert call["output_config"] == {"format": {"type": "json_schema", "schema": h2h.GRID_SCHEMA}}
        assert "tools" not in call and "tool_choice" not in call
        prompt = call["messages"][0]["content"][-1]
        assert prompt["type"] == "text"
        assert "one 1024 x 1024 view" in prompt["text"]
        assert "outlined 256 x 256 square at rows and columns 384-639;" in prompt["text"]
        assert "grid[i][j] covers its rows 16i-16i+15 and columns 16j-16j+15." in prompt["text"]
        for png, v in zip(images(call), SCANS[tile["segment"]][2], strict=True):
            image = imagecodecs.png_decode(png)
            assert image.shape == (1024, 1024)
            assert (image[384:640, 384:640] == v).all()
            assert (image[[383, 640], 383:641] == 255).all() and (image[383:641, [383, 640]] == 255).all()
    probs, record = h2h.read_stage(MODEL, 60, 64)
    assert np.array_equal(probs, np.broadcast_to(np.repeat(np.repeat(GRID, 4, 0), 4, 1).astype(np.float16), probs.shape))
    assert re.fullmatch(r"[0-9a-f]{40}", record["commit"])
    assert record["input_hash"] == hashlib.sha256(b"".join(png for call in calls for png in images(call))).hexdigest()
    assert record["options"] == {
        "layers": [0, 2], "price": [5.0, 25.0], "effort": "medium", "backend": "api", "input_tokens": 60000, "output_tokens": 12000, "failed": [], "shown": 1024,
        "modes": ["flat"], "view": 256, "examples": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "cache_cost": 0.0,
    }
    assert (record["model"], record["checkpoint"], record["cost"]) == ("claude-opus-5-5", "claude-opus-5-5", 0.6)


@pytest.mark.parametrize(
    "flags, shapes, square, options",
    [
        (
            ["--xsec", "--sheet", "--rgb", "--stats", "--view", "1040"],
            [(16, 1040)] * 6 + [(1040, 2084, 3)] + [(1056, 1040, 3)] * 4,
            "outlined 64 x 64 square at rows and columns 488-551;",
            {"modes": ["xsec", "sheet", "stats", "rgb"], "view": 1040, "shown": 1040, "panel": [1040] * 60, "sheets": [1] * 60},
        ),
        (
            ["--rgb", "--sheet", "--flat"],
            [(1024, 1024)] * 4 + [(1024, 2052, 3)],
            "outlined 256 x 256 square at rows and columns 384-639;",
            {"modes": ["flat", "sheet", "rgb"], "view": 256, "shown": 1024},
        ),
        (
            ["--xsec", "--stretch"],
            [(16, 1024)] * 6,
            "outlined 256 x 256 square at rows and columns 384-639;",
            {"modes": ["xsec", "stretch"], "view": 256, "shown": 1024},
        ),
    ],
)
def test_ask_records_modes_and_view(flags, shapes, square, options, scan, monkeypatch):
    calls = ask(monkeypatch, lambda n: answer(text(GRID.tolist())), *flags)
    assert len(calls) == 60
    assert all(len(images(call)) == len(shapes) and square in call["messages"][0]["content"][-1]["text"] for call in calls)
    assert [imagecodecs.png_decode(png).shape for png in images(calls[0])] == shapes
    ending = render.SENTENCES["stretch"] + " Score only the outlined"
    assert all((ending in call["messages"][0]["content"][-1]["text"]) == ("--stretch" in flags) for call in calls)
    _, record = h2h.read_stage(MODEL, 60, 64)
    assert {k: record["options"][k] for k in options} == options


def test_bank_prefix_opens_every_request(scan, bucket, monkeypatch):
    write_bank(bucket, BANK, listed=SHAPES)

    def cached(n):
        reply = answer(text(GRID.tolist()))
        reply.usage.cache_creation_input_tokens, reply.usage.cache_read_input_tokens = (500, 0) if n == 0 else (0, 500)
        return reply

    calls = ask(monkeypatch, cached, "--examples", "10")
    manifest = json.loads((MODEL / "bank.json").read_text())
    k = len(manifest["sha256"])
    assert (manifest["examples"], manifest["segments"], k) == (10, list(BANK), 1)
    for call in calls:
        content = call["messages"][0]["content"]
        assert [hashlib.sha256(png).hexdigest() for png in images(call)[:k]] == manifest["sha256"]
        assert content[k] == {"type": "text", "text": h2h.BANK.format(k=k, n=10, size=64, view=256, grid=16), "cache_control": {"type": "ephemeral"}}
        assert [b["type"] for b in content[k + 1 :]] == ["image"] * 4 + ["text"]
    _, record = h2h.read_stage(MODEL, 60, 64)
    assert record["input_hash"] == hashlib.sha256(b"".join(png for call in calls for png in images(call)[k:])).hexdigest()
    cache = {"examples": 10, "cache_creation_input_tokens": 500, "cache_read_input_tokens": 29500}
    assert {key: record["options"][key] for key in cache} == cache
    assert record["options"]["cache_cost"] == pytest.approx((500 * 1.25 + 29500 * 0.1) * 5 / 1e6)
    assert record["cost"] == pytest.approx(0.6 + record["options"]["cache_cost"])


@pytest.mark.parametrize(
    "bad",
    [
        answer(SimpleNamespace(type="text", text="not json")),
        answer(text(GRID[:15].tolist())),
        answer(text(np.where(GRID > 0.5, 1.2, GRID).tolist())),
        answer(text(np.where(GRID > 0.5, np.nan, GRID).tolist())),
        answer(SimpleNamespace(type="tool_use", name="ink_grid", input={"grid": GRID.tolist()})),
    ],
)
def test_ask_retries_a_failed_answer_once_then_records_failed_tile(bad, scan, monkeypatch):
    calls = ask(monkeypatch, lambda n: bad if n < 3 else answer(text(GRID.tolist())))
    assert len(calls) == 62
    assert all(len(images(call)) == 4 for call in calls)
    probs, record = h2h.read_stage(MODEL, 60, 64)
    assert record["options"]["failed"] == [0]
    assert record["options"]["input_tokens"] == 62000
    assert not probs[0].any()
    assert np.array_equal(probs[1], np.repeat(np.repeat(GRID, 4, 0), 4, 1).astype(np.float16))
    run_h2h(monkeypatch, "score")
    [line] = json.loads(Path("results/h2h.json").read_text())
    assert line["blocks"] == 59


@pytest.mark.parametrize(
    "flags",
    [
        ["--layers", "0-3"],
        ["--layers", "1-1"],
        ["--layers", "0-1-2"],
        ["--backend", "other"],
        ["--rgb"],
        ["--flat", "--rgb"],
        ["--stretch"],
        ["--flat", "--stretch"],
        ["--view", "64"],
        ["--view", "67"],
        ["--stats", "--layers", "0-1"],
        ["--xsec", "--layers", "1-2"],
    ],
)
def test_ask_refuses_bad_layers_backend_modes_or_view(flags, scan, monkeypatch):
    monkeypatch.setattr(models, "client", lambda: pytest.fail("a refused flag made a client"))
    with pytest.raises(SystemExit):
        run_h2h(monkeypatch, "ask", "--price", "5,25", *flags)
    assert not MODEL.exists()


@pytest.mark.parametrize("backend, spent", [("sdk", 0), ("auto", 3)])
def test_sdk_stage_records_no_cost(backend, spent, scan, monkeypatch):
    def answers(n):
        if n == spent:
            raise RuntimeError(f"Your {models.OUT_OF_CREDIT}")
        return answer(text(GRID.tolist()))

    monkeypatch.setattr(models, "query", Sdk(replace(RESULT, structured_output={"grid": GRID.tolist()})))
    ask(monkeypatch, answers, "--backend", backend)
    probs, record = h2h.read_stage(MODEL, 60, 64)
    assert np.array_equal(probs, np.broadcast_to(np.repeat(np.repeat(GRID, 4, 0), 4, 1).astype(np.float16), probs.shape))
    assert record["cost"] is None
    assert {k: record["options"][k] for k in ("backend", "subscription", "input_tokens")} == {"backend": "sdk", "subscription": True, "input_tokens": 54000 + 100 * spent}
    ledger = models.LEDGER.read_text().splitlines() if models.LEDGER.exists() else []
    assert len(ledger) == spent


@pytest.mark.parametrize("contest", ["a", "b"])
def test_render_shows_padded_view_centred_on_tile_with_outline(contest):
    c = h2h.CONTESTS[contest]
    level = np.random.default_rng(0).integers(0, 16, (16, 192, 192), np.uint8) * 16
    o, r = (c.view - c.size) // 2, c.shown // c.view
    pooled = level.reshape(4, 4, 192, 192).mean(1)
    padded = np.pad(np.stack([pooled.mean(0), *pooled[1:]]), ((0, 0), (o, c.view), (o, c.view)), constant_values=128)
    expected = padded[:, 64 : 64 + c.view, 128 : 128 + c.view].repeat(r, 1).repeat(r, 2).astype(np.uint8)
    lo, hi = 383, 640
    expected[:, [lo, hi], lo : hi + 1] = expected[:, lo : hi + 1, [lo, hi]] = 255
    pngs, _ = render.images(level, {"y": 64, "x": 128}, 0, 4, c.size, c.view, c.shown, ["flat"])
    shown = [imagecodecs.png_decode(png) for png in pngs]
    assert [v.shape for v in shown] == [(1024, 1024)] * 4
    assert np.array_equal(np.stack(shown), expected)
    assert (expected[:, 0] == 128).all() and (expected[:, -1] == 128).all() and (expected[:, :, -1] == 128).all()


def test_xsec_cuts_rows_then_columns_with_depth_down_and_square_marked():
    level = np.random.default_rng(0).integers(0, 16, (12, 512, 512), np.uint8) * 16
    view = level.reshape(3, 4, 512, 512).mean(1)[:, 32:288, 32:288]
    cuts = [view[:, i] for i in (112, 128, 144)] + [view[:, :, i] for i in (112, 128, 144)]
    expected = np.stack(cuts).astype(np.uint8).repeat(8, 1).repeat(4, 2)
    expected[:, :, [383, 640]] = 255
    pngs, _ = render.images(level, {"y": 128, "x": 128}, 0, 3, 64, 256, 1024, ["xsec"])
    shown = [imagecodecs.png_decode(png) for png in pngs]
    assert [v.shape for v in shown] == [(24, 1024)] * 6
    assert np.array_equal(np.stack(shown), expected)


@pytest.mark.parametrize("view", [256, 1040])
@pytest.mark.parametrize("modes, channels", [(["sheet"], (0,)), (["sheet", "rgb"], (-1, 0, 1))])
def test_sheet_fits_long_edge_with_numbered_outlined_panels(view, modes, channels):
    a, n, p = 1, 27, 426
    level = np.broadcast_to(np.repeat(np.arange(a + n) * 8, 4).astype(np.uint8)[:, None, None], (4 * (a + n), 64, 64))
    [png], _ = render.images(level, {"y": 0, "x": 0}, a, a + n, 64, view, view * max(1, 1024 // view), modes)
    sheet = np.atleast_3d(imagecodecs.png_decode(png))
    assert sheet.shape == (5 * p + 16, 2576, len(channels))
    start, square = (view - 64) // 2 * p // view, 64 * p // view
    lo, hi, mid = start - 1, start + square, start + square // 2
    for k in range(n):
        panel = sheet[k // 6 * (p + 4) :][:p, k % 6 * (p + 4) :][:, :p]
        assert (panel[[lo, hi], lo : hi + 1] == 255).all() and (panel[lo : hi + 1, [lo, hi]] == 255).all()
        assert panel[mid, mid].tolist() == [8 * (a + min(max(k + d, 0), n - 1)) for d in channels]
        assert number(panel[..., 0]) == a + k


def test_stats_gives_known_column_through_viridis_with_legend():
    pooled = np.random.default_rng(0).random((4, 8, 8)) * 255
    pooled[:, 5, 7] = [10, 30, 10, 30]
    assert render.stats(pooled)[:, 5, 7].tolist() == [10, 1, 20, 20]
    assert render.VIRIDIS.shape == (256, 3)
    assert render.VIRIDIS[[0, -1]].tolist() == [[0x44, 0x01, 0x54], [0xFD, 0xE7, 0x25]]
    level = np.broadcast_to(np.repeat(np.array([10, 30, 10, 30], np.uint8), 4)[:, None, None], (16, 256, 256))
    pngs, _ = render.images(level, {"y": 96, "x": 96}, 0, 4, 64, 256, 1024, ["stats"])
    shown = [imagecodecs.png_decode(png) for png in pngs]
    for image, i in zip(shown, [20, 85, 20, 20], strict=True):
        expected = np.broadcast_to(render.VIRIDIS[i], (1024, 1024, 3)).copy()
        expected[[383, 640], 383:641] = expected[383:641, [383, 640]] = 255
        assert image.shape == (1040, 1024, 3)
        assert np.array_equal(image[:1024], expected)
        assert (image[1024:] == render.VIRIDIS[np.arange(1024) // 4]).all()


def test_check_refuses_too_many_or_too_large_images():
    for shapes in ([(3001, 1)] + [(1, 1)] * 20, [(1, 1)] * 601):
        with pytest.raises(ValueError):
            render.check([np.zeros(s, np.uint8) for s in shapes])
    for shapes in ([(3000, 1)] * 21, [(1, 3001)] + [(1, 1)] * 19, [(1, 1)] * 600):
        render.check([np.zeros(s, np.uint8) for s in shapes])


def test_missing_labels_and_mask_fetched_once(labels, bucket, monkeypatch):
    run_h2h(monkeypatch, "tiles")
    picked = read_tiles()
    segment = next(iter(SHAPES))
    published = []
    for local in (Path(f"{segment}_inklabels.zarr"), Path(f"{segment}_validation_mask.zarr")):
        group = f"{holdbacks.MASKS}/{segment}/{local.name}"
        (bucket.root / group).parent.mkdir(parents=True, exist_ok=True)
        write_group(bucket.root / group, stack(score.read_zarr(local)[0]), ATTRS)
        shutil.rmtree(local)
        published += group_files(group)
    run_h2h(monkeypatch, "tiles")
    assert read_tiles() == picked
    assert sorted(bucket.downloads) == sorted(published)
    bucket.downloads.clear()
    run_h2h(monkeypatch, "tiles")
    assert bucket.downloads == []


def test_table_prints_one_row_per_arm(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    ranges = {"bacc_lo": 0.7, "bacc_hi": 0.8, "auc_lo": 0.7, "auc_hi": 0.9, "blocks": 40}
    lines = [
        {"arm": arm, "model": "m", "seconds": 10.0, "cost": 0.5, "balanced_accuracy": 0.75, "auc": 0.8, **ranges}
        for arm in ("a", "b")
    ]
    Path("results").mkdir()
    Path("results/h2h.json").write_text(json.dumps(lines))
    run_h2h(monkeypatch, "score", "--table")
    assert capsys.readouterr().out.splitlines() == [
        "| arm | model | seconds | cost | balanced_accuracy | auc |",
        "|---|---|---|---|---|---|",
        "| a | m | 10.0 | 0.5 | 0.75 (0.70–0.80) | 0.80 (0.70–0.90) |",
        "| b | m | 10.0 | 0.5 | 0.75 (0.70–0.80) | 0.80 (0.70–0.90) |",
    ]


def test_contest_b_picks_tiles_covered_by_union_of_masks(contest_b, monkeypatch):
    labels, union = contest_b
    picks = []
    for seed in (0, 0, 1):
        run_h2h(monkeypatch, "--contest", "b", "tiles", "--seed", str(seed))
        picks.append(read_tiles("data/h2h_b"))
    first = picks[0]
    assert first == picks[1]
    assert first["tiles"] != picks[2]["tiles"]
    assert (first["segment"], first["shape"]) == ("pherc0814-46527", list(SHAPE_B))
    assert len(first["tiles"]) == 60
    assert sum(t["label_share"] > 0.10 for t in first["tiles"]) == 30
    covers = []
    for i, (t, m, lab) in enumerate(zip(first["tiles"], windows(union, first), windows(labels, first))):
        assert t["y"] % 64 == t["x"] % 64 == 0
        covers.append(m.mean())
        assert t["label_share"] == (lab[m] > 0).mean()
        assert all(abs(t["y"] - u["y"]) >= 64 or abs(t["x"] - u["x"]) >= 64 for u in first["tiles"][:i])
    assert 0.75 <= min(covers) < 1
    assert not Path("data/h2h").exists()


def test_contest_b_too_few_tiles_refused(contest_b, monkeypatch):
    validation = np.zeros(SHAPE_B, np.uint8)
    validation[:1024, :1024] = 1
    write_masks_b(validation, np.zeros(SHAPE_B, np.uint8))
    with pytest.raises(ValueError, match=r"mask holds \d+ tiles with label_share > 0.1 and 0 at or below; 30 of each are needed"):
        run_h2h(monkeypatch, "--contest", "b", "tiles")
    assert not Path("data/h2h_b/tiles.json").exists()


def test_contest_b_scores_its_own_arms_against_union(contest_b, monkeypatch, capsys):
    labels, union = contest_b
    run_h2h(monkeypatch, "--contest", "b", "tiles")
    h2h.write_stage(Path("data/h2h/stray"), np.zeros((40, 256, 256)), RUN)
    rng = np.random.default_rng(1)
    probs = {arm: rng.random((60, 64, 64)).astype(np.float16) for arm in ("claude-opus-5-5", "tiny")}
    for arm, p in probs.items():
        h2h.write_stage(Path("data/h2h_b", arm), p, RUN)
    run_h2h(monkeypatch, "--contest", "b", "score")
    lines = json.loads(Path("results/h2h_b.json").read_text())
    assert [line["arm"] for line in lines] == list(probs)
    assert not Path("results/h2h.json").exists()
    tiles = read_tiles("data/h2h_b")
    truth = np.hstack(windows(labels, tiles)), np.hstack(windows(union, tiles))
    for line in lines:
        pred = np.hstack(list(np.rint(probs[line["arm"]].astype(np.float32) * 255).astype(np.uint8)))
        expected = score.score(pred, *truth)
        assert {k: line[k] for k in expected} == expected
    run_h2h(monkeypatch, "--contest", "b", "score", "--table")
    assert capsys.readouterr().out == h2h.table(lines) + "\n"


def test_contest_b_crop_refused(contest_b, monkeypatch):
    run_h2h(monkeypatch, "--contest", "b", "tiles")
    with pytest.raises(SystemExit) as refused:
        run_h2h(monkeypatch, "--contest", "b", "crop")
    assert refused.value.code != 0
    assert [p.name for p in Path("data/h2h_b").iterdir()] == ["tiles.json"]


def test_contest_b_crop_of_trained_checkpoint_parses_as_stage_contract(contest_b, monkeypatch):
    run_h2h(monkeypatch, "--contest", "b", "tiles")
    name = "pherc0814-46527_no0814_step5000"
    Path("data/runs", name).mkdir(parents=True)
    pred = np.random.default_rng(1).integers(0, 256, SHAPE_B, np.uint8)
    tifffile.imwrite(Path("data/runs", name, f"{name}.tif"), pred)
    sha = ["a" * 64]
    records.write_run(Path("data/runs", name, "run.json"), RECORD | {"options": {"card": "Tesla T4", "checkpoint_sha256": sha}})
    Path("data/villa_no0814").mkdir()
    Path("data/villa_no0814/train.json").write_text(json.dumps({"segments": ["pherc0139-a"], "seconds": 7200.0, "cost": 1.2}))
    run_h2h(monkeypatch, "--contest", "b", "crop", "--runs", "no0814@5000")
    probs, record = h2h.read_stage(Path("data/h2h_b/villa_no0814_step5000"), 60, 64)
    assert np.array_equal(np.rint(probs.astype(np.float32) * 255), np.stack(windows(pred, read_tiles("data/h2h_b"))))
    assert record["checkpoint"] == ["/vol/villa_no0814/full/ckpt_005000.pth"]
    assert record["options"] == {"run": "no0814@5000", "segments": ["pherc0139-a"], "gpu_hours": 2.0, "train_cost": 1.2, "checkpoint_sha256": sha}
    assert (record["seconds"], record["cost"]) == (10.0, 0.5)


def test_checkpoint_scores_only_held_segments_on_supervision_masks(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    srcs = json.loads((Path(__file__).parents[1] / "data/bank/sources.json").read_text())
    Path("sources.json").write_text(json.dumps(srcs))
    fetched, scored = [], []
    monkeypatch.setattr(h2h, "fetch", lambda segment, path: fetched.append((segment, path)))
    monkeypatch.setattr(
        board, "infer_and_score", lambda segment, entry, source: scored.append((segment, entry, source)) or {"auc": 1 - int(entry.split("@")[1]) / 10**5}
    )
    run_h2h(monkeypatch, "checkpoint", "--steps", "5000,10000", "--bank-sources", "sources.json")
    held = train_villa.split(train_villa.segments(srcs), 0)
    paths = {s: [holdbacks.LABELS / f"{s}_{n}.zarr" for n in ("inklabels", "supervision_mask")] for s in held}
    assert fetched == [(s, p) for s in held for p in paths[s]]
    assert scored == [(s, f"no0814@{k}", {"src": srcs[s]["src"], "labels": paths[s][0], "mask": paths[s][1]}) for k in (5000, 10000) for s in held]
    assert json.loads(capsys.readouterr().out) == {"step": 5000, "held": held, "auc": {"5000": 0.95, "10000": 0.9}}
    assert not Path("data").exists()


def test_no_tile_size_left_outside_contests():
    head, _, rest = Path(h2h.__file__).read_text().partition("CONTESTS = {")
    assert not re.search(r"\b(128|256)\b", head + rest.partition("\n}\n")[2])
