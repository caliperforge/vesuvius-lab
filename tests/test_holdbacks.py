import json
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scrolllab import board, crop, holdbacks
from tests.test_score import stack, write_group

ATTRS = {"annotation_center_channel": 10}


def masks(overlap=0):
    validation, supervision = np.zeros((4, 4), np.uint8), np.zeros((4, 4), np.uint8)
    validation[:2], supervision[2:], supervision[1, :overlap] = 1, 2, 1
    return validation, supervision


@pytest.fixture
def labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    holdbacks.LABELS.mkdir(parents=True)

    def write(segment, validation, supervision):
        write_group(holdbacks.LABELS / f"{segment}_validation_mask.zarr", stack(validation), ATTRS)
        write_group(holdbacks.LABELS / f"{segment}_supervision_mask.zarr", stack(supervision), ATTRS)

    return write


@pytest.fixture
def bucket(tmp_path, monkeypatch):
    root = tmp_path / "bucket"
    downloads = []

    def list_bucket_tree(bucket_id, prefix=None, recursive=False, **_):
        assert bucket_id == crop.BUCKET
        if not (root / prefix).exists():
            return []
        return [
            SimpleNamespace(type="file" if p.is_file() else "directory", path=p.relative_to(root).as_posix())
            for p in ((root / prefix).rglob("*") if recursive else (root / prefix).iterdir())
        ]

    def download_bucket_files(bucket_id, files, **_):
        assert bucket_id == crop.BUCKET
        for entry, local in files:
            downloads.append(entry.path)
            shutil.copyfile(root / entry.path, local)

    monkeypatch.setattr(crop, "list_bucket_tree", list_bucket_tree)
    monkeypatch.setattr(crop, "download_bucket_files", download_bucket_files)
    return SimpleNamespace(root=root, downloads=downloads)


def run_check(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["holdbacks", "--check"])
    holdbacks.main()
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def disjoint_lines():
    return [{"segment": s, "validation_pixels": 8, "supervision_pixels": 8, "shared_pixels": 0} for s in board.HOLDBACKS]


def test_disjoint_masks_share_nothing(labels, monkeypatch, capsys):
    for segment in board.HOLDBACKS:
        labels(segment, *masks())
    assert run_check(monkeypatch, capsys) == disjoint_lines()


def test_one_shared_pixel_exits_1(labels, monkeypatch, capsys):
    first, second = board.HOLDBACKS
    labels(first, *masks())
    labels(second, *masks(overlap=1))
    with pytest.raises(SystemExit) as exit_info:
        run_check(monkeypatch, capsys)
    assert exit_info.value.code == 1
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [
        {"segment": first, "validation_pixels": 8, "supervision_pixels": 8, "shared_pixels": 0},
        {"segment": second, "validation_pixels": 8, "supervision_pixels": 9, "shared_pixels": 1},
    ]


def supervision_group(segment):
    name = f"{segment}_supervision_mask.zarr"
    return name, f"{holdbacks.MASKS}/{segment}/{name}"


def publish(labels, bucket):
    for segment in board.HOLDBACKS:
        labels(segment, *masks())
    name, group = supervision_group(board.HOLDBACKS[0])
    (bucket.root / group).parent.mkdir(parents=True)
    shutil.move(holdbacks.LABELS / name, bucket.root / group)
    return name, group


def group_files(group):
    return [f"{group}/.zattrs", f"{group}/.zgroup", f"{group}/0/.zarray", f"{group}/0/0.0.0"]


def test_missing_supervision_fetched_once(labels, bucket, monkeypatch, capsys):
    _, group = publish(labels, bucket)
    assert run_check(monkeypatch, capsys) == disjoint_lines()
    assert sorted(bucket.downloads) == group_files(group)
    bucket.downloads.clear()
    assert run_check(monkeypatch, capsys) == disjoint_lines()
    assert bucket.downloads == []


def test_empty_listing_exits_naming_prefix_and_leaves_no_folder(labels, bucket):
    name, group = supervision_group(board.HOLDBACKS[0])
    with pytest.raises(SystemExit) as exit_info:
        holdbacks.fetch_supervision(board.HOLDBACKS[0])
    assert exit_info.value.code == f"no supervision mask files under hf://buckets/scrollprize/datasets/{group}"
    assert not (holdbacks.LABELS / name).exists()
    assert bucket.downloads == []


def test_group_with_only_empty_0_is_fetched_again(labels, bucket, monkeypatch, capsys):
    name, group = publish(labels, bucket)
    (holdbacks.LABELS / name / "0").mkdir(parents=True)
    assert run_check(monkeypatch, capsys) == disjoint_lines()
    assert sorted(bucket.downloads) == group_files(group)


def test_shape_mismatch_refused(labels):
    validation, supervision = masks()
    labels(board.HOLDBACKS[0], validation, supervision[:, :3])
    with pytest.raises(ValueError, match=r"a \(4, 4\) != b \(4, 3\)"):
        holdbacks.check(board.HOLDBACKS[0])


def test_refuses_without_check(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["holdbacks"])
    with pytest.raises(SystemExit) as exit_info:
        holdbacks.main()
    assert exit_info.value.code == 2
