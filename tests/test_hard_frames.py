import json

import numpy as np
import pytest
from PIL import Image

from datasets.hard_frames import check_labels, extend_with_hard_frames

NAMES = ["person", "helmet", "vest", "forklift"]


def _img(path, seed):
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).save(path)


def _base(root):
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        _img(root / "images" / split / f"{split}1.jpg", {"train": 1, "val": 2, "test": 3}[split])
        (root / "labels" / split / f"{split}1.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    counts = {s: {"images": 1, "instances": dict.fromkeys(NAMES, 0)} for s in ("train", "val", "test")}
    (root / "manifest.json").write_text(json.dumps({
        "dataset": "x", "profile": "core_sh17", "class_names": NAMES, "dataset_version": "abc", "counts": counts}))


def _hard(root, frames):
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    (root / "classes.txt").write_text("\n".join(NAMES) + "\n")
    for stem, seed, label in frames:
        _img(root / "images" / f"{stem}.jpg", seed)
        (root / "labels" / f"{stem}.txt").write_text(label)


def test_frames_go_to_train_only_with_repeats_and_manifest(tmp_path):
    _base(tmp_path / "base")
    _hard(tmp_path / "hard", [("a", 10, "0 0.5 0.5 0.2 0.4\n2 0.5 0.5 0.1 0.1\n")])
    result = extend_with_hard_frames(tmp_path / "base", tmp_path / "hard", tmp_path / "out", repeat=3)
    out = tmp_path / "out"
    assert len(list((out / "images" / "train").glob("hard_a_r*.jpg"))) == 3
    assert not list((out / "images" / "val").glob("hard_*")) and not list((out / "images" / "test").glob("hard_*"))
    m = result.manifest
    assert m["profile"] == "core_sh17_hard" and m["counts"]["train"]["images"] == 1 + 3
    assert m["counts"]["train"]["instances"]["vest"] == 3 and len(m["hard_frames"]["files"][0]["sha256"]) == 64
    assert json.loads((out / "manifest.json").read_text())["dataset_version"] == m["dataset_version"]


def test_a_frame_that_looks_like_a_test_image_is_dropped(tmp_path):
    _base(tmp_path / "base")
    _hard(tmp_path / "hard", [("same", 3, "0 0.5 0.5 0.2 0.2\n"), ("new", 10, "0 0.5 0.5 0.2 0.2\n")])
    result = extend_with_hard_frames(tmp_path / "base", tmp_path / "hard", tmp_path / "out", repeat=1)
    assert result.dropped == ["same.jpg"] and result.added == ["new.jpg"]


def test_bad_labels_and_class_order_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        check_labels("9 0.5 0.5 0.2 0.2\n", 4, "f.txt")
    with pytest.raises(ValueError):
        check_labels("0 0.5 1.5 0.2 0.2\n", 4, "f.txt")
    _base(tmp_path / "base")
    _hard(tmp_path / "hard", [("a", 10, "0 0.5 0.5 0.2 0.2\n")])
    (tmp_path / "hard" / "classes.txt").write_text("helmet\nperson\nvest\nforklift\n")
    with pytest.raises(ValueError, match="class order"):
        extend_with_hard_frames(tmp_path / "base", tmp_path / "hard", tmp_path / "out")
