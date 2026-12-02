"""Add corrected "hard" video frames to a prepared dataset's TRAIN split.

The frames come from our own failure analysis (``scripts/export_hard_frames`` + corrected labels). Rules that
keep the evaluation honest:

* frames go to train only, never to val or test;
* a frame that looks like any val/test image (perceptual hash) is dropped;
* every added file is listed by name and SHA-256 in the manifest, so a run can be traced to exact frames;
* each frame is repeated ``repeat`` times (the trainer augments every copy differently), because a few dozen
  frames would otherwise vanish among thousands of photos. The manifest records the factor.

Licence: the source clips are third-party stock footage; never commit the frames or the built dataset.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from datasets.hashing import dhash, hamming
from datasets.materialize import _data_yaml
from datasets.validate import IMAGE_EXTENSIONS

PROFILE = "core_sh17_hard"


@dataclass
class HardResult:
    manifest: dict
    added: list[str]
    dropped: list[str]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_labels(text: str, class_count: int, where: str) -> None:
    for number, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{where} line {number}: expected 5 numbers, got {len(parts)}")
        if not 0 <= int(parts[0]) < class_count:
            raise ValueError(f"{where} line {number}: class {parts[0]} is outside 0-{class_count - 1}")
        if not all(0.0 <= float(v) <= 1.0 for v in parts[1:]):
            raise ValueError(f"{where} line {number}: coordinates must be between 0 and 1")


def extend_with_hard_frames(
    base_dir: Path, hard_dir: Path, out_dir: Path, *, repeat: int = 8, hash_threshold: int = 4
) -> HardResult:
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty; choose a new output folder")
    base = json.loads((base_dir / "manifest.json").read_text())
    names: list[str] = base["class_names"]
    declared = (hard_dir / "classes.txt").read_text().split()
    if declared != names:
        raise ValueError(f"class order differs: dataset {names}, hard frames {declared}")

    images = sorted(p for p in (hard_dir / "images").iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise ValueError(f"no images in {hard_dir / 'images'}")
    guarded = [dhash(p) for split in ("val", "test") for p in sorted((base_dir / "images" / split).iterdir())]

    shutil.copytree(base_dir / "images", out_dir / "images")
    shutil.copytree(base_dir / "labels", out_dir / "labels")
    added, dropped, files = [], [], []
    instances = dict.fromkeys(names, 0)
    for image in images:
        label = hard_dir / "labels" / f"{image.stem}.txt"
        if not label.exists():
            raise FileNotFoundError(f"no label file for {image.name}")
        text = label.read_text()
        check_labels(text, len(names), label.name)
        value = dhash(image)
        if any(hamming(value, other) <= hash_threshold for other in guarded):
            dropped.append(image.name)
            continue
        for k in range(repeat):
            stem = f"hard_{image.stem}_r{k}"
            shutil.copy2(image, out_dir / "images" / "train" / f"{stem}{image.suffix.lower()}")
            (out_dir / "labels" / "train" / f"{stem}.txt").write_text(text)
        for line in text.splitlines():
            instances[names[int(line.split()[0])]] += repeat
        added.append(image.name)
        files.append({"name": image.name, "sha256": _sha256(image)})

    counts = json.loads(json.dumps(base["counts"]))
    counts["train"]["images"] += len(added) * repeat
    for name, number in instances.items():
        counts["train"]["instances"][name] += number
    manifest = {
        "dataset": base["dataset"] + " + hard frames",
        "profile": PROFILE,
        "class_names": names,
        "base_dataset_version": base["dataset_version"],
        "base_profile": base["profile"],
        "hard_frames": {"repeat": repeat, "hash_threshold": hash_threshold, "distinct_frames": len(added),
                        "dropped_near_duplicates": dropped, "added_instances_with_repeats": instances,
                        "files": files},
        "counts": counts,
    }
    manifest["dataset_version"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:12]
    (out_dir / "data.yaml").write_text(_data_yaml(out_dir, names))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return HardResult(manifest, added, dropped)
