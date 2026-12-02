"""Build core_sh17_hard: core_sh17 plus our corrected hard video frames (train split only).

    python -m scripts.extend_with_hard --hard data/train_hard --repeat 8

Writes datasets/processed/core_sh17_hard and datasets/versions/<version>.json (commit the small manifest only).
"""
import argparse
import json
from pathlib import Path

from datasets.hard_frames import extend_with_hard_frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hard", type=Path, required=True, help="folder with images/, labels/, classes.txt")
    ap.add_argument("--base", type=Path, default=Path("datasets/processed/core_sh17"))
    ap.add_argument("--out", type=Path, default=Path("datasets/processed/core_sh17_hard"))
    ap.add_argument("--versions", type=Path, default=Path("datasets/versions"))
    ap.add_argument("--repeat", type=int, default=8)
    args = ap.parse_args()
    try:
        result = extend_with_hard_frames(args.base, args.hard, args.out, repeat=args.repeat)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"failed: {exc}") from exc
    m = result.manifest
    args.versions.mkdir(parents=True, exist_ok=True)
    (args.versions / f"{m['dataset_version']}.json").write_text(json.dumps(m, indent=2))
    print(f"frames added: {len(result.added)} x {args.repeat}; dropped as near-duplicates of val/test: {len(result.dropped)}")
    print(f"train images now: {m['counts']['train']['images']}")
    print(f"built core_sh17_hard version {m['dataset_version']} at {args.out}")


if __name__ == "__main__":
    main()
