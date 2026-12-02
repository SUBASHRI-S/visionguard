"""Build core_sh17_neg: core_sh17 plus SH17 photos with visible heads and no helmet/vest (hard negatives).

    python -m scripts.extend_with_negatives --sh17 /kaggle/input/datasets/mugheesahmad/sh17-dataset-for-ppe-detection

Writes datasets/processed/core_sh17_neg and datasets/versions/<version>.json (commit the small manifest only;
SH17 images are CC BY-NC-SA 4.0 and must never be committed).
"""
import argparse
import json
from pathlib import Path

from datasets.sh17 import LICENCE_NOTE, extend_with_negatives


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sh17", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=Path("datasets/processed/core_sh17"))
    ap.add_argument("--out", type=Path, default=Path("datasets/processed/core_sh17_neg"))
    ap.add_argument("--versions", type=Path, default=Path("datasets/versions"))
    ap.add_argument("--max-images", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    try:
        result = extend_with_negatives(args.base, args.sh17, args.out, max_images=args.max_images, seed=args.seed)
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"failed: {exc}") from exc
    m = result.manifest
    args.versions.mkdir(parents=True, exist_ok=True)
    (args.versions / f"{m['dataset_version']}.json").write_text(json.dumps(m, indent=2))
    sel = m["negative_selection"]
    print(f"SH17 photos with a visible head and no helmet/vest: {result.pool_size}")
    print(f"dropped as near-duplicates of val/test: {sel['dropped_near_duplicates']}")
    print(f"added to train: {sel['added_images']}  person boxes: {sel['added_instances']['person']}")
    print(f"built core_sh17_neg version {m['dataset_version']} at {args.out}")
    print(LICENCE_NOTE)


if __name__ == "__main__":
    main()
