"""Export frames where the model went wrong, with its own boxes as a starting point for correction.

    python -m scripts.export_hard_frames --video clip.mp4 --weights runs/n_core_imgsz960/weights/best.pt \
        --times 0.5 2 4 6 8 --out data/hard

Writes ``<out>/images/<clip>_t<time>.jpg`` and ``<out>/labels/<clip>_t<time>.txt`` in YOLO format
(``class x_centre y_centre width height``, all 0-1), plus ``<out>/classes.txt``. The boxes are the model's
guesses at confidence >= --conf: open the pair in any YOLO-format labelling tool (CVAT, Label Studio,
labelImg), fix wrong or missing boxes, and keep the file. These corrected frames are the training data for
the next model; a new model is accepted only if its replay score is not worse (docs/REPLAY_EVALUATION.md).
"""
import argparse
from pathlib import Path

import cv2

from pipeline.detector import YoloDetector


def class_names(weights: Path) -> list[str]:
    from ultralytics import YOLO

    names = YOLO(str(weights)).names
    return [names[i] for i in sorted(names)]


def yolo_line(class_id: int, box, width: int, height: int) -> str:
    x1, y1, x2, y2 = (max(0.0, box.x1), max(0.0, box.y1), min(float(width), box.x2), min(float(height), box.y2))
    return (f"{class_id} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--times", type=float, nargs="+", required=True)
    ap.add_argument("--conf", type=float, default=0.25, help="lowest confidence written as a starting box")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("data/hard"))
    args = ap.parse_args()

    names = class_names(args.weights)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    detector = YoloDetector(args.weights, imgsz=args.imgsz, conf=args.conf, device=args.device)
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "labels").mkdir(parents=True, exist_ok=True)
    (args.out / "classes.txt").write_text("\n".join(names) + "\n")
    for t in args.times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            print(f"t={t}s: no frame there, skipped")
            continue
        h, w = frame.shape[:2]
        stem = f"{args.video.stem}_t{t:06.2f}"
        cv2.imwrite(str(args.out / "images" / f"{stem}.jpg"), frame)
        lines = [yolo_line(names.index(d.class_name), d.box, w, h) for d in detector.detect(frame) if d.class_name in names]
        (args.out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        print(f"{stem}: {len(lines)} starting boxes")
    print(f"written to {args.out} (classes: {', '.join(names)})")


if __name__ == "__main__":
    main()
