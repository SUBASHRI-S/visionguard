"""Experiment: does re-running the model on an enlarged crop of each person find vests the full frame misses?

    python -m scripts.crop_probe --video clip.mp4 --weights runs/n_core_imgsz960/weights/best.pt --times 0.5 4 8

For every person it prints the best vest and helmet confidence from (a) the whole frame and (b) the
person's own crop, enlarged to --crop-size pixels. Nothing in the pipeline uses this yet: it only
measures whether the idea is worth building.
"""
import argparse
from pathlib import Path

import cv2

from pipeline.detector import YoloDetector


def best(detections, name, inside=None):
    scores = []
    for d in detections:
        if d.class_name != name:
            continue
        cx, cy = (d.box.x1 + d.box.x2) / 2, (d.box.y1 + d.box.y2) / 2
        if inside is None or (inside[0] <= cx <= inside[2] and inside[1] <= cy <= inside[3]):
            scores.append(d.confidence)
    return max(scores, default=0.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--times", type=float, nargs="+", required=True)
    ap.add_argument("--crop-size", type=int, default=640, help="long side of the enlarged crop")
    ap.add_argument("--pad", type=float, default=0.15, help="extra margin around the person, as a fraction")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    full = YoloDetector(args.weights, imgsz=960, conf=0.05, device=args.device)
    crop = YoloDetector(args.weights, imgsz=args.crop_size, conf=0.05, device=args.device)
    for t in args.times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        dets = full.detect(frame)
        print(f"== t={t}s ==   (whole frame | enlarged crop)")
        for p in [d for d in dets if d.class_name == "person" and d.confidence >= 0.35]:
            b = p.box
            pw, ph = b.x2 - b.x1, b.y2 - b.y1
            x1, y1 = max(0, int(b.x1 - args.pad * pw)), max(0, int(b.y1 - args.pad * ph))
            x2, y2 = min(w, int(b.x2 + args.pad * pw)), min(h, int(b.y2 + args.pad * ph))
            patch = frame[y1:y2, x1:x2]
            scale = args.crop_size / max(patch.shape[:2])
            patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            inner = crop.detect(patch)
            box = (b.x1, b.y1, b.x2, b.y2)
            print(f"  person at ({int(b.x1)},{int(b.y1)}) {int(pw)}x{int(ph)} px   "
                  f"vest {best(dets, 'vest', box):.2f} | {best(inner, 'vest'):.2f}   "
                  f"helmet {best(dets, 'helmet', box):.2f} | {best(inner, 'helmet'):.2f}")
        print()


if __name__ == "__main__":
    main()
