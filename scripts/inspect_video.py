"""Show the raw detections of a video at chosen times (and save the pictures).

    python -m scripts.inspect_video --video clip.mp4 --weights runs/n_core_imgsz960/weights/best.pt --times 3.2 3.6 5.0 5.5

Runs the model at a very low confidence (default 0.05) so weak detections are visible, marks the
ones too weak to be judged with '~', and writes one picture per time into --out. Use it when a
result looks wrong: it shows whether the model, the tracker or the rules is to blame.
"""
import argparse
from pathlib import Path

import cv2

from pipeline.detector import YoloDetector
from pipeline.frame_report import JUDGE_CONF, describe_frame

COLOURS = {"person": (0, 200, 0), "helmet": (255, 160, 0), "vest": (200, 0, 200), "forklift": (0, 140, 255)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--times", type=float, nargs="+", required=True, help="seconds into the video")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--floor", type=float, default=0.05, help="lowest confidence to show")
    ap.add_argument("--judge-conf", type=float, default=JUDGE_CONF)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("outputs/inspect"))
    args = ap.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    detector = YoloDetector(args.weights, imgsz=args.imgsz, conf=args.floor, device=args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"video {args.video.name}  {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f}"
          f"  {cap.get(cv2.CAP_PROP_FPS):.1f} fps   model {args.weights.name} at {args.imgsz}  floor {args.floor}")
    print("'~' marks detections below the judging confidence "
          f"({args.judge_conf}); the rules never see them.\n")
    for t in args.times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            print(f"== t={t}s == could not read a frame there\n")
            continue
        detections = detector.detect(frame)
        h, w = frame.shape[:2]
        print(describe_frame(f"t={t}s", detections, w, h, args.judge_conf), "\n")
        unit = max(1.0, max(w, h) / 960)
        for d in detections:
            b, colour = d.box, COLOURS.get(d.class_name, (255, 255, 255))
            thick = max(1, round((2 if d.confidence >= args.judge_conf else 1) * unit))
            cv2.rectangle(frame, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), colour, thick)
            cv2.putText(frame, f"{d.class_name} {d.confidence:.2f}", (int(b.x1), max(int(14 * unit), int(b.y1) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5 * unit, colour, max(1, round(unit)))
        cv2.imwrite(str(args.out / f"{args.video.stem}_t{t:06.2f}.jpg"), frame)
    print(f"pictures saved in {args.out}")


if __name__ == "__main__":
    main()
