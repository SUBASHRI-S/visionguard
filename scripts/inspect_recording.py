"""Print what the detector saw in a recording at chosen times (no video or model needed).

    python -m scripts.inspect_recording outputs/recordings_neg/clip.jsonl.gz --times 2 4 6 --class person

For every time it prints the detections of that class in the nearest recorded frame: confidence, position and
size as a percentage of the frame. Used to measure what a false detection looks like before writing a rule for it.
"""
import argparse
from pathlib import Path

from pipeline.replay import load_recording


def describe(rec, seconds: float, class_name: str) -> list[str]:
    _, t, detections = min(rec.frames, key=lambda f: abs(f[1] - seconds))
    rows = [f"t={t:.2f}s"]
    for d in sorted((d for d in detections if d.class_name == class_name), key=lambda d: -d.confidence):
        b = d.box
        rows.append(f"  {d.class_name:8s} conf {d.confidence:.2f}  x {100 * b.x1 / rec.width:3.0f}-{100 * b.x2 / rec.width:3.0f}%"
                    f"  y {100 * b.y1 / rec.height:3.0f}-{100 * b.y2 / rec.height:3.0f}%"
                    f"  size {100 * (b.x2 - b.x1) / rec.width:.0f}% wide x {100 * (b.y2 - b.y1) / rec.height:.0f}% tall")
    if len(rows) == 1:
        rows.append(f"  no {class_name} detections")
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--times", type=float, nargs="+", required=True)
    ap.add_argument("--class", dest="class_name", default="person")
    args = ap.parse_args(argv)
    rec = load_recording(args.recording)
    print(f"{rec.video}  {rec.width}x{rec.height}  {rec.fps:g} fps  detector {rec.detector}")
    for t in args.times:
        print("\n".join(describe(rec, t, args.class_name)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
