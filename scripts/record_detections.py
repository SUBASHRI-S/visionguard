"""Record what the detector finds in a video, so experiments can be replayed in seconds.

    python -m scripts.record_detections data/clips/heldout_v2/*.mp4 clip_original_small.mp4

Writes outputs/recordings/<video name>.jsonl.gz. Uses the same detector setup as the API and
`scripts.run_video` (trained model for helmets and vests, a general model for people by default).
Slow once per clip; after that `scripts.replay_eval` answers questions about timing, thresholds and
rules without running a network again. Re-record when the MODEL changes, not when a setting does.
"""
import argparse
from pathlib import Path

from pipeline.detector import CombinedDetector, DetectorError, YoloDetector, YoloPersonDetector
from pipeline.factory import detector_floor
from pipeline.replay import RecordingError, record_video, save_recording


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("videos", type=Path, nargs="+")
    ap.add_argument("--weights", type=Path, default=Path("runs/n_core_imgsz960/weights/best.pt"))
    ap.add_argument("--person-weights", default="yolo11s.pt", help="'none' = trained model for people too")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--conf", type=float, default=0.35, help="the judging confidence; the recording keeps weaker ones too")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("outputs/recordings"))
    args = ap.parse_args(argv)

    floor = detector_floor(args.conf)
    try:
        detector = YoloDetector(args.weights, imgsz=args.imgsz, conf=floor, device=args.device)
        person = None if args.person_weights.lower() in {"none", "off", "same"} else args.person_weights
        if person:
            detector = CombinedDetector(detector, YoloPersonDetector(person, imgsz=args.imgsz, conf=floor, device=args.device))
    except (DetectorError, ValueError, OSError) as exc:
        print(f"failed: {exc}")
        return 1
    info = {"weights": args.weights.name, "person_weights": person or "same model", "imgsz": args.imgsz, "floor": floor}
    for video in args.videos:
        try:
            print(f"recording {video.name} ...")
            rec = record_video(video, detector, stride=args.stride, detector_info=info,
                               progress=lambda n: print(f"  {n} frames"))
        except RecordingError as exc:
            print(f"  skipped: {exc}")
            continue
        path = args.out / f"{video.stem}.jsonl.gz"
        save_recording(rec, path)
        print(f"  saved {path}  ({len(rec.frames)} frames, {rec.fps:.1f} fps, {rec.width}x{rec.height})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
