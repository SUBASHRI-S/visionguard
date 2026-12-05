"""Record the detector's output once, then replay it through the rest of the pipeline.

Running the neural networks is the slow part (minutes per clip on a CPU). Everything after
detection (tracking, safety rules, memory, incident timing) takes a fraction of a second. So the
detections of a clip are recorded once, and every later experiment (a different opening time, a
different confidence, a new rule) replays the recording and gives the answer immediately. The
replay goes through exactly the same ``VideoPipeline`` as a live run, so what it reports is what
a real run with the same settings would report.

File format (gzip, one JSON object per line):
  line 1:  {"format": 1, "video", "width", "height", "fps", "stride", "frames", "detector": {...}}
  then:    {"i": frame_index, "t": seconds, "d": [[class, confidence, x1, y1, x2, y2], ...]}
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from incidents.temporal import TemporalConfig, Transition
from pipeline.detector import FrameDetector
from pipeline.factory import PipelineOptions, build_pipeline
from pipeline.video_pipeline import FrameResult
from safety.contracts import Box, Detection

FORMAT = 1


class RecordingError(ValueError):
    """The recording file is missing, damaged or from a different format version."""


@dataclass(frozen=True)
class Recording:
    video: str
    width: int
    height: int
    fps: float
    stride: int
    detector: dict[str, Any]
    frames: tuple[tuple[int, float, tuple[Detection, ...]], ...]  # (frame_index, seconds, detections)

    @property
    def duration(self) -> float:
        return self.frames[-1][1] if self.frames else 0.0


def _row(d: Detection) -> list:
    b = d.box
    return [d.class_name, round(d.confidence, 4), round(b.x1, 1), round(b.y1, 1), round(b.x2, 1), round(b.y2, 1)]


def save_recording(rec: Recording, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {"format": FORMAT, "video": rec.video, "width": rec.width, "height": rec.height, "fps": rec.fps,
              "stride": rec.stride, "frames": len(rec.frames), "detector": rec.detector}
    with gzip.open(path, "wt", encoding="utf-8") as out:
        out.write(json.dumps(header) + "\n")
        for index, seconds, detections in rec.frames:
            out.write(json.dumps({"i": index, "t": round(seconds, 4), "d": [_row(d) for d in detections]}) + "\n")


def load_recording(path: Path) -> Recording:
    path = Path(path)
    if not path.is_file():
        raise RecordingError(f"recording not found: {path}")
    try:
        with gzip.open(path, "rt", encoding="utf-8") as src:
            lines = src.read().splitlines()
        header = json.loads(lines[0])
        if header.get("format") != FORMAT:
            raise RecordingError(f"{path.name}: unsupported recording format {header.get('format')!r}")
        frames = []
        for line in lines[1:]:
            item = json.loads(line)
            detections = tuple(Detection(c, float(s), Box(float(a), float(b), float(x), float(y)))
                               for c, s, a, b, x, y in item["d"])
            frames.append((int(item["i"]), float(item["t"]), detections))
    except RecordingError:
        raise
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise RecordingError(f"{path.name}: damaged recording ({exc})") from exc
    if len(frames) != header["frames"]:
        raise RecordingError(f"{path.name}: header says {header['frames']} frames, file has {len(frames)}")
    return Recording(header["video"], int(header["width"]), int(header["height"]), float(header["fps"]),
                     int(header["stride"]), header.get("detector", {}), tuple(frames))


def record_video(video: Path, detector: FrameDetector, *, stride: int = 1, detector_info: dict | None = None,
                 progress: Callable[[int], None] | None = None) -> Recording:
    """Run ``detector`` over every ``stride``-th frame of ``video`` and keep what it finds."""
    import cv2

    if stride < 1:
        raise ValueError("stride must be at least 1")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RecordingError(f"cannot open video: {video}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not 0 < fps <= 240:
            raise RecordingError(f"unusable frame rate ({fps}) in {video}")
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames, index = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if index % stride == 0:
                frames.append((index, index / fps, tuple(detector.detect(frame))))
                if progress and len(frames) % 25 == 0:
                    progress(len(frames))
            index += 1
    finally:
        cap.release()
    return Recording(Path(video).name, width, height, fps, stride, detector_info or {}, tuple(frames))


class ReplayDetector:
    """A ``FrameDetector`` that returns the next recorded frame's detections, ignoring the image."""

    def __init__(self, rec: Recording, min_confidence: float | None = None) -> None:
        self._frames = rec.frames
        self._floor = min_confidence
        self._next = 0

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        _, _, detections = self._frames[self._next]
        self._next += 1
        if self._floor is None:
            return list(detections)
        return [d for d in detections if d.confidence >= self._floor]


@dataclass
class ReplayResult:
    frames: list[FrameResult] = field(default_factory=list)
    transitions: list[Transition] = field(default_factory=list)
    temporal: TemporalConfig | None = None

    def incidents(self) -> list[dict]:
        """One row per incident: opened and closed paired up, in the order they opened."""
        opened: dict[tuple, Transition] = {}
        rows: list[dict] = []
        for t in self.transitions:
            key = (t.camera_id, t.rule_id, t.track_id, t.episode)
            if t.kind == "opened":
                opened[key] = t
            else:
                first = opened.pop(key, None)
                if first is not None:
                    rows.append(_incident_row(first, t))
        for first in opened.values():  # never closed (should not happen after finish())
            rows.append(_incident_row(first, None))
        rows.sort(key=lambda r: (r["started"], r["rule"]))
        return rows

    def warnings(self) -> list[dict]:
        """One row per brief-exposure warning (tier "warning"): a violation that reached
        ``warn_after_frames`` but cleared, lost its track, or the stream ended before reaching
        ``open_after_frames``. Empty whenever ``warn_after_frames`` was not set. These are
        diagnostic only: they are not incidents.() and are not written to the incident store."""
        warned: dict[tuple, Transition] = {}
        rows: list[dict] = []
        for t in self.transitions:
            key = (t.camera_id, t.rule_id, t.track_id, t.episode)
            if t.kind == "warned":
                warned[key] = t
            elif t.kind == "closed" and t.tier == "warning":
                first = warned.pop(key, None)
                if first is not None:
                    rows.append(_incident_row(first, t))
        rows.sort(key=lambda r: (r["started"], r["rule"]))
        return rows


def _incident_row(first: Transition, last: Transition | None) -> dict:
    boxes = [t.event.details.get("box") for t in (first, last) if t is not None and t.event.details.get("box")]
    return {"rule": first.rule_id, "track": first.track_id, "started": first.started_timestamp,
            "opened_at": first.timestamp, "ended": last.timestamp if last else None, "boxes": boxes}


def replay(rec: Recording, options: PipelineOptions, *, temporal: TemporalConfig | None = None) -> ReplayResult:
    """Run the recorded detections through the full pipeline with ``options``."""
    pipeline = build_pipeline(ReplayDetector(rec), options=options, fps=rec.fps, temporal=temporal)
    blank = np.zeros((rec.height, rec.width, 3), dtype=np.uint8)  # the replay never looks at pixels
    result = ReplayResult(temporal=pipeline.incidents.config)
    last_index, last_ts = 0, 0.0
    for index, seconds, _ in rec.frames:
        frame_result = pipeline.process_frame(blank, index, seconds)
        result.frames.append(frame_result)
        result.transitions.extend(frame_result.transitions)
        last_index, last_ts = index, seconds
    result.transitions.extend(pipeline.finish(last_index, last_ts))
    return result
