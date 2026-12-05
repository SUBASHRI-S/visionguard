"""Builds a ``VideoPipeline`` from plain options.

Both the command line (``scripts/run_video.py``) and the API's analysis worker call this, so a
video is judged the same way wherever it is started. It does no I/O of its own: the detector is
passed in (loaded once, or a scripted fake in tests) and the video's frame rate is a parameter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from incidents.memory import MemoryConfig, PPEMemory
from incidents.temporal import IncidentTracker, TemporalConfig
from pipeline.detector import FrameDetector
from pipeline.video_pipeline import VideoPipeline
from safety.engine import SafetyEngine
from safety.zones import Zone
from trackers import PersonTracker, TrackerConfig


@dataclass(frozen=True)
class PipelineOptions:
    camera_id: str
    stride: int = 1                       # process every Nth frame
    open_after_seconds: float = 3.0       # a violation must last this long before an incident opens
    close_after_seconds: float = 2.0      # this long without it closes the incident
    warn_after_seconds: float | None = None  # optional lower-severity "brief exposure" tier; None disables it
    memory_seconds: float = 5.0           # 0 turns the equipment memory off
    safety_config: dict[str, Any] | None = None
    tracker_config: dict[str, Any] | None = None
    zones: Sequence[Zone] = field(default_factory=tuple)
    work_area: Zone | None = None
    min_confidence: float | None = None  # judge only detections at or above this; the tracker sees weaker ones too

    def __post_init__(self) -> None:
        if not self.camera_id:
            raise ValueError("camera_id must not be empty")
        if self.stride < 1:
            raise ValueError("stride must be at least 1")
        if self.memory_seconds < 0:
            raise ValueError("memory_seconds must not be negative")
        if self.warn_after_seconds is not None and self.warn_after_seconds >= self.open_after_seconds:
            raise ValueError("warn_after_seconds must be less than open_after_seconds")


def build_pipeline(
    detector: FrameDetector,
    *,
    options: PipelineOptions,
    fps: float | None = None,
    temporal: TemporalConfig | None = None,
) -> VideoPipeline:
    """``temporal`` (timing in frames) replaces the seconds in ``options`` when given; otherwise the
    video's ``fps`` is needed to turn seconds into frames."""
    if temporal is None:
        if fps is None:
            raise ValueError("fps is required when no temporal config is given")
        temporal = TemporalConfig.from_seconds(
            fps=fps, frame_stride=options.stride,
            open_after_seconds=options.open_after_seconds, close_after_seconds=options.close_after_seconds,
            warn_after_seconds=options.warn_after_seconds)
    memory = PPEMemory(MemoryConfig(options.memory_seconds)) if options.memory_seconds > 0 else None
    return VideoPipeline(
        detector,
        SafetyEngine.from_config(options.safety_config),
        PersonTracker(
            TrackerConfig.from_dict(options.tracker_config),
            fps=(fps / options.stride) if fps else None,
        ),
        IncidentTracker(temporal),
        camera_id=options.camera_id,
        zones=tuple(options.zones),
        work_area=options.work_area,
        memory=memory,
        min_confidence=options.min_confidence,
    )


def detector_floor(conf: float, tracker_config: dict | None = None) -> float:
    """The confidence to run the detector with: low enough that the tracker gets the weak person
    detections it uses to bridge gaps (its ``track_low_thresh``), never above the judging ``conf``."""
    return min(conf, TrackerConfig.from_dict(tracker_config).track_low_thresh)
