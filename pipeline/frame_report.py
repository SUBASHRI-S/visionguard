"""Look at what the detector really outputs for chosen moments of a video.

A pipeline result such as "no violation, 42 people" says nothing about WHY. The usual answer is
in the raw detections: a person box that is missing, weak, the wrong shape, or a helmet that is
never seen. This module turns one frame's raw detections into a readable table and a verdict per
class, so a failure can be traced to the model, the tracker or the rules instead of guessed at.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from safety.contracts import Detection

JUDGE_CONF = 0.35  # the confidence the rules need (see pipeline.VideoPipeline.min_confidence)


@dataclass(frozen=True)
class ClassSummary:
    name: str
    strong: int  # at or above the judging confidence
    weak: int  # between the detector floor and the judging confidence
    best: float | None  # highest confidence seen, None when there is none


def summarise(detections: Sequence[Detection], names: Sequence[str] = ("person", "helmet", "vest", "forklift"),
              judge_conf: float = JUDGE_CONF) -> list[ClassSummary]:
    out = []
    for name in names:
        confs = [d.confidence for d in detections if d.class_name == name]
        out.append(ClassSummary(
            name, sum(c >= judge_conf for c in confs), sum(c < judge_conf for c in confs),
            max(confs) if confs else None))
    return out


def box_shape(d: Detection, frame_w: int, frame_h: int) -> str:
    """Box size as a share of the frame, e.g. '22% wide x 45% tall'. A person box 5x taller than
    the visible person is easy to spot in this form."""
    b = d.box
    return f"{(b.x2 - b.x1) / frame_w:.0%} wide x {(b.y2 - b.y1) / frame_h:.0%} tall"


def describe_frame(label: str, detections: Sequence[Detection], frame_w: int, frame_h: int,
                   judge_conf: float = JUDGE_CONF) -> str:
    lines = [f"== {label} =="]
    for s in summarise(detections, judge_conf=judge_conf):
        best = f"best {s.best:.2f}" if s.best is not None else "none"
        lines.append(f"  {s.name:8s} strong {s.strong}  weak {s.weak}  {best}")
    for d in sorted(detections, key=lambda d: (d.class_name, -d.confidence)):
        mark = " " if d.confidence >= judge_conf else "~"  # ~ = too weak to be judged
        b = d.box
        lines.append(f"  {mark}{d.class_name:8s} {d.confidence:.2f}  ({b.x1:.0f},{b.y1:.0f})-({b.x2:.0f},{b.y2:.0f})  "
                     f"{box_shape(d, frame_w, frame_h)}")
    persons = [d for d in detections if d.class_name == "person"]
    vests = [d for d in detections if d.class_name == "vest"]
    if vests and not any(p.confidence >= judge_conf for p in persons):
        lines.append("  NOTE: a vest is detected but no person is confident enough: the worker is invisible to the rules")
    return "\n".join(lines)
