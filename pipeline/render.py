"""Drawing on frames. Never changes the input frame; always returns a copy."""
from __future__ import annotations

import cv2
import numpy as np

from pipeline.video_pipeline import FrameResult

GREY = (150, 150, 150)
GREEN, YELLOW, RED, BLUE, MAGENTA = (0, 160, 0), (0, 200, 230), (0, 0, 220), (255, 120, 0), (200, 0, 200)


def draw_unit(frame_width: int, frame_height: int) -> float:
    """How much to enlarge lines and text. 1.0 up to a 960 px long side, then in proportion, so
    labels stay readable on a 4K frame instead of being a few pixels tall."""
    return max(1.0, max(frame_width, frame_height) / 960)


def _px(value: float, unit: float) -> int:
    return max(1, round(value * unit))


def draw_result(frame: np.ndarray, result: FrameResult, *, camera_id: str) -> np.ndarray:
    out = frame.copy()
    unit = draw_unit(out.shape[1], out.shape[0])
    for d in result.detections:
        if d.class_name in ("helmet", "vest"):
            b = d.box
            colour = BLUE if d.class_name == "helmet" else MAGENTA
            cv2.rectangle(out, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), colour, _px(1, unit))
        elif d.class_name == "forklift":
            b = d.box
            cv2.rectangle(out, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), (0, 140, 255), _px(2, unit))
    for person, track in result.outside_persons:
        b = person.box
        cv2.rectangle(out, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), GREY, _px(1, unit))
        cv2.putText(out, f"#{track if track is not None else '?'} outside area", (int(b.x1), max(_px(14, unit), int(b.y1) - _px(4, unit))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4 * unit, GREY, _px(1, unit))
    open_tracks = {track for (cam, _rule, track) in result.open_incidents if cam == camera_id}
    for s in result.statuses:
        b = s.person.box
        track = result.track_ids.get(s.person_index)
        if track is not None and track in open_tracks:
            colour, thickness = RED, _px(4, unit)  # an incident is open for this person
        elif "no" in (s.helmet, s.vest):
            colour, thickness = RED, _px(2, unit)  # violating this frame, no incident yet
        elif "unknown" in (s.helmet, s.vest):
            colour, thickness = YELLOW, _px(2, unit)
        else:
            colour, thickness = GREEN, _px(2, unit)
        cv2.rectangle(out, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), colour, thickness)
        label = f"#{track if track is not None else '?'} H:{s.helmet} V:{s.vest}" + (" op" if s.is_operator else "")
        scale, line = 0.5 * unit, _px(2, unit)
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, line)
        left = int(b.x1)
        base = max(text_h + _px(6, unit), int(b.y1) - _px(4, unit))
        cv2.rectangle(out, (left, base - text_h - _px(4, unit)), (left + text_w + _px(4, unit), base + _px(4, unit)),
                      (0, 0, 0), -1)  # dark backing so the label reads on any scene
        cv2.putText(out, label, (left + _px(2, unit), base), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, line)
    banner = f"t={result.timestamp:6.2f}s  frame {result.frame_index}  open incidents: {len(open_tracks)}"
    cv2.rectangle(out, (0, 0), (out.shape[1], _px(20, unit)), (0, 0, 0), -1)
    cv2.putText(out, banner, (_px(4, unit), _px(15, unit)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * unit, (255, 255, 255),
                _px(1, unit))
    return out
