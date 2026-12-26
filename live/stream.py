"""WebSocket streaming for live camera detection.

Streams JSON detection/incident events over WebSocket, reusing
VideoPipeline.process_frame() for frame processing.
"""
from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING

from incidents.memory import PPEMemory
from incidents.temporal import IncidentTracker
from pipeline.detector import FrameDetector
from pipeline.factory import PipelineOptions, build_pipeline
from pipeline.video_pipeline import FrameResult
from safety.engine import SafetyEngine
from safety.zones import Zone
from trackers import PersonTracker

if TYPE_CHECKING:
    from starlette.websockets import WebSocket

logger = logging.getLogger(__name__)


class LiveStream:
    """Manages a live camera stream and sends events over WebSocket."""

    def __init__(
        self,
        websocket: WebSocket,
        source_id: str,
        detector: FrameDetector,
        safety_config: dict | None,
        zones: tuple[Zone, ...],
        work_area: Zone | None,
        max_seconds: float = 60,
        max_sessions: int = 1,
    ):
        self.websocket = websocket
        self.source_id = source_id
        self.detector = detector
        self.safety_config = safety_config
        self.zones = zones
        self.work_area = work_area
        self.max_seconds = max_seconds
        self.max_sessions = max_sessions
        self._active_sessions = 0

    def can_start(self) -> bool:
        return self._active_sessions < self.max_sessions

    async def send_event(self, event: dict) -> None:
        """Send a JSON event over WebSocket."""
        await self.websocket.send_text(json.dumps(event))

    async def process_stream(self, frame_source) -> None:
        """Process frames from source and stream events."""
        # Handle raw source (int or str) by wrapping in OpenCVFrameSource
        if isinstance(frame_source, (int, str)):
            from live.source import OpenCVFrameSource
            frame_source = OpenCVFrameSource(frame_source)

        self._active_sessions += 1
        start_time = time.time()

        try:
            # Build the pipeline once
            frame_count = 0
            timestamp = 0.0
            incidents = IncidentTracker()
            tracker = PersonTracker()
            memory = PPEMemory()
            engine = SafetyEngine.from_config(self.safety_config) if self.safety_config else SafetyEngine()

            pipeline_options = PipelineOptions(
                camera_id=self.source_id,
                stride=1,
                open_after_seconds=0,
                close_after_seconds=0,
                memory_seconds=5,
                safety_config=self.safety_config,
                zones=self.zones,
                work_area=self.work_area,
                min_confidence=0.35,
            )
            pipeline = build_pipeline(
                self.detector,
                fps=30.0,  # nominal fps for timestamp calculation
                options=pipeline_options,
            )

            while time.time() - start_time < self.max_seconds:
                frame = frame_source.read()
                if frame is None:
                    break

                result = pipeline.process_frame(frame.frame, frame.frame_index, frame.timestamp)

                # Stream detection event
                await self._stream_result(result)

                frame_count += 1
                await self.websocket.receive_text()  # heartbeat/ping

            # Close any open incidents
            pipeline.incidents.finish(frame_count, timestamp)
            await self._send_done_event(frame_count)

        except Exception as e:
            logger.exception("Live stream error for camera %s", self.source_id)
            await self.websocket.send_text(json.dumps({"type": "error", "error": str(e)}))
        finally:
            self._active_sessions -= 1
            frame_source.close()

    async def _stream_result(self, result: FrameResult) -> None:
        """Stream frame result as JSON events."""
        # Send detection event
        detections = [
            {
                "class": d.class_name,
                "confidence": d.confidence,
                "box": [d.box.x1, d.box.y1, d.box.x2, d.box.y2],
            }
            for d in result.detections
        ]

        # Send person tracking events
        persons = [
            {
                "person_index": s.person_index,
                "track_id": result.track_ids.get(s.person_index),
                "helmet": s.helmet,
                "vest": s.vest,
                "is_operator": s.is_operator,
            }
            for s in result.statuses
        ]

        # Send violation events
        violations = [
            {
                "rule_id": e.rule_id,
                "outcome": e.outcome,
                "severity": e.severity,
                "person_index": e.person_index,
                "details": e.details,
            }
            for e in result.events
        ]

        await self.websocket.send_text(json.dumps({
            "type": "frame",
            "frame_index": result.frame_index,
            "timestamp": result.timestamp,
            "detections": detections,
            "persons": persons,
            "violations": violations,
            "timings_ms": result.timings_ms,
        }))

    async def _send_done_event(self, frames_processed: int) -> None:
        """Send stream completion event."""
        await self.websocket.send_text(json.dumps({
            "type": "done",
            "frames_processed": frames_processed,
        }))