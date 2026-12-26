"""Live camera detection: webcam/RTSP sources with WebSocket streaming.

This module provides the live camera detection path, separate from uploaded video.
It streams JSON detection/incident events over WebSocket, not annotated video.

NOTE: Tests use FakeFrameSource to avoid requiring real camera hardware.
"""
from __future__ import annotations