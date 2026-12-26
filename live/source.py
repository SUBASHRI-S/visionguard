"""Frame sources for live camera detection.

FrameSource protocol allows different backends (webcam, RTSP, test fixtures).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import NamedTuple

import cv2
import numpy as np


class Frame(NamedTuple):
    """A single frame with its timestamp and frame index."""
    frame_index: int
    timestamp: float
    frame: np.ndarray


class FrameSource(ABC):
    """Protocol for sources that yield video frames."""

    @abstractmethod
    def read(self) -> Frame | None:
        """Read the next frame. Returns None when stream ends or errors."""
        ...

    @abstractmethod
    def close(self) -> None:
        """Release resources."""
        ...


class OpenCVFrameSource(FrameSource):
    """Frame source using OpenCV VideoCapture (webcam or video file)."""

    def __init__(self, source: str | int, start_index: int = 0, start_time: float = 0.0):
        """
        Args:
            source: webcam index (0, 1, ...) or RTSP/HTTP URL or video file path
            start_index: frame index to start from
            start_time: timestamp in seconds to start from
        """
        self._source = source
        self._cap: cv2.VideoCapture | None = None
        self._frame_index = start_index
        self._timestamp = start_time
        self._fps = 0.0
        self._opened = False

    def _ensure_open(self) -> bool:
        if self._opened:
            return self._cap is not None and self._cap.isOpened()
        self._opened = True
        self._cap = cv2.VideoCapture(str(self._source))
        return self._cap is not None and self._cap.isOpened()

    def read(self) -> Frame | None:
        if not self._ensure_open():
            return None
        ret, frame = self._cap.read()
        if not ret:
            return None
        fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        if self._fps == 0:
            self._fps = fps
        result = Frame(self._frame_index, self._timestamp, frame.copy())
        self._frame_index += 1
        self._timestamp += 1.0 / self._fps
        return result

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class FakeFrameSource(FrameSource):
    """Frame source for testing without real camera hardware.

    Yields frames from a list of numpy arrays, cycling if needed.
    """

    def __init__(self, frames: list[np.ndarray], stride: int = 1):
        """
        Args:
            frames: list of BGR frames (as numpy arrays) to yield
            stride: process every nth frame (default 1 = all frames)
        """
        self._frames = frames
        self._stride = stride
        self._index = 0
        self._frame_count = 0

    def read(self) -> Frame | None:
        while self._index < len(self._frames):
            frame = self._frames[self._index]
            if self._frame_count % self._stride == 0:
                result = Frame(self._frame_count // self._stride,
                             self._frame_count / 30.0,  # assume 30fps nominal
                             frame.copy())
                self._index += 1
                self._frame_count += self._stride
                return result
            self._index += 1
            self._frame_count += 1
        return None

    def close(self) -> None:
        pass