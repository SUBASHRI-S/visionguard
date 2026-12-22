"""Runs analysis jobs one at a time on a background thread.

One at a time on purpose: the detector is a neural network on a CPU, so two jobs at once would each
take twice as long and the model object is not safe to share between threads.

What a reviewer needs to know:
* Progress is written to the database about every 25 processed frames, and the same call tells the
  worker whether a cancel was requested, so a cancel takes effect within a second or so.
* A cancelled or failed job ends its incidents (``end_reason`` analysis_cancelled / analysis_failed),
  so nothing is left looking as if it were still happening. Incidents found before that are kept.
* The uploaded source video is deleted when the job ends, unless ``keep_uploads`` is set. The
  annotated video and the evidence pictures stay.
* Error text shown to users never contains server paths; the full error goes to the log.
"""
from __future__ import annotations

import logging
import queue
import shutil
import threading
from pathlib import Path
from typing import Any, Callable

import cv2

from incidents.store import IncidentStore
from jobs.store import JobAlreadyFinished, JobStore
from pipeline.detector import DetectorError, FrameDetector
from pipeline.factory import PipelineOptions, build_pipeline
from pipeline.runner import VideoError, process_video
from safety.zones import Zone, ZoneError

logger = logging.getLogger(__name__)


class _Stop(Exception):
    """Raised inside the progress callback to end a run early."""


class _Cancelled(_Stop):
    pass


class _ShuttingDown(_Stop):
    pass


def compact_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """The part of a run's summary worth keeping in the database."""
    return {
        "frames_processed": summary["frames_processed"], "source_frames": summary["source_frames"],
        "fps": summary["fps"], "frame_size": summary["frame_size"], "wall_seconds": summary["wall_seconds"],
        "incidents": len(summary["incidents"]), "tracks": len(summary["tracks"]),
        "timing_ms": {k: round(v, 1) for k, v in summary["timing_ms"].items()},
        "events_per_rule": summary.get("events_per_rule", {}),
        "coverage": summary.get("coverage"),
    }


def public_error(exc: BaseException) -> str:
    """A message safe to show to a user: no paths, no internals."""
    if isinstance(exc, VideoError):
        return "the video could not be read (unsupported or damaged file)"
    if isinstance(exc, (DetectorError, ImportError)):
        return "the detection model could not be loaded; see the server log"
    if isinstance(exc, (ZoneError, ValueError)):
        return f"invalid analysis options: {exc}"
    return f"analysis failed ({type(exc).__name__}); see the server log"


def zone_from_option(value: Any) -> Zone:
    return Zone.from_dict(value)


class AnalysisWorker:
    def __init__(
        self,
        *,
        incidents: IncidentStore,
        jobs: JobStore,
        detector_factory: Callable[[], FrameDetector],
        uploads_root: Path,
        outputs_root: Path,
        safety_config: dict[str, Any] | None = None,
        keep_uploads: bool = False,
        write_video: bool = True,
        run_info: dict[str, Any] | None = None,
        min_confidence: float | None = None,
    ) -> None:
        self.incidents, self.jobs = incidents, jobs
        self._detector_factory = detector_factory
        self.uploads_root, self.outputs_root = Path(uploads_root), Path(outputs_root)
        self.safety_config = safety_config
        self.keep_uploads, self.write_video = keep_uploads, write_video
        self.run_info = run_info or {}
        self.min_confidence = min_confidence  # judge only detections this confident; the tracker sees weaker ones
        self._detector: FrameDetector | None = None
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()

    # ---- paths (the single place that decides where a job's files live)

    def upload_dir(self, job_id: str) -> Path:
        return self.uploads_root / job_id

    def output_dir(self, job_id: str) -> Path:
        return self.outputs_root / "analyses" / job_id

    # ---- lifecycle

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stopping.clear()
        for job_id in self.jobs.recover():  # jobs that were waiting when the server stopped
            self._queue.put(job_id)
        self._thread = threading.Thread(target=self._loop, name="analysis-worker", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 15.0) -> None:
        if self._thread is None:
            return
        self._stopping.set()
        self._queue.put(None)
        self._thread.join(timeout)
        self._thread = None

    def submit(self, job_id: str) -> None:
        self._queue.put(job_id)

    def join(self) -> None:
        """Block until every submitted job has finished (used by tests)."""
        self._queue.join()

    # ---- the loop

    def _warm_up(self) -> None:
        """The tracker pulls in PyTorch the first time it is built, which can take many seconds on a
        cold start. Doing it here means the first uploaded video does not pay for it."""
        try:
            from trackers import PersonTracker

            PersonTracker()
        except Exception:
            logger.exception("tracker warm-up failed; the first job will report the real error")

    def _loop(self) -> None:
        self._warm_up()
        while True:
            job_id = self._queue.get()
            try:
                if job_id is None:
                    return
                if self._stopping.is_set():
                    continue
                self._run(job_id)
            except Exception:  # one bad job must never kill the worker
                logger.exception("analysis worker crashed on job %s", job_id)
            finally:
                self._queue.task_done()

    def get_detector(self) -> FrameDetector:
        """Loads the model on first use and caches it; every job (and, via the image-detection
        endpoint, every single-image request) shares this one instance rather than each loading its
        own copy of the weights."""
        if self._detector is None:
            self._detector = self._detector_factory()
        return self._detector

    def _run(self, job_id: str) -> None:
        try:
            job = self.jobs.mark_running(job_id)
        except JobAlreadyFinished:  # cancelled while it waited
            self._cleanup_upload(job_id)
            return
        opts = job.options
        source = self.upload_dir(job_id) / opts["source_name"]
        try:
            if not source.is_file():
                raise VideoError("uploaded video is missing")
            detector = self.get_detector()
            cap = cv2.VideoCapture(str(source))
            try:
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            finally:
                cap.release()
            if not 0 < fps <= 240:
                raise VideoError("unusable frame rate")
            work_area = zone_from_option(opts["work_area"]) if opts.get("work_area") else None
            # A camera registered with its own rule override (resolved once, at job-creation time, in
            # backend/api/analyses.py) uses that instead of the server's own default; opts.get(...) is
            # None both when no camera is registered and for jobs created before this existed, so either
            # way this falls back to exactly the old, single server-wide safety_config.
            job_safety_config = opts.get("safety_config")
            effective_safety_config = job_safety_config if job_safety_config is not None else self.safety_config
            pipeline = build_pipeline(
                detector, fps=fps,
                options=PipelineOptions(
                    camera_id=job.camera_id, stride=opts.get("stride", 1),
                    open_after_seconds=opts.get("open_after_seconds", 3.0),
                    close_after_seconds=opts.get("close_after_seconds", 2.0),
                    memory_seconds=opts.get("memory_seconds", 5.0), safety_config=effective_safety_config,
                    zones=tuple(zone_from_option(z) for z in opts.get("zones", [])), work_area=work_area,
                    min_confidence=self.min_confidence))

            def progress(done: int, total: int) -> None:
                if self.jobs.set_progress(job_id, done, total):
                    raise _Cancelled()
                if self._stopping.is_set():
                    raise _ShuttingDown()

            summary = process_video(
                source, pipeline, self.output_dir(job_id), frame_stride=opts.get("stride", 1),
                max_seconds=opts.get("max_seconds"), write_video=self.write_video,
                run_info={
                    **self.run_info, "original_name": job.original_name,
                    "safety_config": effective_safety_config or "defaults",
                    "tracker_config": {**pipeline.tracker.config.__dict__, "buffer_frames": pipeline.tracker.buffer_frames},
                    "temporal_config": pipeline.incidents.config.__dict__ if hasattr(pipeline.incidents, "config") else "n/a",
                    "memory_seconds": opts.get("memory_seconds", 5.0),
                }, sink=self.incidents,
                run_id=job_id, progress=progress)
            self.jobs.finish_ok(job_id, compact_summary(summary))
        except _Cancelled:
            self.incidents.close_run(job_id, reason="analysis_cancelled")
            self.jobs.finish_cancelled(job_id)
        except _ShuttingDown:
            self.incidents.close_run(job_id, reason="analysis_failed")
            self.jobs.finish_failed(job_id, "the server was shut down while this analysis was running")
        except Exception as exc:
            logger.exception("analysis %s failed", job_id)
            self.incidents.close_run(job_id, reason="analysis_failed")
            self.jobs.finish_failed(job_id, public_error(exc))
        finally:
            self._cleanup_upload(job_id)

    def _cleanup_upload(self, job_id: str) -> None:
        if not self.keep_uploads:
            shutil.rmtree(self.upload_dir(job_id), ignore_errors=True)
