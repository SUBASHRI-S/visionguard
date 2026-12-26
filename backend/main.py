"""Run with:  uvicorn backend.main:create_app --factory --port 8000

A factory (not a module-level ``app``) so importing this file never creates a database by accident
and tests can build an app with their own settings.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend import __version__
from backend.api.routes import api, public, ws
from backend.core.config import Settings, SettingsError
from backend.core.ratelimit import RateLimiter
from cameras.store import CameraStore
from incidents.store import IncidentStore
from jobs.store import JobStore


def _yolo_factory(settings: Settings):
    def make():
        from pipeline.detector import YoloDetector  # heavy: loaded on the first job, not at start-up

        from pipeline.factory import detector_floor  # the tracker needs the weak person detections too

        ppe = YoloDetector(settings.weights, imgsz=settings.imgsz, conf=detector_floor(settings.conf), device=settings.device)
        if settings.person_weights is None:
            return ppe
        from pipeline.detector import CombinedDetector, YoloPersonDetector

        people = YoloPersonDetector(settings.person_weights, imgsz=settings.imgsz,
                                    conf=detector_floor(settings.conf), device=settings.device)
        return CombinedDetector(ppe, people)

    return make


def _load_safety_config(path) -> dict | None:
    import yaml

    if not path.is_file():
        raise SettingsError(f"VG_SAFETY_CONFIG {path} does not exist")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def create_app(settings: Settings | None = None, *, detector_factory=None) -> FastAPI:
    """``detector_factory`` (a function returning a detector) lets tests run analysis with a fake
    model; in normal use the YOLO model is built from the VG_WEIGHTS setting."""
    settings = settings or Settings.from_env()
    if settings.weights is not None and not settings.weights.is_file():
        raise SettingsError(f"VG_WEIGHTS {settings.weights} does not exist")
    store = IncidentStore(settings.db_url)
    store.create_schema()          # idempotent; done here so a bare TestClient(app) works too
    jobs = JobStore(store.engine)
    jobs.create_schema()
    cameras = CameraStore(store.engine)
    cameras.create_schema()

    worker = None
    if settings.analysis_enabled or detector_factory is not None:
        from jobs.worker import AnalysisWorker  # imports OpenCV: only when analysis is on

        worker = AnalysisWorker(
            incidents=store, jobs=jobs, detector_factory=detector_factory or _yolo_factory(settings),
            uploads_root=settings.upload_root, outputs_root=settings.evidence_root,
            safety_config=_load_safety_config(settings.safety_config) if settings.safety_config.is_file() else None,
            keep_uploads=settings.keep_uploads, min_confidence=settings.conf,
            run_info={"weights": settings.weights.name if settings.weights else "injected", "imgsz": settings.imgsz,
                      "conf": settings.conf, "device": settings.device,
                      "person_weights": settings.person_weights or "same model"})

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if worker is not None:
            worker.start()
        yield
        if worker is not None:
            worker.stop()
        store.dispose()

    app = FastAPI(title="VisionGuard API", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.store = store
    app.state.jobs = jobs
    app.state.cameras = cameras
    app.state.worker = worker
    # A fresh limiter per app/process -- never a module-level instance -- so one test's (or one
    # worker's) login attempts can't throttle another's, the same isolation mistake already fixed
    # once this week for python-dotenv and os.environ.
    app.state.login_limiter = RateLimiter(settings.login_rate_limit, settings.login_rate_limit_window_seconds)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                       allow_methods=["GET", "PATCH", "POST", "PUT", "DELETE"],
                       allow_headers=["Authorization", "Content-Type"])
    app.include_router(public)
    app.include_router(api)
    app.include_router(ws)
    return app
