"""Video analysis endpoints (upload a video, follow the job, fetch the annotated result) and the
single-image detection endpoint.

Rules this file enforces (each has a test):
* only video file types are accepted, and the file must really open as a video; only image file
  types are accepted for a single image, and it must really decode as one;
* the size and length limits come from the settings, and an oversized upload is refused before it
  is copied anywhere (video) or decoded (image);
* the uploaded file name is only ever shown back to the user, never used as a path;
* job ids are checked against a fixed pattern before they touch the file system;
* analysis is optional: without model weights these endpoints answer 503 and say why;
* a single image is judged by the exact same detector, safety rules and work-area/zone handling as
  one frame of a video, so the two never disagree about what counts as a violation;
* a request's own ``work_area``/``zones`` always win; only when it supplies neither does a
  registered camera's saved zones apply, and a registered camera's saved rule override (if any)
  always applies, since there is no per-request way to supply one directly (see
  ``resolve_camera_overrides``).
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from backend.api.cameras import get_cameras
from backend.api.schemas import (
    AnalysisJob, AnalysisPage, BoxOut, DetectionOut, ImageDetectionResult, JobStatusName, ModelInfo,
    PersonStatus, ViolationOut)
from backend.core.config import Settings
from cameras.store import CameraNotFound, CameraStore
from jobs.store import JobAlreadyFinished, JobNotFound, JobRecord, JobStore
from safety.zones import Zone, ZoneError

ALLOWED_EXTENSIONS = (".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm")
ALLOWED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
JOB_ID = re.compile(r"^[0-9a-f]{12}$")
CHUNK = 1024 * 1024
MAX_ZONES = 20
CLASSES = ("person", "helmet", "vest", "forklift")  # what the model is trained to find
PUBLIC_OPTIONS = ("stride", "max_seconds", "open_after_seconds", "close_after_seconds", "memory_seconds")

router = APIRouter()


def get_worker(request: Request):
    worker = getattr(request.app.state, "worker", None)
    if worker is None:
        raise HTTPException(status_code=503, detail="video analysis is not enabled on this server (set VG_WEIGHTS)")
    return worker


def get_jobs(request: Request) -> JobStore:
    return request.app.state.jobs


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def clean_name(name: str | None) -> str:
    """A display name: no folders, no control characters, at most 120 characters."""
    base = (name or "video").replace("\\", "/").rsplit("/", 1)[-1]
    base = "".join(ch for ch in base if ch.isprintable()).strip()
    return base[:120] or "video"


def clean_camera(value: str | None, fallback: str) -> str:
    text = "".join(ch for ch in (value or "") if ch.isprintable()).strip()[:120]
    if value is not None and not text:
        raise HTTPException(status_code=422, detail="camera_id must not be empty")
    return text or fallback


def job_json(job: JobRecord, worker) -> AnalysisJob:
    video = job.status == "succeeded" and (worker.output_dir(job.id) / "annotated.mp4").is_file()
    return AnalysisJob(
        id=job.id, original_name=job.original_name, camera_id=job.camera_id, status=job.status,
        progress=job.progress, frames_done=job.frames_done, frames_total=job.frames_total, error=job.error,
        options={**{k: job.options[k] for k in PUBLIC_OPTIONS if k in job.options},
                 "zones": len(job.options.get("zones", [])), "work_area": bool(job.options.get("work_area")),
                 "safety_config_override": bool(job.options.get("safety_config"))},
        summary=job.summary, cancel_requested=job.cancel_requested, created_at=job.created_at,
        started_at=job.started_at, finished_at=job.finished_at,
        incidents_url=f"/api/v1/incidents?run_id={job.id}",
        video_url=f"/api/v1/analyses/{job.id}/video" if video else None)


def parse_zones(work_area: str | None, zones: str | None) -> tuple[list | None, list[dict[str, Any]]]:
    """Read the optional polygon fields. Raises 422 with a readable reason; never a stack trace."""
    area_polygon: list | None = None
    zone_list: list[dict[str, Any]] = []
    try:
        if work_area:
            area_polygon = json.loads(work_area)
            Zone.from_dict({"name": "work_area", "polygon": area_polygon})
        if zones:
            zone_list = json.loads(zones)
            if not isinstance(zone_list, list) or len(zone_list) > MAX_ZONES:
                raise ZoneError(f"zones must be a list of at most {MAX_ZONES} zones")
            for z in zone_list:
                Zone.from_dict(z)
    except (json.JSONDecodeError, ZoneError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"invalid zone data: {exc}") from None
    return area_polygon, zone_list


def resolve_camera_overrides(
    cameras: CameraStore, camera_id: str, area_polygon: list | None, zone_list: list[dict[str, Any]],
) -> tuple[list | None, list[dict[str, Any]], dict[str, Any] | None]:
    """A registered camera's saved zones apply only when the request didn't supply its own -- an
    explicit ``work_area``/``zones`` on the request always wins, exactly as if no camera were
    registered at all. A registered camera's saved rule override, if any, always applies, since
    there is no per-request way to supply one directly; ``None`` means "use the server's default
    safety configuration", the same as when no camera is registered. A ``camera_id`` that isn't a
    registered camera (the common case -- registering a camera is optional) behaves exactly as
    before this existed."""
    try:
        camera = cameras.get(camera_id)
    except CameraNotFound:
        return area_polygon, zone_list, None
    if area_polygon is None and not zone_list:
        area_polygon, zone_list = camera.work_area, camera.zones
    return area_polygon, zone_list, camera.safety_config


def save_upload(source, target: Path, limit_bytes: int) -> int:
    """Copy at most ``limit_bytes``; raises 413 (and leaves nothing behind) if the file is bigger."""
    written = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as out:
        while chunk := source.read(CHUNK):
            written += len(chunk)
            if written > limit_bytes:
                raise HTTPException(status_code=413, detail="the video is larger than the allowed size")
            out.write(chunk)
    return written


def check_video(path: Path, max_seconds: float) -> None:
    """Open the file as a video. Raises 422 if it is unreadable or too long."""
    import cv2  # imported here so the API without analysis does not need OpenCV

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise HTTPException(status_code=422, detail="the file is not a readable video")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        if not 0 < fps <= 240 or frames <= 0:
            raise HTTPException(status_code=422, detail="the video has no usable frame rate or no frames")
        if frames / fps > max_seconds:
            raise HTTPException(status_code=422, detail=f"the video is longer than {max_seconds:g} seconds")
    finally:
        cap.release()


@router.post("/analyses", response_model=AnalysisJob, status_code=202)
async def create_analysis(
    request: Request,
    file: Annotated[UploadFile, File()],
    camera_id: Annotated[str | None, Form()] = None,
    stride: Annotated[int, Form(ge=1, le=10)] = 1,
    max_seconds: Annotated[float | None, Form(gt=0, le=7200)] = None,
    open_after_seconds: Annotated[float, Form(ge=0.5, le=60)] = 3.0,
    close_after_seconds: Annotated[float, Form(ge=0.5, le=60)] = 2.0,
    memory_seconds: Annotated[float, Form(ge=0, le=30)] = 5.0,
    work_area: Annotated[str | None, Form()] = None,
    zones: Annotated[str | None, Form()] = None,
    worker=Depends(get_worker),
    jobs: JobStore = Depends(get_jobs),
    settings: Settings = Depends(get_settings),
    cameras: CameraStore = Depends(get_cameras),
) -> AnalysisJob:
    limit = settings.max_upload_mb * 1024 * 1024
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit + 64 * 1024:
        raise HTTPException(status_code=413, detail="the video is larger than the allowed size")
    name = clean_name(file.filename)
    extension = Path(name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail=f"unsupported file type; use one of {', '.join(ALLOWED_EXTENSIONS)}")
    camera = clean_camera(camera_id, Path(name).stem[:120] or "camera")
    area_polygon, zone_list = parse_zones(work_area, zones)
    area_polygon, zone_list, safety_config = resolve_camera_overrides(cameras, camera, area_polygon, zone_list)

    job_id = uuid.uuid4().hex[:12]
    folder = worker.upload_dir(job_id)
    source_name = f"source{extension}"
    try:
        size = await run_in_threadpool(save_upload, file.file, folder / source_name, limit)
        if size == 0:
            raise HTTPException(status_code=400, detail="the uploaded file is empty")
        await run_in_threadpool(check_video, folder / source_name, settings.max_video_seconds)
        job = jobs.create(job_id, original_name=name, camera_id=camera, options={
            "source_name": source_name, "stride": stride, "max_seconds": max_seconds,
            "open_after_seconds": open_after_seconds, "close_after_seconds": close_after_seconds,
            "memory_seconds": memory_seconds,
            "work_area": ({"name": "work_area", "polygon": area_polygon} if area_polygon else None),
            "zones": zone_list, "safety_config": safety_config})
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)  # a refused upload leaves nothing on disk
        raise
    worker.submit(job_id)
    return job_json(job, worker)


async def read_image_upload(file: UploadFile, limit_bytes: int):
    """Reads the whole upload into memory -- images are small, so unlike a video there is no job
    queue or disk bookkeeping needed -- and decodes it as a BGR frame. Raises the same 413/400/422
    the video upload path does, for the same reasons."""
    import cv2  # imported here, not at module level: an API with analysis disabled needs no OpenCV
    import numpy as np

    data = await file.read(limit_bytes + 1)
    if len(data) > limit_bytes:
        raise HTTPException(status_code=413, detail="the image is larger than the allowed size")
    if not data:
        raise HTTPException(status_code=400, detail="the uploaded file is empty")
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=422, detail="the file is not a readable image")
    return frame


@router.post("/detect", response_model=ImageDetectionResult)
async def detect_image(
    file: Annotated[UploadFile, File()],
    camera_id: Annotated[str | None, Form()] = None,
    work_area: Annotated[str | None, Form()] = None,
    zones: Annotated[str | None, Form()] = None,
    worker=Depends(get_worker),
    settings: Settings = Depends(get_settings),
    cameras: CameraStore = Depends(get_cameras),
) -> ImageDetectionResult:
    """Judge a single image the same way the video pipeline judges one frame of video: the same
    shared detector (``worker.get_detector()``, loaded once), the same safety rule configuration,
    and the same work-area/zone handling -- just without tracking or multi-frame incidents, since
    there is only one frame to look at. Synchronous: an image is small enough not to need the job
    queue video analysis uses, so the result comes back in the response instead of being polled
    for."""
    from pipeline.factory import PipelineOptions, build_pipeline  # heavy (torch via the tracker):
    # only imported when analysis is enabled, same reasoning as elsewhere in this file

    name = clean_name(file.filename)
    extension = Path(name).suffix.lower()
    if extension not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=415,
                            detail=f"unsupported file type; use one of {', '.join(ALLOWED_IMAGE_EXTENSIONS)}")
    camera = clean_camera(camera_id, Path(name).stem[:120] or "camera")
    area_polygon, zone_list = parse_zones(work_area, zones)
    area_polygon, zone_list, safety_config = resolve_camera_overrides(cameras, camera, area_polygon, zone_list)
    work_area_zone = Zone.from_dict({"name": "work_area", "polygon": area_polygon}) if area_polygon else None

    limit = settings.max_upload_mb * 1024 * 1024
    frame = await read_image_upload(file, limit)

    detector = worker.get_detector()
    pipeline = build_pipeline(
        detector, fps=1.0,  # nominal: there is one frame, so no timing in this image affects the result
        options=PipelineOptions(
            camera_id=camera, stride=1, memory_seconds=0,  # no prior frames for equipment memory to draw on
            safety_config=safety_config if safety_config is not None else worker.safety_config,
            zones=tuple(Zone.from_dict(z) for z in zone_list), work_area=work_area_zone,
            min_confidence=worker.min_confidence))
    result = await run_in_threadpool(pipeline.process_frame, frame, 0, 0.0)

    def box_out(box) -> BoxOut:
        return BoxOut(x1=box.x1, y1=box.y1, x2=box.x2, y2=box.y2)

    return ImageDetectionResult(
        camera_id=camera, frame_width=frame.shape[1], frame_height=frame.shape[0],
        detections=[DetectionOut(class_name=d.class_name, confidence=d.confidence, box=box_out(d.box))
                    for d in result.detections],
        people=[PersonStatus(person_index=s.person_index, box=box_out(s.person.box), helmet=s.helmet,
                             vest=s.vest, is_operator=s.is_operator, reasons=list(s.reasons))
                for s in result.statuses],
        outside_work_area=[box_out(person.box) for person, _track_id in result.outside_persons],
        violations=[ViolationOut(rule_id=e.rule_id, outcome=e.outcome, severity=e.severity,
                                 person_index=e.person_index, details=e.details)
                    for e in result.events],
        timings_ms=result.timings_ms)


def _job_or_404(jobs: JobStore, job_id: str) -> JobRecord:
    if not JOB_ID.match(job_id):
        raise HTTPException(status_code=404, detail="analysis not found")
    try:
        return jobs.get(job_id)
    except JobNotFound:
        raise HTTPException(status_code=404, detail="analysis not found") from None


@router.get("/analyses", response_model=AnalysisPage)
def list_analyses(
    request: Request,
    jobs: JobStore = Depends(get_jobs),
    status: JobStatusName | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AnalysisPage:
    worker = get_worker(request)
    items, total = jobs.list(status=status, limit=limit, offset=offset)
    return AnalysisPage(items=[job_json(j, worker) for j in items], total=total, limit=limit, offset=offset)


@router.get("/analyses/{job_id}", response_model=AnalysisJob)
def get_analysis(job_id: str, worker=Depends(get_worker), jobs: JobStore = Depends(get_jobs)) -> AnalysisJob:
    return job_json(_job_or_404(jobs, job_id), worker)


@router.post("/analyses/{job_id}/cancel", response_model=AnalysisJob)
def cancel_analysis(job_id: str, worker=Depends(get_worker), jobs: JobStore = Depends(get_jobs)) -> AnalysisJob:
    _job_or_404(jobs, job_id)
    try:
        return job_json(jobs.request_cancel(job_id), worker)
    except JobAlreadyFinished as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


@router.get("/analyses/{job_id}/video")
def get_annotated_video(job_id: str, worker=Depends(get_worker), jobs: JobStore = Depends(get_jobs),
                        settings: Settings = Depends(get_settings)) -> FileResponse:
    job = _job_or_404(jobs, job_id)
    not_found = HTTPException(status_code=404, detail="annotated video not available")
    if job.status != "succeeded":
        raise not_found
    try:
        path = (worker.output_dir(job_id) / "annotated.mp4").resolve(strict=True)
        root = settings.evidence_root.resolve()
    except (OSError, RuntimeError):
        raise not_found from None
    if not path.is_relative_to(root) or not path.is_file():
        raise not_found
    return FileResponse(path, media_type="video/mp4", filename=f"{job.camera_id[:60]}-annotated.mp4")


@router.get("/model", response_model=ModelInfo)
def model_info(request: Request, settings: Settings = Depends(get_settings)) -> ModelInfo:
    if getattr(request.app.state, "worker", None) is None:
        return ModelInfo(enabled=False)
    # Limits are reported whenever analysis is on, so a client can check a file before uploading it.
    info = ModelInfo(
        enabled=True, max_upload_mb=settings.max_upload_mb, max_video_seconds=settings.max_video_seconds,
        allowed_extensions=list(ALLOWED_EXTENSIONS), classes=list(CLASSES))
    if settings.weights is None:  # a detector supplied by code (tests, embedding): no file to describe
        return info
    cached = getattr(request.app.state, "weights_sha256", None)
    if cached is None:
        digest = hashlib.sha256()
        with settings.weights.open("rb") as handle:
            for block in iter(lambda: handle.read(CHUNK), b""):
                digest.update(block)
        cached = request.app.state.weights_sha256 = digest.hexdigest()
    return info.model_copy(update={
        "weights_name": settings.weights.name, "person_weights": settings.person_weights, "weights_sha256": cached, "imgsz": settings.imgsz,
        "conf": settings.conf, "device": settings.device})
