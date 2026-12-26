"""The camera registry: a place to save a camera's work area, zones and safety-rule overrides once,
instead of resending them on every video or image upload (see ``cameras/store.py`` for why this is
optional, not required, for those endpoints to work).

Rules this file enforces (each has a test):
* a camera id is a URL-safe slug (checked by the request schema itself, ``CameraIn.id``);
* creating a camera with an id already in use is refused, not silently overwritten;
* zones and a work area are validated exactly as the video/image endpoints validate them
  (``safety.zones.Zone``), so a camera can never be saved with data those endpoints would reject;
* a safety-rule override is validated with the same ``SafetyEngine.from_config`` the app itself
  uses to build its rules, so a camera can never be saved with rules the app could not actually run;
* every route except the WebSocket endpoint requires auth (mounted under ``api``, not ``public``).
* WebSocket endpoint streams JSON detection events (not video frames) with query-param JWT auth.
"""
from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket, WebSocketDisconnect

from backend.api.schemas import CameraIn, CameraOut, CameraUpdate, RulesIn, ZonesIn
from cameras.store import CameraAlreadyExists, CameraNotFound, CameraRecord, CameraStore
from safety.config import SafetyConfigError
from safety.engine import SafetyEngine
from safety.zones import Zone, ZoneError

MAX_ZONES = 20

router = APIRouter(prefix="/cameras", tags=["cameras"])

# WebSocket live-camera endpoint lives on its own router: browsers can't set custom
# headers on a WebSocket, so it does its own query-param JWT auth (?token=) and must
# not sit behind the header-based require_auth applied to every /api/v1 route.
ws_router = APIRouter(prefix="/ws/cameras", tags=["cameras"])


def get_cameras(request: Request) -> CameraStore:
    return request.app.state.cameras


def camera_out(record: CameraRecord) -> CameraOut:
    return CameraOut(
        id=record.id, name=record.name, enabled=record.enabled, source=record.source,
        work_area=record.work_area, zones=record.zones, safety_config=record.safety_config,
        created_at=record.created_at, updated_at=record.updated_at)


def validate_zones(work_area: list | None, zones: list[dict[str, Any]]) -> None:
    """Raises 422 with a readable reason; never a stack trace. Mirrors
    ``backend.api.analyses.parse_zones``, minus the JSON-string parsing step those form fields need
    and this JSON body does not."""
    try:
        if work_area is not None:
            Zone.from_dict({"name": "work_area", "polygon": work_area})
        if len(zones) > MAX_ZONES:
            raise ZoneError(f"zones must be a list of at most {MAX_ZONES} zones")
        for z in zones:
            Zone.from_dict(z)
    except (ZoneError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"invalid zone data: {exc}") from None


def validate_safety_config(safety_config: dict[str, Any] | None) -> None:
    """Raises 422 with a readable reason; never a stack trace."""
    if safety_config is None:
        return
    try:
        SafetyEngine.from_config(safety_config)
    except SafetyConfigError as exc:
        raise HTTPException(status_code=422, detail=f"invalid safety configuration: {exc}") from None


@router.post("", response_model=CameraOut, status_code=201)
def create_camera(body: CameraIn, cameras: Annotated[CameraStore, Depends(get_cameras)]) -> CameraOut:
    try:
        record = cameras.create(body.id, name=body.name, enabled=body.enabled, source=body.source)
    except CameraAlreadyExists:
        raise HTTPException(status_code=409, detail=f"camera '{body.id}' already exists") from None
    return camera_out(record)


@router.get("", response_model=list[CameraOut])
def list_cameras(cameras: Annotated[CameraStore, Depends(get_cameras)]) -> list[CameraOut]:
    return [camera_out(c) for c in cameras.list()]


@router.get("/{camera_id}", response_model=CameraOut)
def get_camera(camera_id: str, cameras: Annotated[CameraStore, Depends(get_cameras)]) -> CameraOut:
    try:
        return camera_out(cameras.get(camera_id))
    except CameraNotFound:
        raise HTTPException(status_code=404, detail="camera not found") from None


@router.patch("/{camera_id}", response_model=CameraOut)
def update_camera(camera_id: str, body: CameraUpdate,
                  cameras: Annotated[CameraStore, Depends(get_cameras)]) -> CameraOut:
    try:
        record = cameras.update(camera_id, name=body.name, enabled=body.enabled, source=body.source)
    except CameraNotFound:
        raise HTTPException(status_code=404, detail="camera not found") from None
    return camera_out(record)


@router.delete("/{camera_id}", status_code=204)
def delete_camera(camera_id: str, cameras: Annotated[CameraStore, Depends(get_cameras)]) -> None:
    try:
        cameras.delete(camera_id)
    except CameraNotFound:
        raise HTTPException(status_code=404, detail="camera not found") from None


@router.get("/{camera_id}/zones", response_model=ZonesIn)
def get_zones(camera_id: str, cameras: Annotated[CameraStore, Depends(get_cameras)]) -> ZonesIn:
    try:
        record = cameras.get(camera_id)
    except CameraNotFound:
        raise HTTPException(status_code=404, detail="camera not found") from None
    return ZonesIn(work_area=record.work_area, zones=record.zones)


@router.put("/{camera_id}/zones", response_model=ZonesIn)
def set_zones(camera_id: str, body: ZonesIn, cameras: Annotated[CameraStore, Depends(get_cameras)]) -> ZonesIn:
    validate_zones(body.work_area, body.zones)
    try:
        record = cameras.set_zones(camera_id, work_area=body.work_area, zones=body.zones)
    except CameraNotFound:
        raise HTTPException(status_code=404, detail="camera not found") from None
    return ZonesIn(work_area=record.work_area, zones=record.zones)


@router.get("/{camera_id}/rules", response_model=RulesIn)
def get_rules(camera_id: str, cameras: Annotated[CameraStore, Depends(get_cameras)]) -> RulesIn:
    try:
        record = cameras.get(camera_id)
    except CameraNotFound:
        raise HTTPException(status_code=404, detail="camera not found") from None
    return RulesIn(safety_config=record.safety_config)


@router.put("/{camera_id}/rules", response_model=RulesIn)
def set_rules(camera_id: str, body: RulesIn, cameras: Annotated[CameraStore, Depends(get_cameras)]) -> RulesIn:
    validate_safety_config(body.safety_config)
    try:
        record = cameras.set_rules(camera_id, safety_config=body.safety_config)
    except CameraNotFound:
        raise HTTPException(status_code=404, detail="camera not found") from None
    return RulesIn(safety_config=record.safety_config)


# -- Source endpoint for live camera detection --

@router.get("/{camera_id}/source", response_model=CameraOut)
def get_source(camera_id: str, cameras: Annotated[CameraStore, Depends(get_cameras)]) -> CameraOut:
    """Get a camera's live source (webcam index or RTSP URL)."""
    try:
        record = cameras.get(camera_id)
    except CameraNotFound:
        raise HTTPException(status_code=404, detail="camera not found") from None
    return camera_out(record)


@router.put("/{camera_id}/source", response_model=CameraOut)
def set_source(camera_id: str, source: Annotated[str | None, Query(max_length=500)],
               cameras: Annotated[CameraStore, Depends(get_cameras)]) -> CameraOut:
    """Set a camera's live source (webcam index like '0' or RTSP/HTTP URL).

    The source is used for live camera detection via WebSocket.
    An empty string is treated as None (clearing the source).
    """
    if source == "":
        source = None
    try:
        record = cameras.set_source(camera_id, source=source)
    except CameraNotFound:
        raise HTTPException(status_code=404, detail="camera not found") from None
    return camera_out(record)


# -- WebSocket streaming endpoint for live camera detection --


@ws_router.websocket("/{camera_id}")
async def ws_camera(
    websocket: WebSocket,
    camera_id: str,
    token: Annotated[str | None, Query()] = None,
):
    """WebSocket endpoint streaming JSON detection/incident events for a live camera.

    Uses query-param JWT auth (?token=...) since browsers can't set WebSocket headers.
    Streams structured JSON events (detections, violations, incident transitions), not video frames.
    """
    settings = websocket.app.state.settings
    # Check auth if enabled
    if settings.auth_enabled:
        if not token:
            await websocket.close(code=1008)  # Policy violation
            return
        from backend.core.auth import decode_jwt, AuthError
        try:
            decode_jwt(token, secret=settings.jwt_secret)  # type: ignore[arg-type]
        except AuthError:
            await websocket.close(code=1008)
            return

    cameras: CameraStore = websocket.app.state.cameras
    try:
        record = cameras.get(camera_id)
    except CameraNotFound:
        await websocket.close(code=1008)
        return

    if not record.enabled:
        await websocket.close(code=1008)
        return

    if record.source is None:
        await websocket.close(code=1008)
        return

    await websocket.accept()
    worker = websocket.app.state.worker
    if worker is None:
        await websocket.close(code=1008)
        return

    from live.source import OpenCVFrameSource
    from live.stream import LiveStream

    source = OpenCVFrameSource(record.source)
    stream = LiveStream(
        websocket=websocket,
        source_id=camera_id,
        detector=worker.get_detector(),
        safety_config=record.safety_config,
        zones=tuple(Zone.from_dict(z) for z in record.zones),
        work_area=Zone.from_dict(record.work_area) if record.work_area else None,
        max_seconds=settings.max_live_seconds,
        max_sessions=settings.max_live_sessions,
    )

    try:
        await stream.process_stream(source)
    except WebSocketDisconnect:
        pass
    finally:
        source.close()
