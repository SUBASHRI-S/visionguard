"""What the API sends and receives. Server file paths are never exposed: evidence is a URL."""
from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from incidents.store import IncidentRecord

Status = Literal["open", "acknowledged", "resolved", "false_positive"]


class IncidentSummary(BaseModel):
    id: int
    run_id: str
    camera_id: str
    rule_id: str
    track_id: int
    episode: int
    severity: str
    tier: str | None = None  # "warning" or "violation"; None when not set
    status: Status
    active: bool
    started_s: float
    opened_s: float | None
    last_violation_s: float | None
    ended_s: float | None
    end_reason: str | None
    violating_frames: int
    uncertain_frames: int
    created_at: datetime
    updated_at: datetime


class HistoryEntry(BaseModel):
    kind: str
    from_status: str | None
    to_status: str | None
    actor: str
    note: str
    at: datetime


class EvidenceLink(BaseModel):
    kind: str
    url: str


class IncidentDetail(IncidentSummary):
    details: dict[str, Any]
    history: list[HistoryEntry]
    evidence: list[EvidenceLink]


class IncidentPage(BaseModel):
    items: list[IncidentSummary]
    total: int
    limit: int
    offset: int


class StatusUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Status
    actor: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)] = Field(
        description="who is making the change")
    note: str = Field(default="", max_length=500)


class Health(BaseModel):
    status: Literal["ok"]
    version: str
    database: Literal["ok"]


def summary_from(record: IncidentRecord) -> IncidentSummary:
    return IncidentSummary(**{k: getattr(record, k) for k in IncidentSummary.model_fields})


def detail_from(record: IncidentRecord) -> IncidentDetail:
    base = {k: getattr(record, k) for k in IncidentSummary.model_fields}
    evidence = [EvidenceLink(kind=e["kind"], url=f"/api/v1/incidents/{record.id}/evidence/{e['kind']}")
                for e in record.evidence]
    return IncidentDetail(**base, details=record.details, history=[HistoryEntry(**h) for h in record.history],
                          evidence=evidence)


# ------------------------------------------------------------------ video analysis

JobStatusName = Literal["queued", "running", "succeeded", "failed", "cancelled"]


class AnalysisJob(BaseModel):
    id: str
    original_name: str
    camera_id: str
    status: JobStatusName
    progress: float | None
    frames_done: int
    frames_total: int
    error: str | None
    options: dict[str, Any]
    summary: dict[str, Any] | None
    cancel_requested: bool
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    incidents_url: str
    video_url: str | None


class AnalysisPage(BaseModel):
    items: list[AnalysisJob]
    total: int
    limit: int
    offset: int


class BoxOut(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionOut(BaseModel):
    class_name: str
    confidence: float
    box: BoxOut


class PersonStatus(BaseModel):
    """What was concluded about one person inside the work area (or every detected person, if no
    work area was sent). ``helmet``/``vest`` are 'yes', 'no' or 'unknown' -- only 'no' can raise a
    violation; 'unknown' means the evidence was too weak to judge either way, and ``reasons``
    explains why."""

    person_index: int
    box: BoxOut
    helmet: Literal["yes", "no", "unknown"]
    vest: Literal["yes", "no", "unknown"]
    is_operator: bool
    reasons: list[str]


class ViolationOut(BaseModel):
    rule_id: str
    outcome: Literal["violation", "uncertain"]
    severity: Literal["low", "medium", "high"]
    person_index: int
    details: dict[str, Any]


class ImageDetectionResult(BaseModel):
    camera_id: str
    frame_width: int
    frame_height: int
    detections: list[DetectionOut]
    people: list[PersonStatus]
    outside_work_area: list[BoxOut]
    violations: list[ViolationOut]
    timings_ms: dict[str, float]


class ModelInfo(BaseModel):
    enabled: bool
    weights_name: str | None = None
    person_weights: str | None = None
    weights_sha256: str | None = None
    imgsz: int | None = None
    conf: float | None = None
    device: str | None = None
    classes: list[str] | None = None
    max_upload_mb: int | None = None
    max_video_seconds: float | None = None
    allowed_extensions: list[str] | None = None


CameraId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,119}$")]


class CameraIn(BaseModel):
    """A new camera. ``id`` is the stable identifier used in URLs and in ``camera_id`` on video and
    image uploads -- letters, digits, ``_`` and ``-`` only, so it is always safe in a path.

    ``source`` is optional: a webcam index (0, 1, ...) or RTSP/HTTP URL for live camera detection.
    """

    id: CameraId
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    enabled: bool = True
    source: Annotated[str | None, StringConstraints(max_length=500)] = None


class CameraUpdate(BaseModel):
    """``None`` (the default) leaves a field unchanged; there is no way to unset ``name`` -- a
    camera always has one."""

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)] | None = None
    enabled: bool | None = None
    source: Annotated[str | None, StringConstraints(max_length=500)] = None


class CameraOut(BaseModel):
    id: str
    name: str
    enabled: bool
    source: str | None
    work_area: list[list[float]] | None
    zones: list[dict[str, Any]]
    safety_config: dict[str, Any] | None
    created_at: datetime
    updated_at: datetime


class ZonesIn(BaseModel):
    """The same shape ``work_area``/``zones`` take on the video and image endpoints, just as real
    JSON instead of form-encoded strings. ``work_area`` is a single polygon (or ``null`` for none);
    ``zones`` is a list of ``{"name": ..., "polygon": [[x, y], ...]}``, each validated the same way
    before anything is saved -- see ``backend/api/cameras.py``."""

    work_area: list[list[float]] | None = None
    zones: list[dict[str, Any]] = Field(default_factory=list)


class RulesIn(BaseModel):
    """``safety_config`` is the same mapping ``SafetyEngine.from_config`` validates elsewhere
    (``enabled_rules``, ``ppe``, ``zone``, ``proximity``) -- ``null`` clears the camera's override
    and falls back to the server's own default safety configuration."""

    safety_config: dict[str, Any] | None = None
