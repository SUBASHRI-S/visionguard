"""The ``cameras`` table: a camera's identity plus its own work-area/zones and safety-rule overrides.

A camera registered here is a convenience, not a requirement: the video and image detection
endpoints (``backend/api/analyses.py``) still accept ``work_area``/``zones`` directly on each
request and work exactly as before whether or not a camera of that id is registered. What this
store adds is a place to save those settings once per camera instead of resending them on every
upload -- the dashboard's camera/zone/rule pages (not yet built) and any future caller can read a
camera's standing configuration here rather than keeping their own copy of it.

``safety_config`` is stored exactly as ``SafetyEngine.from_config`` understands it (the same shape
as ``experiments/safety/chosen.yaml``, loaded by ``VG_SAFETY_CONFIG``): ``None`` means "use the
server's own default safety configuration for this camera", not "no rules". Validation of zones and
safety_config happens once, in the API layer, before either one reaches this store (see
``backend/api/cameras.py``); this store only ever persists values already known to be valid.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Engine, String, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class CameraError(RuntimeError):
    """Base class for camera-registry problems callers are expected to handle."""


class CameraNotFound(CameraError, KeyError):
    pass


class CameraAlreadyExists(CameraError):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: datetime | None) -> datetime | None:
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


class Base(DeclarativeBase):
    pass


class CameraRow(Base):
    __tablename__ = "cameras"

    id: Mapped[str] = mapped_column(String(120), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    source: Mapped[str | None] = mapped_column(String(500), nullable=True)
    work_area: Mapped[list | None] = mapped_column(JSON, nullable=True)
    zones: Mapped[list] = mapped_column(JSON, default=list)
    safety_config: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


@dataclass(frozen=True)
class CameraRecord:
    id: str
    name: str
    enabled: bool
    source: str | None
    work_area: list | None
    zones: list[dict[str, Any]]
    safety_config: dict[str, Any] | None
    created_at: datetime
    updated_at: datetime


def _record(row: CameraRow) -> CameraRecord:
    return CameraRecord(
        id=row.id, name=row.name, enabled=row.enabled, source=row.source,
        work_area=row.work_area, zones=list(row.zones or []), safety_config=row.safety_config,
        created_at=_aware(row.created_at), updated_at=_aware(row.updated_at),  # type: ignore[arg-type]
    )


class CameraStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._sessions = sessionmaker(engine, expire_on_commit=False)

    def create_schema(self) -> None:
        Base.metadata.create_all(self.engine)

    def _session(self) -> Session:
        return self._sessions()

    def _row(self, session: Session, camera_id: str) -> CameraRow:
        row = session.get(CameraRow, camera_id)
        if row is None:
            raise CameraNotFound(camera_id)
        return row

    # ---- registry

    def create(self, camera_id: str, *, name: str, enabled: bool = True, source: str | None = None) -> CameraRecord:
        with self._session() as session, session.begin():
            if session.get(CameraRow, camera_id) is not None:
                raise CameraAlreadyExists(camera_id)
            row = CameraRow(id=camera_id, name=name, enabled=enabled, source=source)
            session.add(row)
            session.flush()
            return _record(row)

    def get(self, camera_id: str) -> CameraRecord:
        with self._session() as session:
            return _record(self._row(session, camera_id))

    def list(self) -> list[CameraRecord]:
        with self._session() as session:
            rows = session.scalars(select(CameraRow).order_by(CameraRow.id))
            return [_record(r) for r in rows]

    def update(self, camera_id: str, *, name: str | None = None, enabled: bool | None = None,
               source: str | None = None) -> CameraRecord:
        with self._session() as session, session.begin():
            row = self._row(session, camera_id)
            if name is not None:
                row.name = name
            if enabled is not None:
                row.enabled = enabled
            if source is not None:
                row.source = source
            return _record(row)

    def delete(self, camera_id: str) -> None:
        with self._session() as session, session.begin():
            session.delete(self._row(session, camera_id))

    # ---- source (live camera)

    def set_source(self, camera_id: str, *, source: str | None) -> CameraRecord:
        with self._session() as session, session.begin():
            row = self._row(session, camera_id)
            row.source = source
            return _record(row)

    # ---- zones and rules (each already validated by the caller -- see module docstring)

    def set_zones(self, camera_id: str, *, work_area: list | None, zones: list[dict[str, Any]]) -> CameraRecord:
        with self._session() as session, session.begin():
            row = self._row(session, camera_id)
            row.work_area, row.zones = work_area, zones
            return _record(row)

    def set_rules(self, camera_id: str, *, safety_config: dict[str, Any] | None) -> CameraRecord:
        with self._session() as session, session.begin():
            row = self._row(session, camera_id)
            row.safety_config = safety_config
            return _record(row)
