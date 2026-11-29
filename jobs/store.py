"""The ``analysis_jobs`` table and its state rules.

States:  queued -> running -> succeeded | failed | cancelled      (queued -> cancelled directly)
Finished states never change, so a late progress update or a second cancel cannot rewrite history.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

from sqlalchemy import JSON, Boolean, DateTime, Engine, Integer, String, Text, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
FINISHED = frozenset({"succeeded", "failed", "cancelled"})


class JobError(RuntimeError):
    """Base class for job problems callers are expected to handle."""


class JobNotFound(JobError, KeyError):
    pass


class JobAlreadyFinished(JobError):
    pass


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: datetime | None) -> datetime | None:
    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


class Base(DeclarativeBase):
    pass


class JobRow(Base):
    __tablename__ = "analysis_jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    original_name: Mapped[str] = mapped_column(String(200))
    camera_id: Mapped[str] = mapped_column(String(120))
    status: Mapped[str] = mapped_column(String(20), default="queued", index=True)
    frames_done: Mapped[int] = mapped_column(Integer, default=0)
    frames_total: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    options: Mapped[dict] = mapped_column(JSON, default=dict)
    summary: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


@dataclass(frozen=True)
class JobRecord:
    id: str
    original_name: str
    camera_id: str
    status: JobStatus
    frames_done: int
    frames_total: int
    error: str | None
    options: dict[str, Any]
    summary: dict[str, Any] | None
    cancel_requested: bool
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None

    @property
    def progress(self) -> float | None:
        """0 to 1, or None while the total frame count is unknown."""
        if self.status == "succeeded":
            return 1.0
        if self.frames_total <= 0:
            return None
        return min(1.0, self.frames_done / self.frames_total)


def _record(row: JobRow) -> JobRecord:
    return JobRecord(
        id=row.id, original_name=row.original_name, camera_id=row.camera_id, status=row.status,  # type: ignore[arg-type]
        frames_done=row.frames_done, frames_total=row.frames_total, error=row.error,
        options=dict(row.options or {}), summary=row.summary, cancel_requested=row.cancel_requested,
        created_at=_aware(row.created_at), started_at=_aware(row.started_at),  # type: ignore[arg-type]
        finished_at=_aware(row.finished_at),
    )


class JobStore:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self._sessions = sessionmaker(engine, expire_on_commit=False)

    def create_schema(self) -> None:
        Base.metadata.create_all(self.engine)

    def _session(self) -> Session:
        return self._sessions()

    def _row(self, session: Session, job_id: str) -> JobRow:
        row = session.get(JobRow, job_id)
        if row is None:
            raise JobNotFound(job_id)
        return row

    # ---- creating and reading

    def create(self, job_id: str, *, original_name: str, camera_id: str, options: dict[str, Any]) -> JobRecord:
        with self._session() as session, session.begin():
            row = JobRow(id=job_id, original_name=original_name, camera_id=camera_id, options=options)
            session.add(row)
            session.flush()
            return _record(row)

    def get(self, job_id: str) -> JobRecord:
        with self._session() as session:
            return _record(self._row(session, job_id))

    def list(self, *, status: str | None = None, limit: int = 50, offset: int = 0) -> tuple[list[JobRecord], int]:
        with self._session() as session:
            query = select(JobRow)
            count = select(func.count()).select_from(JobRow)
            if status:
                query, count = query.where(JobRow.status == status), count.where(JobRow.status == status)
            rows = session.scalars(query.order_by(JobRow.created_at.desc(), JobRow.id).limit(limit).offset(offset))
            return [_record(r) for r in rows], int(session.scalar(count) or 0)

    # ---- the worker's updates (all ignored once a job has finished)

    def mark_running(self, job_id: str) -> JobRecord:
        with self._session() as session, session.begin():
            row = self._row(session, job_id)
            if row.status != "queued":
                raise JobAlreadyFinished(f"job {job_id} is {row.status}, not queued")
            row.status, row.started_at = "running", _utcnow()
            return _record(row)

    def set_progress(self, job_id: str, done: int, total: int) -> bool:
        """Store progress and return whether a cancel was requested (so the worker can stop)."""
        with self._session() as session, session.begin():
            row = self._row(session, job_id)
            if row.status == "running":
                row.frames_done, row.frames_total = done, max(total, 0)
            return bool(row.cancel_requested)

    def _finish(self, job_id: str, status: str, *, error: str | None = None,
                summary: dict[str, Any] | None = None) -> JobRecord:
        with self._session() as session, session.begin():
            row = self._row(session, job_id)
            if row.status in FINISHED:
                return _record(row)
            row.status, row.error, row.finished_at = status, error, _utcnow()
            if summary is not None:
                row.summary = summary
                row.frames_done = row.frames_total = int(summary.get("frames_processed", row.frames_done))
            return _record(row)

    def finish_ok(self, job_id: str, summary: dict[str, Any]) -> JobRecord:
        return self._finish(job_id, "succeeded", summary=summary)

    def finish_failed(self, job_id: str, error: str) -> JobRecord:
        return self._finish(job_id, "failed", error=error[:2000])

    def finish_cancelled(self, job_id: str) -> JobRecord:
        return self._finish(job_id, "cancelled", error="cancelled by a user")

    # ---- the user's request to stop

    def request_cancel(self, job_id: str) -> JobRecord:
        """A queued job is cancelled at once; a running one is flagged and stops at the next check."""
        with self._session() as session, session.begin():
            row = self._row(session, job_id)
            if row.status in FINISHED:
                raise JobAlreadyFinished(f"job {job_id} is already {row.status}")
            row.cancel_requested = True
            if row.status == "queued":
                row.status, row.error, row.finished_at = "cancelled", "cancelled by a user", _utcnow()
            return _record(row)

    # ---- restart recovery

    def recover(self) -> list[str]:
        """After a restart: a job left 'running' can never finish, so mark it failed. Returns the ids
        of jobs still 'queued', oldest first, so the caller can run them again."""
        with self._session() as session, session.begin():
            for row in session.scalars(select(JobRow).where(JobRow.status == "running")):
                row.status, row.finished_at = "failed", _utcnow()
                row.error = "the server restarted while this analysis was running"
            queued = session.scalars(select(JobRow.id).where(JobRow.status == "queued").order_by(JobRow.created_at))
            return list(queued)
