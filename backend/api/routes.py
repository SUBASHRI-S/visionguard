from __future__ import annotations

import hmac
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import __version__
from backend.api.analyses import router as analyses_router
from backend.api.cameras import router as cameras_router, ws_router as cameras_ws_router
from backend.api.schemas import (Health, IncidentDetail, IncidentPage, Status, StatusUpdate, detail_from,
                                 summary_from)
from backend.core.auth import AuthError, decode_jwt, encode_jwt, verify_password
from backend.core.config import Settings
from backend.core.ratelimit import RateLimiter
from incidents.store import IncidentNotFound, IncidentStore, InvalidStatusChange

EVIDENCE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


def get_store(request: Request) -> IncidentStore:
    return request.app.state.store


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_login_limiter(request: Request) -> RateLimiter:
    return request.app.state.login_limiter


def _client_key(request: Request) -> str:
    # request.client can be None for some test clients / ASGI transports; a single shared bucket
    # in that case is still better than crashing, and real deployments behind uvicorn always have it.
    return request.client.host if request.client is not None else "unknown"


def require_auth(request: Request, authorization: Annotated[str | None, Header()] = None) -> None:
    settings: Settings = request.app.state.settings
    if not settings.auth_enabled:
        return
    if authorization is None or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    token = authorization.removeprefix("Bearer ").strip()
    try:
        decode_jwt(token, secret=settings.jwt_secret)  # type: ignore[arg-type]
    except AuthError:
        raise HTTPException(status_code=401, detail="missing or invalid bearer token") from None


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


auth_router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


@auth_router.post("/token", response_model=TokenResponse)
def login(body: LoginRequest, request: Request, settings: Annotated[Settings, Depends(get_settings)],
          limiter: Annotated[RateLimiter, Depends(get_login_limiter)]) -> TokenResponse:
    if not settings.auth_enabled:
        raise HTTPException(status_code=503, detail="login is not configured on this server")
    key = _client_key(request)
    retry_after = limiter.check(key)
    if retry_after is not None:
        # Checked (and rejected) before touching the password at all: a request that doesn't even
        # get to try a password can't be used to narrow down anything about it, and it costs the
        # server nothing beyond a dict lookup.
        raise HTTPException(status_code=429, detail="too many login attempts, try again later",
                            headers={"Retry-After": str(int(retry_after) + 1)})
    valid_username = hmac.compare_digest(body.username.encode(), settings.admin_username.encode())
    valid_password = verify_password(body.password, settings.admin_password_hash)  # type: ignore[arg-type]
    if not (valid_username and valid_password):
        raise HTTPException(status_code=401, detail="wrong username or password")
    limiter.reset(key)  # a correct password shouldn't cost a legitimate user their remaining tries
    expires_in = settings.jwt_expires_minutes * 60
    token = encode_jwt({"sub": settings.admin_username}, secret=settings.jwt_secret,  # type: ignore[arg-type]
                       expires_in_seconds=expires_in)
    return TokenResponse(access_token=token, expires_in=expires_in)


public = APIRouter()
public.include_router(auth_router)  # logging in must not itself require a token
api = APIRouter(prefix="/api/v1", dependencies=[Depends(require_auth)])
api.include_router(analyses_router)  # same prefix and the same auth check as every other endpoint
api.include_router(cameras_router)  # same, for the camera/zone/rule registry

# Live-camera WebSocket does its own query-param JWT auth (?token=) since browsers
# can't set custom headers on a WebSocket, so it is mounted without require_auth.
ws = APIRouter(prefix="/api/v1")
ws.include_router(cameras_ws_router)


def _utc(value: datetime | None) -> datetime | None:
    return value.replace(tzinfo=timezone.utc) if value is not None and value.tzinfo is None else value


@public.get("/health", response_model=Health)
def health(store: Annotated[IncidentStore, Depends(get_store)]) -> Health:
    try:
        store.list_incidents(limit=1)
    except Exception as exc:  # the database is the only dependency; say so plainly
        raise HTTPException(status_code=503, detail="database unavailable") from exc
    return Health(status="ok", version=__version__, database="ok")


@api.get("/incidents", response_model=IncidentPage)
def list_incidents(
    store: Annotated[IncidentStore, Depends(get_store)],
    camera_id: str | None = None,
    rule_id: str | None = None,
    status: Status | None = None,
    active: bool | None = None,
    run_id: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> IncidentPage:
    items, total = store.list_incidents(camera_id=camera_id, rule_id=rule_id, status=status, active=active,
                                        run_id=run_id, since=_utc(since), until=_utc(until), limit=limit, offset=offset)
    return IncidentPage(items=[summary_from(i) for i in items], total=total, limit=limit, offset=offset)


@api.get("/incidents/{incident_id}", response_model=IncidentDetail)
def get_incident(incident_id: int, store: Annotated[IncidentStore, Depends(get_store)]) -> IncidentDetail:
    try:
        return detail_from(store.get(incident_id))
    except IncidentNotFound:
        raise HTTPException(status_code=404, detail="incident not found") from None


@api.patch("/incidents/{incident_id}", response_model=IncidentDetail)
def update_incident(incident_id: int, body: StatusUpdate,
                    store: Annotated[IncidentStore, Depends(get_store)]) -> IncidentDetail:
    try:
        return detail_from(store.set_status(incident_id, body.status, actor=body.actor, note=body.note))
    except IncidentNotFound:
        raise HTTPException(status_code=404, detail="incident not found") from None
    except InvalidStatusChange as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


@api.get("/incidents/{incident_id}/evidence/{kind}")
def get_evidence(incident_id: int, kind: str, store: Annotated[IncidentStore, Depends(get_store)],
                 settings: Annotated[Settings, Depends(get_settings)]) -> FileResponse:
    try:
        record = store.get(incident_id)
    except IncidentNotFound:
        raise HTTPException(status_code=404, detail="incident not found") from None
    match = next((e for e in record.evidence if e["kind"] == kind), None)
    not_found = HTTPException(status_code=404, detail="evidence not found")
    if match is None:
        raise not_found
    path = Path(match["path"])
    try:
        resolved = path.resolve(strict=True)
        root = settings.evidence_root.resolve()
    except (OSError, RuntimeError):
        raise not_found from None
    # only serve files that really are inside the evidence folder, and only pictures
    if not resolved.is_relative_to(root) or not resolved.is_file() or resolved.suffix.lower() not in EVIDENCE_TYPES:
        raise not_found
    return FileResponse(resolved, media_type=EVIDENCE_TYPES[resolved.suffix.lower()])


@api.get("/stats")
def stats(store: Annotated[IncidentStore, Depends(get_store)], days: Annotated[int, Query(ge=1, le=366)] = 14) -> dict:
    return store.stats(days=days)
