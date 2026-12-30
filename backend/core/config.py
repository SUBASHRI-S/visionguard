"""Settings come from environment variables, are validated once at start-up, and never hardcoded.

VG_DB_URL            database URL (default: sqlite:///outputs/visionguard.db)
VG_EVIDENCE_ROOT     the only folder evidence pictures may be served from (default: outputs)
VG_CORS_ORIGINS      comma-separated browser origins allowed to call the API (default: the Vite dev server)

Login (POST /api/v1/auth/token issues a short-lived bearer token; every other /api request then
needs "Authorization: Bearer <token>"). Leaving VG_JWT_SECRET unset disables the check entirely
(dev only -- the same opt-in behaviour the old shared API key had):
VG_ADMIN_USERNAME    the one admin account's username (default: admin)
VG_ADMIN_PASSWORD_HASH  output of `python -m scripts.hash_password`; required together with VG_JWT_SECRET
VG_JWT_SECRET        signs issued tokens; required together with VG_ADMIN_PASSWORD_HASH (min. 32 characters)
VG_JWT_EXPIRES_MINUTES  how long an issued token is valid for (default: 30)
VG_LOGIN_RATE_LIMIT     failed-or-not login attempts allowed per IP per window (default: 5)
VG_LOGIN_RATE_LIMIT_WINDOW_SECONDS  the window that limit applies over (default: 60)

Video analysis (upload a video, get incidents) is switched on only when VG_WEIGHTS is set:
VG_WEIGHTS           path to the detector weights (best.pt). Unset = the API only serves stored incidents
VG_IMGSZ             inference size, must match training (default: 960)
VG_CONF              detection confidence threshold (default: 0.35)
VG_DEVICE            "cpu" or a CUDA device such as "0" (default: cpu)
VG_SAFETY_CONFIG     yaml with the safety settings (default: experiments/safety/chosen.yaml)
VG_UPLOAD_ROOT       where uploaded videos wait to be analysed (default: outputs/uploads)
VG_MAX_UPLOAD_MB     largest accepted upload (default: 200)
VG_MAX_VIDEO_SECONDS longest accepted video (default: 600)
VG_MAX_LIVE_SECONDS  maximum duration for a live camera stream (default: 300)
VG_MAX_LIVE_SESSIONS maximum concurrent live camera sessions (default: 1)
VG_KEEP_UPLOADS      "true" keeps the uploaded source video after analysis (default: delete it)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from dotenv import find_dotenv, load_dotenv


class SettingsError(ValueError):
    """Raised when a setting is missing or unsafe."""


@dataclass(frozen=True)
class Settings:
    db_url: str = "sqlite:///outputs/visionguard.db"
    evidence_root: Path = Path("outputs")
    admin_username: str = "admin"
    admin_password_hash: str | None = None
    jwt_secret: str | None = None
    jwt_expires_minutes: int = 30
    login_rate_limit: int = 5
    login_rate_limit_window_seconds: float = 60.0
    cors_origins: tuple[str, ...] = field(default=("http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8081", "http://127.0.0.1:8081"))
    weights: Path | None = None
    person_weights: str | None = "yolo11s.pt"  # general person model: a file or an official name; None = trained model only
    imgsz: int = 960
    conf: float = 0.35
    device: str = "cpu"
    safety_config: Path = Path("experiments/safety/chosen.yaml")
    upload_root: Path = Path("outputs/uploads")
    max_upload_mb: int = 200
    max_video_seconds: float = 600.0
    max_live_seconds: int = 300
    max_live_sessions: int = 1
    keep_uploads: bool = False

    @property
    def analysis_enabled(self) -> bool:
        return self.weights is not None

    @property
    def auth_enabled(self) -> bool:
        return self.jwt_secret is not None

    def __post_init__(self) -> None:
        if not self.db_url.strip():
            raise SettingsError("VG_DB_URL must not be empty")
        if not self.admin_username.strip():
            raise SettingsError("VG_ADMIN_USERNAME must not be empty")
        if (self.admin_password_hash is None) != (self.jwt_secret is None):
            raise SettingsError(
                "VG_ADMIN_PASSWORD_HASH and VG_JWT_SECRET must be set together, or both left unset to disable login")
        if self.jwt_secret is not None and len(self.jwt_secret) < 32:
            raise SettingsError("VG_JWT_SECRET must be at least 32 characters (or leave it unset to disable login)")
        if not 1 <= self.jwt_expires_minutes <= 1440:
            raise SettingsError("VG_JWT_EXPIRES_MINUTES must be between 1 and 1440")
        if self.login_rate_limit < 1:
            raise SettingsError("VG_LOGIN_RATE_LIMIT must be at least 1")
        if self.login_rate_limit_window_seconds <= 0:
            raise SettingsError("VG_LOGIN_RATE_LIMIT_WINDOW_SECONDS must be greater than 0")
        for origin in self.cors_origins:
            if origin == "*" or not origin.startswith(("http://", "https://")):
                raise SettingsError(f"CORS origin {origin!r} must be a full http(s) address; '*' is not allowed")
        if not 32 <= self.imgsz <= 4096:
            raise SettingsError("VG_IMGSZ must be between 32 and 4096")
        if not 0.0 < self.conf < 1.0:
            raise SettingsError("VG_CONF must be between 0 and 1 (exclusive)")
        if self.person_weights is not None:
            from pipeline.detector import is_person_model_ref

            if not is_person_model_ref(self.person_weights):
                raise SettingsError(
                    "VG_PERSON_WEIGHTS must be an existing file or an official model name such as yolo11s.pt")
        if not self.device.strip():
            raise SettingsError("VG_DEVICE must not be empty")
        if not 1 <= self.max_upload_mb <= 5000:
            raise SettingsError("VG_MAX_UPLOAD_MB must be between 1 and 5000")
        if not 1 <= self.max_video_seconds <= 7200:
            raise SettingsError("VG_MAX_VIDEO_SECONDS must be between 1 and 7200")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        if env is None:
            # Only for the real process environment, never for a test's explicit dict: load_dotenv
            # fills in os.environ from a .env file. find_dotenv(usecwd=True) is required -- plain
            # load_dotenv() searches upward from the *calling source file's own location*
            # (backend/core/), not from the directory the app is actually run from, and so would
            # silently miss a .env sitting next to it in the repo root. override=False (the
            # default) means a real deployment's own environment variables still win over it.
            load_dotenv(find_dotenv(usecwd=True))
            env = os.environ
        kwargs: dict = {}
        if env.get("VG_DB_URL"):
            kwargs["db_url"] = env["VG_DB_URL"]
        if env.get("VG_EVIDENCE_ROOT"):
            kwargs["evidence_root"] = Path(env["VG_EVIDENCE_ROOT"])
        if env.get("VG_ADMIN_USERNAME"):
            kwargs["admin_username"] = env["VG_ADMIN_USERNAME"]
        if env.get("VG_ADMIN_PASSWORD_HASH"):
            kwargs["admin_password_hash"] = env["VG_ADMIN_PASSWORD_HASH"]
        if env.get("VG_JWT_SECRET"):
            kwargs["jwt_secret"] = env["VG_JWT_SECRET"]
        if env.get("VG_JWT_EXPIRES_MINUTES"):
            try:
                kwargs["jwt_expires_minutes"] = int(env["VG_JWT_EXPIRES_MINUTES"])
            except ValueError:
                raise SettingsError(f"VG_JWT_EXPIRES_MINUTES must be a whole number, got {env['VG_JWT_EXPIRES_MINUTES']!r}") from None
        if env.get("VG_LOGIN_RATE_LIMIT"):
            try:
                kwargs["login_rate_limit"] = int(env["VG_LOGIN_RATE_LIMIT"])
            except ValueError:
                raise SettingsError(f"VG_LOGIN_RATE_LIMIT must be a whole number, got {env['VG_LOGIN_RATE_LIMIT']!r}") from None
        if env.get("VG_LOGIN_RATE_LIMIT_WINDOW_SECONDS"):
            try:
                kwargs["login_rate_limit_window_seconds"] = float(env["VG_LOGIN_RATE_LIMIT_WINDOW_SECONDS"])
            except ValueError:
                raise SettingsError(
                    "VG_LOGIN_RATE_LIMIT_WINDOW_SECONDS must be a number, "
                    f"got {env['VG_LOGIN_RATE_LIMIT_WINDOW_SECONDS']!r}") from None
        if env.get("VG_CORS_ORIGINS"):
            kwargs["cors_origins"] = tuple(o.strip() for o in env["VG_CORS_ORIGINS"].split(",") if o.strip())
        text = {"VG_WEIGHTS": ("weights", Path), "VG_SAFETY_CONFIG": ("safety_config", Path),
                "VG_UPLOAD_ROOT": ("upload_root", Path), "VG_DEVICE": ("device", str)}
        numbers = {"VG_IMGSZ": ("imgsz", int), "VG_CONF": ("conf", float), "VG_MAX_UPLOAD_MB": ("max_upload_mb", int),
                   "VG_MAX_VIDEO_SECONDS": ("max_video_seconds", float)}
        if env.get("VG_PERSON_WEIGHTS", "").strip().lower() not in {"", "off", "none", "same"}:
            kwargs["person_weights"] = env["VG_PERSON_WEIGHTS"]
        for name, (key, kind) in text.items():
            if env.get(name):
                kwargs[key] = kind(env[name])
        for name, (key, kind) in numbers.items():
            if env.get(name):
                try:
                    kwargs[key] = kind(env[name])
                except ValueError:
                    raise SettingsError(f"{name} must be a number, got {env[name]!r}") from None
        if env.get("VG_PERSON_WEIGHTS", "").strip().lower() in {"off", "none", "same"}:
            kwargs["person_weights"] = None  # use only the trained model's own people
        if env.get("VG_KEEP_UPLOADS"):
            value = env["VG_KEEP_UPLOADS"].strip().lower()
            if value not in {"true", "false", "1", "0"}:
                raise SettingsError("VG_KEEP_UPLOADS must be true or false")
            kwargs["keep_uploads"] = value in {"true", "1"}
        if env.get("VG_MAX_LIVE_SECONDS"):
            try:
                kwargs["max_live_seconds"] = int(env["VG_MAX_LIVE_SECONDS"])
            except ValueError:
                raise SettingsError(f"VG_MAX_LIVE_SECONDS must be a number, got {env['VG_MAX_LIVE_SECONDS']!r}") from None
        if env.get("VG_MAX_LIVE_SESSIONS"):
            try:
                kwargs["max_live_sessions"] = int(env["VG_MAX_LIVE_SESSIONS"])
            except ValueError:
                raise SettingsError(f"VG_MAX_LIVE_SESSIONS must be a number, got {env['VG_MAX_LIVE_SESSIONS']!r}") from None
        return cls(**kwargs)
