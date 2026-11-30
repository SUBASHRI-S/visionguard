"""Settings come from environment variables, are validated once at start-up, and never hardcoded.

VG_DB_URL            database URL (default: sqlite:///outputs/visionguard.db)
VG_EVIDENCE_ROOT     the only folder evidence pictures may be served from (default: outputs)
VG_API_KEY           if set, every /api request must send it in the X-API-Key header (min. 16 characters)
VG_CORS_ORIGINS      comma-separated browser origins allowed to call the API (default: the Vite dev server)

Video analysis (upload a video, get incidents) is switched on only when VG_WEIGHTS is set:
VG_WEIGHTS           path to the detector weights (best.pt). Unset = the API only serves stored incidents
VG_IMGSZ             inference size, must match training (default: 960)
VG_CONF              detection confidence threshold (default: 0.35)
VG_DEVICE            "cpu" or a CUDA device such as "0" (default: cpu)
VG_SAFETY_CONFIG     yaml with the safety settings (default: experiments/safety/chosen.yaml)
VG_UPLOAD_ROOT       where uploaded videos wait to be analysed (default: outputs/uploads)
VG_MAX_UPLOAD_MB     largest accepted upload (default: 200)
VG_MAX_VIDEO_SECONDS longest accepted video (default: 600)
VG_KEEP_UPLOADS      "true" keeps the uploaded source video after analysis (default: delete it)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping


class SettingsError(ValueError):
    """Raised when a setting is missing or unsafe."""


@dataclass(frozen=True)
class Settings:
    db_url: str = "sqlite:///outputs/visionguard.db"
    evidence_root: Path = Path("outputs")
    api_key: str | None = None
    cors_origins: tuple[str, ...] = field(default=("http://localhost:5173", "http://127.0.0.1:5173"))
    weights: Path | None = None
    person_weights: str | None = "yolo11s.pt"  # general person model: a file or an official name; None = trained model only
    imgsz: int = 960
    conf: float = 0.35
    device: str = "cpu"
    safety_config: Path = Path("experiments/safety/chosen.yaml")
    upload_root: Path = Path("outputs/uploads")
    max_upload_mb: int = 200
    max_video_seconds: float = 600.0
    keep_uploads: bool = False

    @property
    def analysis_enabled(self) -> bool:
        return self.weights is not None

    def __post_init__(self) -> None:
        if not self.db_url.strip():
            raise SettingsError("VG_DB_URL must not be empty")
        if self.api_key is not None and len(self.api_key) < 16:
            raise SettingsError("VG_API_KEY must be at least 16 characters (or leave it unset to disable the check)")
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
        env = os.environ if env is None else env
        kwargs: dict = {}
        if env.get("VG_DB_URL"):
            kwargs["db_url"] = env["VG_DB_URL"]
        if env.get("VG_EVIDENCE_ROOT"):
            kwargs["evidence_root"] = Path(env["VG_EVIDENCE_ROOT"])
        if env.get("VG_API_KEY"):
            kwargs["api_key"] = env["VG_API_KEY"]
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
        return cls(**kwargs)
