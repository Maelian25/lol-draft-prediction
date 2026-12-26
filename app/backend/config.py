"""Backend configuration, URL normalization, and production safety checks."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Literal

from app.backend.service import load_backend_env

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)

SameSiteValue = Literal["lax", "strict", "none"]
_VALID_SAMESITE: tuple[SameSiteValue, ...] = ("lax", "strict", "none")
_TRUTHY = frozenset({"1", "true", "yes"})
_FALSY = frozenset({"0", "false", "no"})


def normalize_database_url(url: str) -> str:
    """Rewrite legacy postgres:// / postgresql:// URLs to psycopg v3 dialect."""
    cleaned = url.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://") :]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://") :]
    return cleaned


def _parse_bool(raw: str | None, *, default: bool, name: str) -> bool:
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r}")


def _parse_int(raw: str | None, *, default: int, min_value: int, name: str) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    env: str = "development"
    database_url: str = "sqlite:///./data/app.db"
    cookie_name: str = "dp_session"
    cookie_secure: bool = False
    cookie_samesite: SameSiteValue = "lax"
    session_days: int = 14
    invite_code: str = ""
    trusted_proxy_hops: int = 0
    max_drafts_per_user: int = 200
    cors_origins_extra: tuple[str, ...] = ()
    allow_insecure_local_defaults: bool = False

    def __post_init__(self) -> None:
        if not self.cookie_name.strip():
            raise ValueError("AUTH_COOKIE_NAME must not be empty")
        if self.cookie_samesite not in _VALID_SAMESITE:
            raise ValueError(f"AUTH_COOKIE_SAMESITE must be one of {_VALID_SAMESITE}, got {self.cookie_samesite!r}")
        if self.session_days < 1:
            raise ValueError(f"AUTH_SESSION_DAYS must be >= 1, got {self.session_days}")
        if self.trusted_proxy_hops < 0:
            raise ValueError(f"TRUSTED_PROXY_HOPS must be >= 0, got {self.trusted_proxy_hops}")
        if self.max_drafts_per_user < 1:
            raise ValueError(f"MAX_DRAFTS_PER_USER must be >= 1, got {self.max_drafts_per_user}")


def get_settings() -> Settings:
    """Load backend settings fresh from environment on every call."""
    load_backend_env()

    env = (os.getenv("ENV") or "development").strip().lower() or "development"
    raw_db_url = (os.getenv("DATABASE_URL") or "").strip() or "sqlite:///./data/app.db"
    cookie_name = (os.getenv("AUTH_COOKIE_NAME") or "dp_session").strip() or "dp_session"
    cookie_secure = _parse_bool(os.getenv("AUTH_COOKIE_SECURE"), default=False, name="AUTH_COOKIE_SECURE")

    raw_samesite = (os.getenv("AUTH_COOKIE_SAMESITE") or "lax").strip().lower()
    if raw_samesite not in _VALID_SAMESITE:
        raise ValueError(f"AUTH_COOKIE_SAMESITE must be one of {_VALID_SAMESITE}, got {raw_samesite!r}")
    cookie_samesite: SameSiteValue = raw_samesite  # type: ignore[assignment]

    session_days = _parse_int(os.getenv("AUTH_SESSION_DAYS"), default=14, min_value=1, name="AUTH_SESSION_DAYS")
    invite_code = (os.getenv("INVITE_CODE") or "").strip()
    trusted_proxy_hops = _parse_int(
        os.getenv("TRUSTED_PROXY_HOPS"), default=0, min_value=0, name="TRUSTED_PROXY_HOPS"
    )
    max_drafts_per_user = _parse_int(
        os.getenv("MAX_DRAFTS_PER_USER"), default=200, min_value=1, name="MAX_DRAFTS_PER_USER"
    )
    cors_origins_extra = tuple(o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip())
    allow_insecure = _parse_bool(
        os.getenv("ALLOW_INSECURE_LOCAL_DEFAULTS"), default=False, name="ALLOW_INSECURE_LOCAL_DEFAULTS"
    )

    return Settings(
        env=env,
        database_url=normalize_database_url(raw_db_url),
        cookie_name=cookie_name,
        cookie_secure=cookie_secure,
        cookie_samesite=cookie_samesite,
        session_days=session_days,
        invite_code=invite_code,
        trusted_proxy_hops=trusted_proxy_hops,
        max_drafts_per_user=max_drafts_per_user,
        cors_origins_extra=cors_origins_extra,
        allow_insecure_local_defaults=allow_insecure,
    )


def validate_production_settings(settings: Settings) -> None:
    """Fail fast on insecure cookie or production database configurations."""
    if settings.cookie_samesite == "none" and not settings.cookie_secure:
        raise RuntimeError("AUTH_COOKIE_SAMESITE=none requires AUTH_COOKIE_SECURE=true")

    if settings.env.strip().lower() == "production" and not settings.allow_insecure_local_defaults:
        if not settings.cookie_secure:
            raise RuntimeError("ENV=production requires AUTH_COOKIE_SECURE=true")
        if settings.database_url.strip().lower().startswith("sqlite"):
            raise RuntimeError("ENV=production refuses SQLite DATABASE_URL unless ALLOW_INSECURE_LOCAL_DEFAULTS=1")


def allowed_origins(settings: Settings) -> list[str]:
    """Return deduplicated CORS origins preserving default order."""
    return list(dict.fromkeys((*DEFAULT_CORS_ORIGINS, *settings.cors_origins_extra)))
