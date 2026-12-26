"""Password hashing, opaque session cookies, CSRF checks, IP extraction, and rate limiting."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
import hashlib
import secrets
import threading
import time
from urllib.parse import urlsplit

from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from fastapi import Depends, HTTPException, Request, Response
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.backend.config import Settings, allowed_origins, get_settings
from app.backend.db import get_db
from app.backend.models_db import User, UserSession

_password_hasher = PasswordHasher(type=Type.ID)
_DUMMY_PASSWORD_HASH = _password_hasher.hash(secrets.token_urlsafe(32))
_LAST_SEEN_UPDATE_INTERVAL = timedelta(hours=1)
_MAX_USER_AGENT_LENGTH = 256


def _as_utc(dt: datetime) -> datetime:
    # SQLite returns naive UTC datetimes for DateTime(timezone=True) columns.
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against an Argon2id hash without raising on mismatch."""
    try:
        return _password_hasher.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def verify_dummy_password(password: str) -> None:
    """Run a constant-cost Argon2id check when a user record is absent or inactive."""
    verify_password(password, _DUMMY_PASSWORD_HASH)


def generate_session_token() -> str:
    """Generate a 256-bit URL-safe opaque session token."""
    return secrets.token_urlsafe(32)


def hash_session_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest stored in the database for a raw session token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_user_session(
    db: Session, user: User, user_agent: str | None, settings: Settings
) -> tuple[UserSession, str]:
    """Create and flush a new opaque session row without committing the transaction."""
    raw_token = generate_session_token()
    now = datetime.now(timezone.utc)
    truncated_ua = user_agent[:_MAX_USER_AGENT_LENGTH] if user_agent else None
    user_session = UserSession(
        user_id=user.id,
        token_hash=hash_session_token(raw_token),
        expires_at=now + timedelta(days=settings.session_days),
        created_at=now,
        last_seen_at=now,
        user_agent=truncated_ua,
    )
    db.add(user_session)
    db.flush()
    return user_session, raw_token


def purge_expired_sessions(db: Session) -> int:
    """Delete expired session rows without committing the transaction."""
    now = datetime.now(timezone.utc)
    result = db.execute(
        delete(UserSession)
        .where(UserSession.expires_at <= now)
        .execution_options(synchronize_session="fetch")
    )
    return int(result.rowcount or 0)


def set_session_cookie(response: Response, raw_token: str, settings: Settings) -> None:
    """Attach the opaque session cookie using configured security attributes."""
    response.set_cookie(
        key=settings.cookie_name,
        value=raw_token,
        max_age=settings.session_days * 86400,
        path="/",
        secure=settings.cookie_secure,
        httponly=True,
        samesite=settings.cookie_samesite,
    )


def clear_session_cookie(response: Response, settings: Settings) -> None:
    """Expire the session cookie using attributes matching set_session_cookie."""
    response.delete_cookie(
        key=settings.cookie_name,
        path="/",
        secure=settings.cookie_secure,
        httponly=True,
        samesite=settings.cookie_samesite,
    )


def extract_client_ip(request: Request, trusted_proxy_hops: int) -> str:
    """Resolve client IP from X-Forwarded-For only when behind trusted proxy hops."""
    socket_ip = request.client.host if request.client else "unknown"
    if trusted_proxy_hops <= 0:
        return socket_ip
    forwarded = request.headers.get("x-forwarded-for", "")
    entries = [part.strip() for part in forwarded.split(",") if part.strip()]
    if len(entries) >= trusted_proxy_hops:
        return entries[-trusted_proxy_hops]
    return socket_ip


class SlidingWindowRateLimiter:
    # shortcut: in-memory per-process limiter (single instance); move to Redis when scaling horizontally.

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str, max_requests: int, window_seconds: int) -> bool:
        """Record a hit and return True if within budget, else False."""
        now = self._clock()
        cutoff = now - window_seconds
        with self._lock:
            bucket = self._hits.get(key)
            if bucket is not None:
                while bucket and bucket[0] <= cutoff:
                    bucket.popleft()
                if not bucket:
                    del self._hits[key]
                    bucket = None
            if max_requests <= 0:
                return False
            if bucket is not None and len(bucket) >= max_requests:
                return False
            if bucket is None:
                bucket = deque()
                self._hits[key] = bucket
            bucket.append(now)
            return True

    def reset(self) -> None:
        """Clear all tracked rate-limit windows."""
        with self._lock:
            self._hits.clear()


register_limiter = SlidingWindowRateLimiter()
login_limiter = SlidingWindowRateLimiter()


def _normalize_origin(raw: str, *, allow_path: bool) -> str | None:
    cleaned = raw.strip().rstrip("/")
    if not cleaned:
        return None
    parts = urlsplit(cleaned)
    if not parts.scheme or not parts.netloc:
        return None
    if not allow_path and (parts.path or parts.query or parts.fragment):
        return None
    return f"{parts.scheme.lower()}://{parts.netloc.lower()}"


def verify_csrf_origin(request: Request) -> None:
    """Reject cross-origin state-changing requests when Origin or Referer is present."""
    origin_header = request.headers.get("origin")
    if origin_header is not None and origin_header.strip():
        candidate = _normalize_origin(origin_header, allow_path=False)
    else:
        referer_header = request.headers.get("referer")
        if referer_header is None or not referer_header.strip():
            return
        candidate = _normalize_origin(referer_header, allow_path=True)

    if candidate is None:
        raise HTTPException(status_code=403, detail="CSRF origin rejected")

    allowed = {
        norm
        for raw in allowed_origins(get_settings())
        if (norm := _normalize_origin(raw, allow_path=False)) is not None
    }
    host = request.headers.get("host", "").strip().lower() or request.url.netloc.lower()
    if host:
        allowed.add(f"http://{host}")
        allowed.add(f"https://{host}")

    if candidate not in allowed:
        raise HTTPException(status_code=403, detail="CSRF origin rejected")


def require_json_content_type(request: Request) -> None:
    """Require an application/json Content-Type media type on JSON body routes."""
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise HTTPException(status_code=415, detail="Content-Type must be application/json")


def get_current_session(
    request: Request, db: Session = Depends(get_db)
) -> tuple[User, UserSession]:
    """Authenticate the caller via session cookie and refresh stale last_seen_at."""
    settings = get_settings()
    raw_token = request.cookies.get(settings.cookie_name)
    if not raw_token:
        raise HTTPException(status_code=401, detail="Not authenticated")

    row = db.execute(
        select(UserSession, User)
        .join(User, User.id == UserSession.user_id)
        .where(UserSession.token_hash == hash_session_token(raw_token))
    ).first()
    if row is None:
        raise HTTPException(status_code=401, detail="Not authenticated")

    user_session, user = row
    now = datetime.now(timezone.utc)
    if _as_utc(user_session.expires_at) <= now or not user.is_active:
        db.delete(user_session)
        db.commit()
        raise HTTPException(status_code=401, detail="Not authenticated")

    if (now - _as_utc(user_session.last_seen_at)) > _LAST_SEEN_UPDATE_INTERVAL:
        user_session.last_seen_at = now
        db.commit()

    return user, user_session
