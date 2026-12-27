"""Tests for Argon2id password hashing, opaque sessions, CSRF, cookies, IP parsing, and rate limiting."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from http.cookies import SimpleCookie
from pathlib import Path

from fastapi import HTTPException, Response
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.requests import Request

from app.backend.config import Settings
from app.backend.db import Base, create_db_engine
from app.backend.models_db import User, UserSession
from app.backend.security import (
    SlidingWindowRateLimiter,
    clear_session_cookie,
    create_user_session,
    extract_client_ip,
    generate_session_token,
    get_current_session,
    hash_password,
    hash_session_token,
    login_limiter,
    purge_expired_sessions,
    register_limiter,
    require_json_content_type,
    set_session_cookie,
    verify_csrf_origin,
    verify_dummy_password,
    verify_password,
)


def _make_request(
    *,
    method: str = "POST",
    path: str = "/auth/login",
    scheme: str = "http",
    host: str = "testserver",
    headers: dict[str, str] | list[tuple[str, str]] | None = None,
    cookies: dict[str, str] | None = None,
    client_host: str | None = "198.51.100.10",
) -> Request:
    raw_headers: list[tuple[bytes, bytes]] = [(b"host", host.encode("latin-1"))]
    if headers:
        items = headers.items() if isinstance(headers, dict) else headers
        for key, value in items:
            raw_headers.append((key.lower().encode("latin-1"), value.encode("latin-1")))
    if cookies:
        cookie_header = "; ".join(f"{k}={v}" for k, v in cookies.items())
        raw_headers.append((b"cookie", cookie_header.encode("latin-1")))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": scheme,
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": raw_headers,
        "client": (client_host, 12345) if client_host is not None else None,
        "server": (host.split(":")[0], 80),
    }
    return Request(scope)


def _parse_set_cookie(response: Response, name: str):
    header = response.headers.get("set-cookie", "")
    jar = SimpleCookie()
    jar.load(header)
    assert name in jar
    return jar[name], header.lower()


def test_argon2id_hash_and_verify():
    password = "CorrectHorseBatteryStaple!"
    hashed = hash_password(password)

    assert hashed.startswith("$argon2id$")
    assert hashed != password
    assert verify_password(password, hashed) is True
    assert verify_password("WrongPassword123!", hashed) is False
    assert verify_password(password, "not-a-valid-hash") is False
    assert verify_dummy_password("AnyPasswordHere!") is None


def test_session_token_is_high_entropy_and_hashed_sha256():
    token_a = generate_session_token()
    token_b = generate_session_token()
    digest = hash_session_token(token_a)

    assert token_a != token_b
    assert len(token_a) >= 40
    assert len(digest) == 64
    assert all(ch in "0123456789abcdef" for ch in digest)
    assert digest != token_a
    assert digest == hash_session_token(token_a)


def test_extract_client_ip_respects_trusted_proxy_hops():
    spoofed = _make_request(
        headers={"X-Forwarded-For": "9.9.9.9, 203.0.113.5"},
        client_host="10.0.0.1",
    )
    assert extract_client_ip(spoofed, trusted_proxy_hops=0) == "10.0.0.1"
    assert extract_client_ip(spoofed, trusted_proxy_hops=1) == "203.0.113.5"

    two_hops = _make_request(
        headers={"X-Forwarded-For": "1.1.1.1, 2.2.2.2, 3.3.3.3"},
        client_host="10.0.0.2",
    )
    assert extract_client_ip(two_hops, trusted_proxy_hops=2) == "2.2.2.2"

    too_short = _make_request(
        headers={"X-Forwarded-For": "203.0.113.5"},
        client_host="10.0.0.3",
    )
    assert extract_client_ip(too_short, trusted_proxy_hops=2) == "10.0.0.3"

    empty_header = _make_request(
        headers={"X-Forwarded-For": " , , "},
        client_host="10.0.0.4",
    )
    assert extract_client_ip(empty_header, trusted_proxy_hops=1) == "10.0.0.4"

    no_client = _make_request(client_host=None)
    assert extract_client_ip(no_client, trusted_proxy_hops=0) == "unknown"

    multi_header = _make_request(
        headers=[("X-Forwarded-For", "9.9.9.9"), ("X-Forwarded-For", "203.0.113.5")],
        client_host="10.0.0.5",
    )
    assert extract_client_ip(multi_header, trusted_proxy_hops=1) == "203.0.113.5"


def test_rate_limiter_blocks_and_resets_after_window():
    now = 100.0
    limiter = SlidingWindowRateLimiter(clock=lambda: now)

    assert limiter.check("ip:1", max_requests=2, window_seconds=60) is True
    now += 10.0
    assert limiter.check("ip:1", max_requests=2, window_seconds=60) is True
    assert limiter.check("ip:1", max_requests=2, window_seconds=60) is False

    # Other keys remain isolated.
    assert limiter.check("ip:2", max_requests=2, window_seconds=60) is True

    # First hit (t=100) expires at t=160; second hit (t=110) stays active until t=170.
    now = 160.0
    assert limiter.check("ip:1", max_requests=2, window_seconds=60) is True
    assert limiter.check("ip:1", max_requests=2, window_seconds=60) is False

    # All hits expire; reset also clears active buckets.
    now = 250.0
    assert limiter.check("ip:1", max_requests=2, window_seconds=60) is True
    limiter.reset()
    assert limiter.check("ip:1", max_requests=1, window_seconds=60) is True
    assert limiter.check("ip:1", max_requests=1, window_seconds=60) is False

    assert isinstance(register_limiter, SlidingWindowRateLimiter)
    assert isinstance(login_limiter, SlidingWindowRateLimiter)


def test_rate_limiter_sweeps_expired_keys_and_bounds_memory():
    now = 0.0
    limiter = SlidingWindowRateLimiter(clock=lambda: now, max_keys=3)

    assert limiter.check("k1", max_requests=2, window_seconds=10) is True
    now = 1.0
    assert limiter.check("k2", max_requests=2, window_seconds=10) is True
    now = 2.0
    assert limiter.check("k3", max_requests=2, window_seconds=10) is True
    assert len(limiter._hits) == 3

    # Adding active key k4 while all 3 keys are active evicts oldest (k1).
    now = 3.0
    assert limiter.check("k4", max_requests=2, window_seconds=10) is True
    assert len(limiter._hits) == 3
    assert "k1" not in limiter._hits
    assert set(limiter._hits) == {"k2", "k3", "k4"}

    # After k2 expires (t=11), adding k5 sweeps expired keys rather than evicting k3/k4.
    now = 11.5
    assert limiter.check("k5", max_requests=2, window_seconds=10) is True
    assert len(limiter._hits) == 3
    assert set(limiter._hits) == {"k3", "k4", "k5"}

    # Spray of unique active keys never exceeds max_keys.
    for i in range(50):
        assert limiter.check(f"spray:{i}", max_requests=1, window_seconds=10) is True
        assert len(limiter._hits) <= 3


def test_csrf_origin_allows_matching_and_rejects_foreign(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CORS_ORIGINS", "https://app.example.com/")
    monkeypatch.setenv("AUTH_COOKIE_SECURE", "false")

    # Listed CORS origin (case- and trailing-slash-insensitive)
    verify_csrf_origin(_make_request(headers={"Origin": "HTTP://LOCALHOST:5173/"}))
    verify_csrf_origin(_make_request(headers={"Origin": "https://app.example.com"}))

    # Same-host Origin: https always allowed; http allowed only when scheme is http and cookie_secure is False
    verify_csrf_origin(
        _make_request(scheme="http", host="draft.local:8000", headers={"Origin": "https://draft.local:8000"})
    )
    verify_csrf_origin(
        _make_request(scheme="http", host="draft.local:8000", headers={"Origin": "http://draft.local:8000"})
    )
    # Default port normalization (:443 and :80) including IPv6 brackets
    verify_csrf_origin(
        _make_request(scheme="https", host="app.example.com:443", headers={"Origin": "https://app.example.com"})
    )
    verify_csrf_origin(_make_request(scheme="http", host="draft.local:80", headers={"Origin": "http://draft.local"}))
    verify_csrf_origin(_make_request(scheme="https", host="[::1]:443", headers={"Origin": "https://[::1]"}))

    # Absent Origin and Referer (non-browser API client)
    verify_csrf_origin(_make_request())

    # Foreign, null, extra path, malformed IPv6, non-http scheme, and userinfo Origins
    for bad_origin in (
        "https://evil.example",
        "null",
        "https://app.example.com/path",
        "http://[::1",
        "https://app.example.com:badport",
        "ftp://app.example.com",
        "https://user:pass@app.example.com",
        "https://@app.example.com",
        "   ",
    ):
        with pytest.raises(HTTPException) as exc_info:
            verify_csrf_origin(_make_request(headers={"Origin": bad_origin}))
        assert exc_info.value.status_code == 403
        assert exc_info.value.detail == "CSRF origin rejected"

    # Duplicate Origin and duplicate Referer headers are rejected
    for dup_headers in (
        [("Origin", "https://app.example.com"), ("Origin", "https://evil.example")],
        [("Referer", "https://app.example.com/a"), ("Referer", "https://app.example.com/b")],
    ):
        with pytest.raises(HTTPException) as exc_info:
            verify_csrf_origin(_make_request(headers=dup_headers))
        assert exc_info.value.status_code == 403

    # HTTP downgrade rejected when scheme is https or cookie_secure is True
    with pytest.raises(HTTPException) as exc_info:
        verify_csrf_origin(_make_request(scheme="https", host="draft.local", headers={"Origin": "http://draft.local"}))
    assert exc_info.value.status_code == 403

    monkeypatch.setenv("AUTH_COOKIE_SECURE", "true")
    with pytest.raises(HTTPException) as exc_info:
        verify_csrf_origin(_make_request(scheme="http", host="draft.local", headers={"Origin": "http://draft.local"}))
    assert exc_info.value.status_code == 403
    verify_csrf_origin(_make_request(scheme="http", host="draft.local", headers={"Origin": "https://draft.local"}))

    # Referer fallback: allow matching, reject foreign and malformed
    verify_csrf_origin(_make_request(headers={"Referer": "https://app.example.com/draft?tab=1"}))
    for bad_referer in ("https://evil.example/page", "not-a-url", "http://[::1/page"):
        with pytest.raises(HTTPException) as exc_info:
            verify_csrf_origin(_make_request(headers={"Referer": bad_referer}))
        assert exc_info.value.status_code == 403


def test_require_json_content_type():
    require_json_content_type(_make_request(headers={"Content-Type": "application/json"}))
    require_json_content_type(_make_request(headers={"Content-Type": "application/json; charset=utf-8"}))
    require_json_content_type(_make_request(headers={"Content-Type": "Application/JSON ; charset=UTF-8"}))

    for bad_ct in (None, "text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
        headers = {"Content-Type": bad_ct} if bad_ct is not None else None
        with pytest.raises(HTTPException) as exc_info:
            require_json_content_type(_make_request(headers=headers))
        assert exc_info.value.status_code == 415
        assert exc_info.value.detail == "Content-Type must be application/json"


def test_cookie_attributes_dev_vs_prod():
    dev_settings = Settings(
        env="development",
        cookie_name="dp_session",
        cookie_secure=False,
        cookie_samesite="lax",
        session_days=14,
    )
    dev_resp = Response()
    set_session_cookie(dev_resp, "raw-token-dev", dev_settings)
    morsel, header = _parse_set_cookie(dev_resp, "dp_session")
    assert morsel.value == "raw-token-dev"
    assert morsel["path"] == "/"
    assert morsel["max-age"] == str(14 * 86400)
    assert morsel["samesite"].lower() == "lax"
    assert "httponly" in header
    assert "secure" not in header

    prod_settings = Settings(
        env="production",
        cookie_name="dp_prod",
        cookie_secure=True,
        cookie_samesite="none",
        session_days=7,
    )
    prod_resp = Response()
    set_session_cookie(prod_resp, "raw-token-prod", prod_settings)
    morsel, header = _parse_set_cookie(prod_resp, "dp_prod")
    assert morsel.value == "raw-token-prod"
    assert morsel["path"] == "/"
    assert morsel["max-age"] == str(7 * 86400)
    assert morsel["samesite"].lower() == "none"
    assert "httponly" in header
    assert "secure" in header

    clear_resp = Response()
    clear_session_cookie(clear_resp, prod_settings)
    morsel, header = _parse_set_cookie(clear_resp, "dp_prod")
    assert morsel.value == ""
    assert morsel["path"] == "/"
    assert morsel["samesite"].lower() == "none"
    assert "httponly" in header
    assert "secure" in header


def _make_sqlite_session(tmp_path: Path) -> Session:
    engine = create_db_engine(f"sqlite:///{tmp_path / 'security.db'}")
    Base.metadata.create_all(engine)
    return Session(engine)


def _create_user(
    db: Session,
    *,
    email: str = "player@example.com",
    username: str = "PlayerOne",
    is_active: bool = True,
) -> User:
    user = User(
        email=email,
        username=username,
        username_lower=username.lower(),
        password_hash=hash_password("ValidPassphrase!123"),
        is_active=is_active,
    )
    db.add(user)
    db.commit()
    return user


def test_create_and_purge_sessions_do_not_commit(tmp_path: Path):
    db = _make_sqlite_session(tmp_path)
    try:
        user = _create_user(db)
        settings = Settings(session_days=10)
        long_ua = "x" * 400

        session, raw_token = create_user_session(db, user, long_ua, settings)
        assert session.token_hash == hash_session_token(raw_token)
        assert session.token_hash != raw_token
        assert session.user_agent is not None and len(session.user_agent) == 256
        assert (session.expires_at - datetime.now(timezone.utc)).days in (9, 10)

        # Not committed: rollback must undo insert.
        db.rollback()
        assert db.scalars(select(UserSession)).all() == []

        # Create one expired and one active session, commit them, then purge without commit.
        expired, _ = create_user_session(db, user, None, settings)
        expired.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        active, _ = create_user_session(db, user, "browser", settings)
        db.commit()

        deleted = purge_expired_sessions(db)
        assert deleted == 1
        db.rollback()
        remaining = db.scalars(select(UserSession)).all()
        assert {row.id for row in remaining} == {expired.id, active.id}

        assert purge_expired_sessions(db) == 1
        db.commit()
        assert [row.id for row in db.scalars(select(UserSession)).all()] == [active.id]
    finally:
        db.close()


def test_get_current_session_auth_expiry_inactive_and_last_seen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AUTH_COOKIE_NAME", "dp_session")
    db = _make_sqlite_session(tmp_path)
    try:
        settings = Settings(cookie_name="dp_session", session_days=14)
        user = _create_user(db)

        # Missing cookie -> 401
        with pytest.raises(HTTPException) as exc_info:
            get_current_session(_make_request(), db=db)
        assert exc_info.value.status_code == 401
        assert exc_info.value.detail == "Not authenticated"

        # Unknown token -> 401
        with pytest.raises(HTTPException) as exc_info:
            get_current_session(_make_request(cookies={"dp_session": "nonexistent"}), db=db)
        assert exc_info.value.status_code == 401

        # Valid recent session -> returns (user, session), does not bump last_seen_at
        user_session, raw_token = create_user_session(db, user, "pytest", settings)
        recent_seen = datetime.now(timezone.utc) - timedelta(minutes=10)
        user_session.last_seen_at = recent_seen
        db.commit()
        db.refresh(user_session)
        stored_seen = user_session.last_seen_at

        found_user, found_session = get_current_session(_make_request(cookies={"dp_session": raw_token}), db=db)
        assert found_user.id == user.id
        assert found_session.id == user_session.id
        assert found_session.last_seen_at == stored_seen

        # Stale last_seen_at (> 1h) -> updated and committed
        old_seen = datetime.now(timezone.utc) - timedelta(hours=2)
        user_session.last_seen_at = old_seen
        db.commit()
        db.refresh(user_session)
        assert user_session.last_seen_at.tzinfo is None  # Confirms naive SQLite datetime handling.

        before = datetime.now(timezone.utc)
        _, updated_session = get_current_session(_make_request(cookies={"dp_session": raw_token}), db=db)
        updated_seen = updated_session.last_seen_at
        if updated_seen.tzinfo is None:
            updated_seen = updated_seen.replace(tzinfo=timezone.utc)
        assert updated_seen >= before

        # Expired session -> row deleted & 401
        user_session.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()
        db.refresh(user_session)
        with pytest.raises(HTTPException) as exc_info:
            get_current_session(_make_request(cookies={"dp_session": raw_token}), db=db)
        assert exc_info.value.status_code == 401
        assert db.get(UserSession, user_session.id) is None

        # Inactive user -> row deleted & 401
        inactive_user = _create_user(db, email="inactive@example.com", username="InactiveOne", is_active=False)
        inactive_session, inactive_token = create_user_session(db, inactive_user, "pytest", settings)
        db.commit()
        with pytest.raises(HTTPException) as exc_info:
            get_current_session(_make_request(cookies={"dp_session": inactive_token}), db=db)
        assert exc_info.value.status_code == 401
        assert db.get(UserSession, inactive_session.id) is None
    finally:
        db.close()
