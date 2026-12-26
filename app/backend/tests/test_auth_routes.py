"""Integration tests for /auth/* endpoints and FastAPI security wiring."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from http.cookies import SimpleCookie
from pathlib import Path

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import delete, select

from app.backend import db
from app.backend.app import fastapi_app
from app.backend.db import configure_database, get_session_factory
from app.backend.models_db import SavedDraft, User, UserPreferences, UserSession
from app.backend.security import login_limiter, register_limiter

REPO_ROOT = Path(__file__).resolve().parents[3]


def _alembic_config(database_url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    return cfg


def _extract_set_cookie(response, name: str = "dp_session") -> tuple[str, str]:
    header = response.headers.get("set-cookie", "")
    jar = SimpleCookie()
    jar.load(header)
    assert name in jar, f"Expected cookie {name!r} in Set-Cookie header: {header!r}"
    return jar[name].value, header.lower()


@pytest.fixture()
def auth_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated migrated SQLite DB and reset rate limiters; restores module state on teardown."""
    db_url = f"sqlite:///{tmp_path / 'auth_routes.db'}"
    monkeypatch.setenv("ENV", "development")
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("AUTH_COOKIE_NAME", "dp_session")
    monkeypatch.setenv("AUTH_COOKIE_SECURE", "false")
    monkeypatch.setenv("AUTH_COOKIE_SAMESITE", "lax")
    monkeypatch.setenv("AUTH_SESSION_DAYS", "14")
    monkeypatch.delenv("INVITE_CODE", raising=False)
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    monkeypatch.delenv("ALLOW_INSECURE_LOCAL_DEFAULTS", raising=False)

    command.upgrade(_alembic_config(db_url), "head")
    engine = configure_database(db_url)
    register_limiter.reset()
    login_limiter.reset()

    clients: list[TestClient] = []

    def make_client() -> TestClient:
        client = TestClient(fastapi_app)
        clients.append(client)
        return client

    try:
        yield make_client
    finally:
        for client in clients:
            client.close()
        engine.dispose()
        db._engine = None
        db.SessionLocal = None
        register_limiter.reset()
        login_limiter.reset()


def test_auth_config_open_vs_invite(auth_env, monkeypatch: pytest.MonkeyPatch):
    client = auth_env()

    resp_open = client.get("/auth/config")
    assert resp_open.status_code == 200
    assert resp_open.json() == {"registration_mode": "open"}

    secret_code = "SUPER-SECRET-INVITE-999"
    monkeypatch.setenv("INVITE_CODE", secret_code)
    resp_invite = client.get("/auth/config")
    assert resp_invite.status_code == 200
    assert resp_invite.json() == {"registration_mode": "invite"}
    assert secret_code not in resp_invite.text


def test_register_login_me_logout_lifecycle(auth_env):
    client = auth_env()

    reg = client.post(
        "/auth/register",
        json={
            "email": "Alice@Example.com",
            "username": "  Alice_01  ",
            "password": "ValidPassword!123",
        },
    )
    assert reg.status_code == 201
    token_1, raw_cookie_header = _extract_set_cookie(reg)
    assert token_1
    assert "httponly" in raw_cookie_header
    assert "samesite=lax" in raw_cookie_header
    assert "path=/" in raw_cookie_header

    reg_body = reg.json()
    assert "password" not in reg.text.lower()
    assert "password_hash" not in reg.text.lower()
    assert reg_body["user"]["email"] == "alice@example.com"
    assert reg_body["user"]["username"] == "Alice_01"
    assert reg_body["user"]["id"]
    assert reg_body["user"]["created_at"]
    assert reg_body["user"]["last_login_at"] is None
    assert reg_body["preferences"]["lang"] == "fr"
    assert reg_body["preferences"]["theme"] == "dark"
    assert reg_body["preferences"]["selected_model_id"] == 4
    assert reg_body["preferences"]["updated_at"]

    # Authenticated /auth/me works and serializes SQLite timestamps as explicit UTC
    me = client.get("/auth/me")
    assert me.status_code == 200
    me_body = me.json()
    assert me_body["user"]["id"] == reg_body["user"]["id"]
    assert me_body["user"]["created_at"].endswith(("Z", "+00:00"))
    assert me_body["preferences"]["updated_at"].endswith(("Z", "+00:00"))
    assert "password" not in me.text.lower()

    # If preferences row is missing, /auth/me cleanly recreates defaults
    with get_session_factory()() as session:
        session.execute(delete(UserPreferences).where(UserPreferences.user_id == reg_body["user"]["id"]))
        session.commit()
    me_recreated = client.get("/auth/me")
    assert me_recreated.status_code == 200
    assert me_recreated.json()["preferences"]["selected_model_id"] == 4

    # Logout revokes session server-side and clears cookie
    logout = client.post("/auth/logout")
    assert logout.status_code == 204
    assert client.get("/auth/me").status_code == 401

    # Replaying revoked token on a fresh client also returns 401
    replay_client = auth_env()
    replay_client.cookies.set("dp_session", token_1)
    assert replay_client.get("/auth/me").status_code == 401

    # Login with mixed-case email + surrounding whitespace
    login_email = client.post(
        "/auth/login",
        json={"identifier": "  ALICE@EXAMPLE.com  ", "password": "ValidPassword!123"},
    )
    assert login_email.status_code == 200
    token_2, _ = _extract_set_cookie(login_email)
    assert token_2 != token_1
    assert login_email.json()["user"]["last_login_at"] is not None
    assert login_email.json()["user"]["last_login_at"].endswith(("Z", "+00:00"))
    assert "password" not in login_email.text.lower()
    me_after_login = client.get("/auth/me")
    assert me_after_login.status_code == 200
    assert me_after_login.json()["user"]["last_login_at"].endswith(("Z", "+00:00"))

    # Login with username (case-insensitive)
    user_client = auth_env()
    login_username = user_client.post(
        "/auth/login",
        json={"identifier": "  alice_01  ", "password": "ValidPassword!123"},
    )
    assert login_username.status_code == 200
    assert login_username.json()["user"]["username"] == "Alice_01"
    assert user_client.get("/auth/me").status_code == 200

    # Logout invalidates username session
    assert user_client.post("/auth/logout").status_code == 204
    assert user_client.get("/auth/me").status_code == 401


def test_register_rejects_duplicate_case_insensitive_and_bad_inputs(auth_env):
    client = auth_env()

    ok = client.post(
        "/auth/register",
        json={
            "email": "faker@t1.gg",
            "username": "Faker_Mid",
            "password": "StrongPassword!123",
        },
    )
    assert ok.status_code == 201

    # Duplicate email (case-insensitive) -> 409
    dup_email = client.post(
        "/auth/register",
        json={
            "email": "FAKER@T1.GG",
            "username": "OtherPlayer",
            "password": "StrongPassword!123",
        },
    )
    assert dup_email.status_code == 409
    assert dup_email.json()["detail"] == "Email or username already registered"

    # Duplicate username (case-insensitive) -> 409
    dup_user = client.post(
        "/auth/register",
        json={
            "email": "keria@t1.gg",
            "username": "faker_mid",
            "password": "StrongPassword!123",
        },
    )
    assert dup_user.status_code == 409
    assert dup_user.json()["detail"] == "Email or username already registered"

    # Validation errors -> 422
    bad_payloads = [
        # Short password (< 10 chars)
        {"email": "a@example.com", "username": "GoodName", "password": "short1234"},
        # Too-long password (> 128 chars)
        {"email": "a@example.com", "username": "GoodName", "password": "a" * 129},
        # Username too short
        {"email": "a@example.com", "username": "ab", "password": "StrongPassword!123"},
        # Username invalid characters
        {"email": "a@example.com", "username": "bad name!", "password": "StrongPassword!123"},
        # Invalid email
        {"email": "not-an-email", "username": "GoodName", "password": "StrongPassword!123"},
        # Extra forbidden field
        {
            "email": "a@example.com",
            "username": "GoodName",
            "password": "StrongPassword!123",
            "is_admin": True,
        },
    ]
    for payload in bad_payloads:
        resp = client.post("/auth/register", json=payload)
        assert resp.status_code == 422, f"Expected 422 for payload {payload!r}, got {resp.status_code}"

    # 3 valid-shape attempts already consumed (1 ok + 2 dups); 2 more reach 5, 6th hits 429
    for idx in range(2):
        resp = client.post(
            "/auth/register",
            json={
                "email": f"extra{idx}@t1.gg",
                "username": f"ExtraUser{idx}",
                "password": "StrongPassword!123",
            },
        )
        assert resp.status_code == 201
    limited = client.post(
        "/auth/register",
        json={
            "email": "extra_blocked@t1.gg",
            "username": "ExtraBlocked",
            "password": "StrongPassword!123",
        },
    )
    assert limited.status_code == 429
    assert limited.json()["detail"] == "Too many requests"


def test_invite_code_enforcement(auth_env, monkeypatch: pytest.MonkeyPatch):
    client = auth_env()

    # Unset INVITE_CODE ignores invite_code field
    resp_open = client.post(
        "/auth/register",
        json={
            "email": "open@example.com",
            "username": "OpenUser",
            "password": "StrongPassword!123",
            "invite_code": "ignored-code",
        },
    )
    assert resp_open.status_code == 201

    monkeypatch.setenv("INVITE_CODE", "BETA-KEY-2026")

    # Missing invite_code -> 403
    resp_missing = client.post(
        "/auth/register",
        json={
            "email": "invite1@example.com",
            "username": "InviteUser1",
            "password": "StrongPassword!123",
        },
    )
    assert resp_missing.status_code == 403
    assert resp_missing.json()["detail"] == "Invalid invite code"

    # Wrong invite_code -> 403
    resp_wrong = client.post(
        "/auth/register",
        json={
            "email": "invite2@example.com",
            "username": "InviteUser2",
            "password": "StrongPassword!123",
            "invite_code": "WRONG-KEY",
        },
    )
    assert resp_wrong.status_code == 403
    assert resp_wrong.json()["detail"] == "Invalid invite code"

    # Non-ASCII invite_code -> 403 (must not raise TypeError / 500 in hmac.compare_digest)
    resp_non_ascii = client.post(
        "/auth/register",
        json={
            "email": "invite_unicode@example.com",
            "username": "InviteUserUnicode",
            "password": "StrongPassword!123",
            "invite_code": "é",
        },
    )
    assert resp_non_ascii.status_code == 403
    assert resp_non_ascii.json()["detail"] == "Invalid invite code"

    # Exact match -> 201
    resp_ok = client.post(
        "/auth/register",
        json={
            "email": "invite3@example.com",
            "username": "InviteUser3",
            "password": "StrongPassword!123",
            "invite_code": "BETA-KEY-2026",
        },
    )
    assert resp_ok.status_code == 201


def test_login_generic_401_and_rate_limit_429(auth_env):
    client = auth_env()

    assert (
        client.post(
            "/auth/register",
            json={
                "email": "rate@example.com",
                "username": "RateUser",
                "password": "CorrectPassword!123",
            },
        ).status_code
        == 201
    )

    unknown = client.post(
        "/auth/login",
        json={"identifier": "nobody@example.com", "password": "SomePassword!123"},
    )
    wrong_pw = client.post(
        "/auth/login",
        json={"identifier": "rate@example.com", "password": "WrongPassword!123"},
    )
    assert unknown.status_code == 401
    assert wrong_pw.status_code == 401
    assert unknown.json()["detail"] == wrong_pw.json()["detail"] == "Invalid credentials"

    # 8 more attempts bring total to 10 (max_requests=10 within 900s)
    for _ in range(8):
        resp = client.post(
            "/auth/login",
            json={"identifier": "rate@example.com", "password": "WrongPassword!123"},
        )
        assert resp.status_code == 401

    # 11th attempt is rate-limited even with valid credentials
    blocked = client.post(
        "/auth/login",
        json={"identifier": "rate@example.com", "password": "CorrectPassword!123"},
    )
    assert blocked.status_code == 429
    assert blocked.json()["detail"] == "Too many requests"


def test_change_password_revokes_other_sessions(auth_env):
    client_a = auth_env()
    client_b = auth_env()

    reg = client_a.post(
        "/auth/register",
        json={
            "email": "rotate@example.com",
            "username": "RotateUser",
            "password": "OldPassword!123",
        },
    )
    assert reg.status_code == 201
    old_token_a, _ = _extract_set_cookie(reg)

    login_b = client_b.post(
        "/auth/login",
        json={"identifier": "rotate@example.com", "password": "OldPassword!123"},
    )
    assert login_b.status_code == 200
    assert client_a.get("/auth/me").status_code == 200
    assert client_b.get("/auth/me").status_code == 200

    # Wrong current password -> 401
    bad_change = client_a.post(
        "/auth/change-password",
        json={"current_password": "WrongPassword!123", "new_password": "NewPassword!456"},
    )
    assert bad_change.status_code == 401
    assert bad_change.json()["detail"] == "Invalid credentials"

    # Valid password change revokes all old sessions and rotates caller's cookie
    ok_change = client_a.post(
        "/auth/change-password",
        json={"current_password": "OldPassword!123", "new_password": "NewPassword!456"},
    )
    assert ok_change.status_code == 204
    new_token_a, _ = _extract_set_cookie(ok_change)
    assert new_token_a != old_token_a

    # Client B is revoked, old token A is revoked, client A stays authenticated
    assert client_b.get("/auth/me").status_code == 401
    replay_old_a = auth_env()
    replay_old_a.cookies.set("dp_session", old_token_a)
    assert replay_old_a.get("/auth/me").status_code == 401
    assert client_a.get("/auth/me").status_code == 200

    # Old password fails login, new password succeeds
    fresh = auth_env()
    assert (
        fresh.post(
            "/auth/login",
            json={"identifier": "rotate@example.com", "password": "OldPassword!123"},
        ).status_code
        == 401
    )
    assert (
        fresh.post(
            "/auth/login",
            json={"identifier": "rotate@example.com", "password": "NewPassword!456"},
        ).status_code
        == 200
    )


def test_delete_account_cascades_and_revokes_cookie(auth_env):
    client = auth_env()

    reg = client.post(
        "/auth/register",
        json={
            "email": "delete@example.com",
            "username": "DeleteUser",
            "password": "DeletePass!123",
        },
    )
    assert reg.status_code == 201
    user_id = reg.json()["user"]["id"]
    token, _ = _extract_set_cookie(reg)

    # Seed a saved draft to verify full FK cascade
    with get_session_factory()() as session:
        session.add(
            SavedDraft(
                user_id=user_id,
                client_id="d1",
                source="live",
                model_label="v3_seq",
                blue_winrate=0.52,
                draft_json={"blue_picks": ["1"]},
                winrate_history_json=[0.52],
            )
        )
        session.commit()

    # Wrong password -> 401, account intact
    bad_del = client.request("DELETE", "/auth/me", json={"password": "WrongPassword!123"})
    assert bad_del.status_code == 401
    assert bad_del.json()["detail"] == "Invalid credentials"
    assert client.get("/auth/me").status_code == 200

    # Right password -> 204, cookie cleared, all rows cascaded
    ok_del = client.request("DELETE", "/auth/me", json={"password": "DeletePass!123"})
    assert ok_del.status_code == 204
    assert client.get("/auth/me").status_code == 401

    replay = auth_env()
    replay.cookies.set("dp_session", token)
    assert replay.get("/auth/me").status_code == 401

    with get_session_factory()() as session:
        assert session.scalars(select(User)).all() == []
        assert session.scalars(select(UserSession)).all() == []
        assert session.scalars(select(UserPreferences)).all() == []
        assert session.scalars(select(SavedDraft)).all() == []


def test_expired_session_returns_401(auth_env):
    client = auth_env()

    reg = client.post(
        "/auth/register",
        json={
            "email": "expire@example.com",
            "username": "ExpireUser",
            "password": "ExpirePass!123",
        },
    )
    assert reg.status_code == 201

    with get_session_factory()() as session:
        user_session = session.scalars(select(UserSession)).one()
        user_session.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        session.commit()

    assert client.get("/auth/me").status_code == 401
    with get_session_factory()() as session:
        assert session.scalars(select(UserSession)).all() == []


def test_csrf_and_content_type_enforced(auth_env):
    client = auth_env()

    # Register an authenticated session so /auth/change-password and DELETE /auth/me test CSRF/CT first
    reg = client.post(
        "/auth/register",
        json={
            "email": "csrf@example.com",
            "username": "CsrfUser",
            "password": "CsrfPassword!123",
        },
    )
    assert reg.status_code == 201

    evil_headers = {"Origin": "https://evil.example"}
    for method, path, payload in (
        ("POST", "/auth/register", {"email": "x@example.com", "username": "UserX", "password": "ValidPassword!123"}),
        ("POST", "/auth/login", {"identifier": "csrf@example.com", "password": "CsrfPassword!123"}),
        ("POST", "/auth/logout", None),
        ("POST", "/auth/change-password", {"current_password": "CsrfPassword!123", "new_password": "NewPassword!123"}),
        ("DELETE", "/auth/me", {"password": "CsrfPassword!123"}),
    ):
        kwargs = {"headers": evil_headers}
        if payload is not None:
            kwargs["json"] = payload
        resp = client.request(method, path, **kwargs)
        assert resp.status_code == 403, f"Expected 403 for {method} {path}, got {resp.status_code}"
        assert resp.json()["detail"] == "CSRF origin rejected"

    text_headers = {"Content-Type": "text/plain"}
    for method, path in (
        ("POST", "/auth/register"),
        ("POST", "/auth/login"),
        ("POST", "/auth/change-password"),
        ("DELETE", "/auth/me"),
    ):
        resp = client.request(method, path, content="not json", headers=text_headers)
        assert resp.status_code == 415, f"Expected 415 for {method} {path}, got {resp.status_code}"
        assert resp.json()["detail"] == "Content-Type must be application/json"


def test_lifespan_fails_fast_on_insecure_production_config(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ENV", "production")
    monkeypatch.setenv("AUTH_COOKIE_SECURE", "false")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://user:pass@db/app")
    monkeypatch.delenv("ALLOW_INSECURE_LOCAL_DEFAULTS", raising=False)

    with pytest.raises(RuntimeError, match="AUTH_COOKIE_SECURE"):
        with TestClient(fastapi_app):
            pass
