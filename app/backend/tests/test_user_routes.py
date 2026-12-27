"""Integration tests for /me/* user preferences and normalized saved drafts endpoints."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
import pytest
from sqlalchemy import delete

from app.backend import db
from app.backend.app import fastapi_app
from app.backend.db import configure_database, get_session_factory
from app.backend.models_db import UserPreferences
from app.backend.security import login_limiter, register_limiter

REPO_ROOT = Path(__file__).resolve().parents[3]


def _alembic_config(database_url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    return cfg


def _sample_draft_state(step: int = 20) -> dict[str, Any]:
    return {
        "step": step,
        "blue_bans": [1, 2, 3, 4, 5],
        "red_bans": [6, 7, 8, 9, None],
        "blue_picks": [
            {"champion_id": 10, "role": 0},
            {"champion_id": 11, "role": 1},
            {"champion_id": 12, "role": 2},
            {"champion_id": 13, "role": 3},
            {"champion_id": 14, "role": 4},
        ],
        "red_picks": [
            {"champion_id": 20, "role": 0},
            {"champion_id": 21, "role": 1},
            {"champion_id": 22, "role": 2},
            {"champion_id": 23, "role": 3},
            {"champion_id": None, "role": None},
        ],
    }


def _sample_history(count: int = 2) -> list[dict[str, Any]]:
    return [
        {
            "step": i + 1,
            "label": f"Step {i + 1}",
            "blue_winrate": 0.5 + (i * 0.01),
            "champion_id": 10 + i,
            "side": "blue" if i % 2 == 0 else "red",
            "phase": "ban" if i < 6 else "pick",
        }
        for i in range(count)
    ]


def _sample_draft_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "client_id": "draft-1",
        "source": "live",
        "model_label": "v4_transformer",
        "blue_winrate": 0.56,
        "result": "blue_win",
        "draft_json": _sample_draft_state(),
        "winrate_history_json": _sample_history(),
    }
    payload.update(overrides)
    return payload


def _register_user(client: TestClient, username: str, email: str) -> dict[str, Any]:
    resp = client.post(
        "/auth/register",
        json={
            "email": email,
            "username": username,
            "password": "StrongPassword!123",
        },
    )
    assert resp.status_code == 201, f"Registration failed: {resp.status_code} {resp.text}"
    return resp.json()


@pytest.fixture()
def user_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated migrated SQLite DB and reset rate limiters; restores module state on teardown."""
    db_url = f"sqlite:///{tmp_path / 'user_routes.db'}"
    monkeypatch.setenv("ENV", "development")
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("AUTH_COOKIE_NAME", "dp_session")
    monkeypatch.setenv("AUTH_COOKIE_SECURE", "false")
    monkeypatch.setenv("AUTH_COOKIE_SAMESITE", "lax")
    monkeypatch.setenv("AUTH_SESSION_DAYS", "14")
    monkeypatch.setenv("MAX_DRAFTS_PER_USER", "200")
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


def test_me_endpoints_require_auth(user_env):
    client = user_env()

    cases = [
        ("GET", "/me/preferences", None),
        ("PUT", "/me/preferences", {"lang": "en"}),
        ("GET", "/me/drafts", None),
        ("POST", "/me/drafts", _sample_draft_payload()),
        ("POST", "/me/drafts/import", {"drafts": [_sample_draft_payload()]}),
        ("DELETE", "/me/drafts/nonexistent-id", None),
        ("DELETE", "/me/drafts", None),
    ]
    for method, path, payload in cases:
        kwargs: dict[str, Any] = {}
        if payload is not None:
            kwargs["json"] = payload
        resp = client.request(method, path, **kwargs)
        assert resp.status_code == 401, f"Expected 401 for {method} {path}, got {resp.status_code}"


def test_preferences_get_and_put_isolated_per_user(user_env):
    client_a = user_env()
    client_b = user_env()

    user_a = _register_user(client_a, "PrefUserA", "pref_a@example.com")
    _register_user(client_b, "PrefUserB", "pref_b@example.com")

    # Initial GET returns defaults
    get_a = client_a.get("/me/preferences")
    assert get_a.status_code == 200
    prefs_a = get_a.json()
    assert prefs_a["lang"] == "fr"
    assert prefs_a["theme"] == "dark"
    assert prefs_a["selected_model_id"] == 4
    assert prefs_a["updated_at"]

    # If row is missing, GET recreates defaults
    with get_session_factory()() as session:
        session.execute(delete(UserPreferences).where(UserPreferences.user_id == user_a["user"]["id"]))
        session.commit()
    recreated = client_a.get("/me/preferences")
    assert recreated.status_code == 200
    assert recreated.json()["selected_model_id"] == 4

    # Partial PUT updates only provided non-None fields and bumps updated_at
    before_updated_at = recreated.json()["updated_at"]
    put_a = client_a.put("/me/preferences", json={"lang": "en", "selected_model_id": 2})
    assert put_a.status_code == 200
    updated_a = put_a.json()
    assert updated_a["lang"] == "en"
    assert updated_a["theme"] == "dark"
    assert updated_a["selected_model_id"] == 2
    assert updated_a["updated_at"] >= before_updated_at

    # User B remains untouched with defaults
    get_b = client_b.get("/me/preferences")
    assert get_b.status_code == 200
    prefs_b = get_b.json()
    assert prefs_b["lang"] == "fr"
    assert prefs_b["theme"] == "dark"
    assert prefs_b["selected_model_id"] == 4

    # Invalid values and extra fields -> 422
    for bad in (
        {"lang": "de"},
        {"theme": "solarized"},
        {"selected_model_id": 0},
        {"selected_model_id": -3},
        {"lang": "en", "extra_field": True},
    ):
        resp = client_a.put("/me/preferences", json=bad)
        assert resp.status_code == 422, f"Expected 422 for {bad!r}, got {resp.status_code}"


def test_drafts_crud_filter_and_pagination(user_env):
    client_a = user_env()
    client_b = user_env()

    _register_user(client_a, "DraftUserA", "draft_a@example.com")
    _register_user(client_b, "DraftUserB", "draft_b@example.com")

    t0 = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=5)
    # Timezone-aware non-UTC timestamp (+02:00) representing t0 + 10 min UTC
    t2_plus2 = (t0 + timedelta(minutes=10)).astimezone(timezone(timedelta(hours=2)))
    # Naive timestamp (treated as UTC) representing t0 + 15 min UTC
    t3_naive = (t0 + timedelta(minutes=15)).replace(tzinfo=None)

    created_ids: list[str] = []
    specs = [
        ("c-live-1", "live", t0.isoformat()),
        ("c-ai-1", "arena_ai", t1.isoformat()),
        ("c-live-2", "live", t2_plus2.isoformat()),
        ("c-sim-1", "arena_sim", t3_naive.isoformat()),
    ]
    for cid, src, ts in specs:
        resp = client_a.post(
            "/me/drafts",
            json=_sample_draft_payload(client_id=cid, source=src, created_at=ts),
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["client_id"] == cid
        assert body["source"] == src
        assert body["draft_json"]["blue_bans"] == [1, 2, 3, 4, 5]
        assert len(body["winrate_history_json"]) == 2
        created_ids.append(body["id"])

    # Duplicate client_id -> 409
    dup = client_a.post("/me/drafts", json=_sample_draft_payload(client_id="c-live-1"))
    assert dup.status_code == 409

    # Seed one draft for User B to confirm User A's clear does not affect User B
    b_resp = client_b.post("/me/drafts", json=_sample_draft_payload(client_id="b-1", source="arena_friend"))
    assert b_resp.status_code == 201

    # List ordered by created_at DESC and serialized with explicit UTC offset
    listed = client_a.get("/me/drafts")
    assert listed.status_code == 200
    list_body = listed.json()
    assert list_body["total"] == 4
    assert [item["client_id"] for item in list_body["items"]] == [
        "c-sim-1",
        "c-live-2",
        "c-ai-1",
        "c-live-1",
    ]
    assert all(item["created_at"].endswith(("Z", "+00:00")) for item in list_body["items"])

    # Source filter updates items and total
    filtered = client_a.get("/me/drafts", params={"source": "live"})
    assert filtered.status_code == 200
    assert filtered.json()["total"] == 2
    assert [item["client_id"] for item in filtered.json()["items"]] == ["c-live-2", "c-live-1"]

    # Pagination (limit & offset)
    page = client_a.get("/me/drafts", params={"limit": 2, "offset": 1})
    assert page.status_code == 200
    assert page.json()["total"] == 4
    assert [item["client_id"] for item in page.json()["items"]] == ["c-live-2", "c-ai-1"]

    # Invalid pagination params -> 422
    assert client_a.get("/me/drafts", params={"limit": 0}).status_code == 422
    assert client_a.get("/me/drafts", params={"limit": 201}).status_code == 422
    assert client_a.get("/me/drafts", params={"offset": -1}).status_code == 422

    # Delete single draft -> 204, second delete -> 404
    del_one = client_a.delete(f"/me/drafts/{created_ids[0]}")
    assert del_one.status_code == 204
    assert client_a.delete(f"/me/drafts/{created_ids[0]}").status_code == 404
    assert client_a.get("/me/drafts").json()["total"] == 3

    # Clear all drafts for User A -> 204; User B still has 1
    clear_a = client_a.delete("/me/drafts")
    assert clear_a.status_code == 204
    assert client_a.get("/me/drafts").json() == {"items": [], "total": 0}
    assert client_b.get("/me/drafts").json()["total"] == 1


def test_idor_user_b_cannot_delete_or_read_user_a_draft(user_env):
    client_a = user_env()
    client_b = user_env()

    _register_user(client_a, "IdorUserA", "idor_a@example.com")
    _register_user(client_b, "IdorUserB", "idor_b@example.com")

    created = client_a.post("/me/drafts", json=_sample_draft_payload(client_id="secret-a"))
    assert created.status_code == 201
    draft_id = created.json()["id"]

    # User B cannot read User A's draft
    list_b = client_b.get("/me/drafts")
    assert list_b.status_code == 200
    assert list_b.json() == {"items": [], "total": 0}

    # User B DELETE on User A's draft returns 404 (not 403)
    del_b = client_b.delete(f"/me/drafts/{draft_id}")
    assert del_b.status_code == 404

    # User B clear-all does not touch User A's draft
    assert client_b.delete("/me/drafts").status_code == 204

    # User A's draft remains intact
    list_a = client_a.get("/me/drafts")
    assert list_a.status_code == 200
    assert list_a.json()["total"] == 1
    assert list_a.json()["items"][0]["id"] == draft_id


def test_import_is_idempotent_and_allows_null_client_id(user_env):
    client_a = user_env()
    client_b = user_env()

    _register_user(client_a, "ImportUserA", "import_a@example.com")
    _register_user(client_b, "ImportUserB", "import_b@example.com")

    # Initial import with intra-batch duplicate and two null client_ids
    batch_1 = [
        _sample_draft_payload(client_id="cid-1"),
        _sample_draft_payload(client_id="cid-2"),
        _sample_draft_payload(client_id="cid-1"),
        _sample_draft_payload(client_id=None),
        _sample_draft_payload(client_id=None),
    ]
    res_1 = client_a.post("/me/drafts/import", json={"drafts": batch_1})
    assert res_1.status_code == 200
    assert res_1.json() == {"imported": 4, "skipped": 1, "skipped_limit": 0, "total": 4}

    # Re-import skips existing client_ids and imports new ones
    batch_2 = [
        _sample_draft_payload(client_id="cid-1"),
        _sample_draft_payload(client_id="cid-2"),
        _sample_draft_payload(client_id="cid-3"),
    ]
    res_2 = client_a.post("/me/drafts/import", json={"drafts": batch_2})
    assert res_2.status_code == 200
    assert res_2.json() == {"imported": 1, "skipped": 2, "skipped_limit": 0, "total": 5}

    # Cross-user identical client_id is allowed
    res_b = client_b.post(
        "/me/drafts/import",
        json={
            "drafts": [
                _sample_draft_payload(client_id="cid-1"),
                _sample_draft_payload(client_id="cid-2"),
            ]
        },
    )
    assert res_b.status_code == 200
    assert res_b.json() == {"imported": 2, "skipped": 0, "skipped_limit": 0, "total": 2}


def test_max_drafts_per_user_and_payload_bounds_enforced(user_env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MAX_DRAFTS_PER_USER", "3")
    client = user_env()
    _register_user(client, "CapUser", "cap@example.com")

    # Fill to cap (3 drafts)
    ids: list[str] = []
    for idx in range(3):
        resp = client.post("/me/drafts", json=_sample_draft_payload(client_id=f"cap-{idx}"))
        assert resp.status_code == 201
        ids.append(resp.json()["id"])

    # 4th single create -> 409
    over_cap = client.post("/me/drafts", json=_sample_draft_payload(client_id="cap-3"))
    assert over_cap.status_code == 409

    # Delete 2 drafts leaving only cap-0; import with existing dup, intra-batch dup, and overflow
    assert client.delete(f"/me/drafts/{ids[1]}").status_code == 204
    assert client.delete(f"/me/drafts/{ids[2]}").status_code == 204

    imp = client.post(
        "/me/drafts/import",
        json={
            "drafts": [
                _sample_draft_payload(client_id="cap-0"),  # existing duplicate -> skipped
                _sample_draft_payload(client_id="new-1"),  # imported (total=2)
                _sample_draft_payload(client_id="new-1"),  # intra-batch duplicate -> skipped
                _sample_draft_payload(client_id="new-2"),  # imported (total=3, cap reached)
                _sample_draft_payload(client_id="new-3"),  # overflow -> skipped_limit
                _sample_draft_payload(client_id=None),  # overflow -> skipped_limit
            ]
        },
    )
    assert imp.status_code == 200
    assert imp.json() == {"imported": 2, "skipped": 2, "skipped_limit": 2, "total": 3}
    assert client.get("/me/drafts").json()["total"] == 3

    # Free one slot to verify validation rejections happen cleanly (422, not 409)
    assert client.delete(f"/me/drafts/{ids[0]}").status_code == 204

    # 21-item winrate_history_json -> 422
    too_many_points = _sample_draft_payload(
        client_id="bad-hist-len",
        winrate_history_json=_sample_history(21),
    )
    assert client.post("/me/drafts", json=too_many_points).status_code == 422

    # Oversized draft_json (> 4096 bytes serialized) -> 422
    huge_int = int("9" * 1000)
    oversized_draft = _sample_draft_payload(
        client_id="bad-draft-bytes",
        draft_json={
            **_sample_draft_state(),
            "blue_bans": [huge_int, huge_int, huge_int, huge_int, huge_int],
        },
    )
    assert client.post("/me/drafts", json=oversized_draft).status_code == 422

    # Oversized winrate_history_json (> 8192 bytes serialized) -> 422
    oversized_history = _sample_draft_payload(
        client_id="bad-hist-bytes",
        winrate_history_json=[
            {
                "step": i + 1,
                "label": "🔥" * 48,
                "blue_winrate": 0.5,
                "champion_id": 10 + i,
                "side": "blue",
                "phase": "pick",
            }
            for i in range(20)
        ],
    )
    assert client.post("/me/drafts", json=oversized_history).status_code == 422

    # Extra forbidden fields on draft, nested state, pick slot, winrate point, and import -> 422
    extra_top = {**_sample_draft_payload(client_id="extra-1"), "unexpected": 1}
    extra_state = _sample_draft_payload(
        client_id="extra-2",
        draft_json={**_sample_draft_state(), "champion_names": ["Ahri"]},
    )
    bad_picks = list(_sample_draft_state()["blue_picks"])
    bad_picks[0] = {"champion_id": 10, "role": 0, "name": "Ahri"}
    extra_slot = _sample_draft_payload(
        client_id="extra-3",
        draft_json={**_sample_draft_state(), "blue_picks": bad_picks},
    )
    extra_point = _sample_draft_payload(
        client_id="extra-4",
        winrate_history_json=[{**_sample_history(1)[0], "champion_name": "Ahri"}],
    )
    invalid_ban_id = _sample_draft_payload(
        client_id="bad-ban-0",
        draft_json={**_sample_draft_state(), "blue_bans": [0, 2, 3, 4, 5]},
    )

    for payload in (extra_top, extra_state, extra_slot, extra_point, invalid_ban_id):
        assert client.post("/me/drafts", json=payload).status_code == 422

    # Import batch extra field or > 50 drafts -> 422
    assert client.post("/me/drafts/import", json={"drafts": [], "extra": 1}).status_code == 422
    assert (
        client.post(
            "/me/drafts/import",
            json={"drafts": [_sample_draft_payload(client_id=f"b-{i}") for i in range(51)]},
        ).status_code
        == 422
    )


def test_me_csrf_and_content_type_enforced(user_env):
    client = user_env()
    _register_user(client, "CsrfMeUser", "csrf_me@example.com")

    evil_headers = {"Origin": "https://evil.example"}
    for method, path, payload in (
        ("PUT", "/me/preferences", {"lang": "en"}),
        ("POST", "/me/drafts", _sample_draft_payload(client_id="csrf-1")),
        ("POST", "/me/drafts/import", {"drafts": [_sample_draft_payload(client_id="csrf-2")]}),
        ("DELETE", "/me/drafts/some-id", None),
        ("DELETE", "/me/drafts", None),
    ):
        kwargs: dict[str, Any] = {"headers": evil_headers}
        if payload is not None:
            kwargs["json"] = payload
        resp = client.request(method, path, **kwargs)
        assert resp.status_code == 403, f"Expected 403 for {method} {path}, got {resp.status_code}"
        assert resp.json()["detail"] == "CSRF origin rejected"

    text_headers = {"Content-Type": "text/plain"}
    for method, path in (
        ("PUT", "/me/preferences"),
        ("POST", "/me/drafts"),
        ("POST", "/me/drafts/import"),
    ):
        resp = client.request(method, path, content="not json", headers=text_headers)
        assert resp.status_code == 415, f"Expected 415 for {method} {path}, got {resp.status_code}"
        assert resp.json()["detail"] == "Content-Type must be application/json"
