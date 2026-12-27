"""Tests for backend config, SQLAlchemy models, SQLite pragmas, and Alembic migrations."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from alembic import command
from alembic.config import Config
import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.exc import IntegrityError

from app.backend import db
from app.backend.config import (
    DEFAULT_CORS_ORIGINS,
    Settings,
    allowed_origins,
    get_settings,
    normalize_database_url,
    validate_production_settings,
)
from app.backend.db import check_schema_ready, configure_database, create_db_engine, get_db, get_session_factory
from app.backend.models_db import SavedDraft, User, UserPreferences, UserSession

REPO_ROOT = Path(__file__).resolve().parents[3]


def _alembic_config(database_url: str) -> Config:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", database_url)
    return cfg


def test_normalize_database_url_converts_legacy_postgres_prefix():
    assert (
        normalize_database_url("postgres://user:pass@host:5432/dbname")
        == "postgresql+psycopg://user:pass@host:5432/dbname"
    )
    assert (
        normalize_database_url("postgresql://user:pass@host:5432/dbname?sslmode=require")
        == "postgresql+psycopg://user:pass@host:5432/dbname?sslmode=require"
    )
    assert (
        normalize_database_url("postgresql+psycopg://user:pass@host:5432/dbname")
        == "postgresql+psycopg://user:pass@host:5432/dbname"
    )
    assert normalize_database_url("sqlite:///./data/app.db") == "sqlite:///./data/app.db"


def test_validate_production_settings_rejects_insecure_cookie_and_sqlite(monkeypatch: pytest.MonkeyPatch):
    # Production refuses insecure cookies
    with pytest.raises(RuntimeError, match="AUTH_COOKIE_SECURE"):
        validate_production_settings(
            Settings(
                env="production",
                database_url="postgresql+psycopg://user:pass@db/app",
                cookie_secure=False,
            )
        )

    # Production refuses SQLite
    with pytest.raises(RuntimeError, match="SQLite|sqlite"):
        validate_production_settings(
            Settings(
                env="production",
                database_url="sqlite:///./data/app.db",
                cookie_secure=True,
            )
        )

    # Production accepts Postgres + secure cookies
    validate_production_settings(
        Settings(
            env="production",
            database_url="postgresql+psycopg://user:pass@db/app",
            cookie_secure=True,
        )
    )

    # Local escape hatch permits production with SQLite + insecure cookie
    validate_production_settings(
        Settings(
            env="production",
            database_url="sqlite:///./data/app.db",
            cookie_secure=False,
            allow_insecure_local_defaults=True,
        )
    )

    # SameSite=none without Secure ALWAYS fails, even in development or with escape hatch
    with pytest.raises(RuntimeError, match="(?i)samesite"):
        validate_production_settings(
            Settings(
                env="development",
                cookie_samesite="none",
                cookie_secure=False,
                allow_insecure_local_defaults=True,
            )
        )

    # get_settings reads fresh env vars and allowed_origins deduplicates
    monkeypatch.setenv("ENV", "Production")
    monkeypatch.setenv("DATABASE_URL", "postgres://u:p@h/db")
    monkeypatch.setenv("AUTH_COOKIE_SECURE", "true")
    monkeypatch.setenv("AUTH_COOKIE_SAMESITE", "strict")
    monkeypatch.setenv("AUTH_SESSION_DAYS", "7")
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    monkeypatch.setenv("MAX_DRAFTS_PER_USER", "50")
    monkeypatch.setenv("CORS_ORIGINS", "https://draft.example.com, http://localhost:5173")
    monkeypatch.setenv("ALLOW_INSECURE_LOCAL_DEFAULTS", "yes")
    loaded = get_settings()
    assert loaded.env == "production"
    assert loaded.database_url == "postgresql+psycopg://u:p@h/db"
    assert loaded.cookie_secure is True
    assert loaded.cookie_samesite == "strict"
    assert loaded.session_days == 7
    assert loaded.trusted_proxy_hops == 1
    assert loaded.max_drafts_per_user == 50
    assert loaded.allow_insecure_local_defaults is True
    origins = allowed_origins(loaded)
    assert origins[: len(DEFAULT_CORS_ORIGINS)] == list(DEFAULT_CORS_ORIGINS)
    assert origins.count("http://localhost:5173") == 1
    assert "https://draft.example.com" in origins


def test_alembic_upgrade_downgrade_upgrade_roundtrip(tmp_path: Path):
    db_file = tmp_path / "nested" / "test.db"
    db_url = f"sqlite:///{db_file}"
    cfg = _alembic_config(db_url)

    engine = create_db_engine(db_url)
    try:
        assert check_schema_ready(engine) is False

        command.upgrade(cfg, "head")
        assert check_schema_ready(engine) is True

        command.downgrade(cfg, "base")
        assert check_schema_ready(engine) is False

        command.upgrade(cfg, "head")
        assert check_schema_ready(engine) is True
    finally:
        engine.dispose()


def test_sqlite_foreign_key_cascade_and_constraints(tmp_path: Path):
    db_file = tmp_path / "constraints.db"
    db_url = f"sqlite:///{db_file}"
    command.upgrade(_alembic_config(db_url), "head")

    engine = configure_database(db_url)
    try:
        # Verify SQLite PRAGMAs and get_db dependency lifecycle
        db_gen = get_db()
        dep_session = next(db_gen)
        try:
            assert dep_session.execute(text("PRAGMA foreign_keys")).scalar_one() == 1
            assert str(dep_session.execute(text("PRAGMA journal_mode")).scalar_one()).lower() == "wal"
        finally:
            db_gen.close()

        session_factory = get_session_factory()

        with session_factory() as session:
            user = User(
                email="faker@t1.gg",
                username="Faker",
                username_lower="faker",
                password_hash="argon2id$hash",
            )
            session.add(user)
            session.flush()
            user_id = user.id

            session.add(
                UserSession(
                    user_id=user_id,
                    token_hash="a" * 64,
                    expires_at=datetime.now(timezone.utc) + timedelta(days=14),
                )
            )
            session.add(UserPreferences(user_id=user_id, lang="en", theme="light", selected_model_id=5))
            session.add(
                SavedDraft(
                    user_id=user_id,
                    client_id="draft-1",
                    source="live",
                    model_label="v3_seq",
                    blue_winrate=0.55,
                    result="blue_win",
                    draft_json={"blue_picks": ["1"]},
                    winrate_history_json=[0.5, 0.55],
                )
            )
            # Multiple rows with client_id=None must succeed
            session.add_all(
                [
                    SavedDraft(
                        user_id=user_id,
                        client_id=None,
                        source="arena_ai",
                        model_label="v3_seq",
                        blue_winrate=0.5,
                        result=None,
                        draft_json={},
                        winrate_history_json=[],
                    ),
                    SavedDraft(
                        user_id=user_id,
                        client_id=None,
                        source="arena_sim",
                        model_label="v3_seq",
                        blue_winrate=0.45,
                        result="red_win",
                        draft_json={},
                        winrate_history_json=[],
                    ),
                ]
            )
            session.commit()

        # Duplicate email fails
        with session_factory() as session:
            session.add(
                User(
                    email="faker@t1.gg",
                    username="Other",
                    username_lower="other",
                    password_hash="hash",
                )
            )
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

        # Duplicate username_lower fails (case-insensitive uniqueness)
        with session_factory() as session:
            session.add(
                User(
                    email="other@t1.gg",
                    username="FAKER",
                    username_lower="faker",
                    password_hash="hash",
                )
            )
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

        # Duplicate (user_id, client_id) fails
        with session_factory() as session:
            session.add(
                SavedDraft(
                    user_id=user_id,
                    client_id="draft-1",
                    source="live",
                    model_label="v3_seq",
                    blue_winrate=0.5,
                    draft_json={},
                    winrate_history_json=[],
                )
            )
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

        # Check constraints: invalid lang and out-of-range blue_winrate fail
        with session_factory() as session:
            user2 = User(
                email="keria@t1.gg",
                username="Keria",
                username_lower="keria",
                password_hash="hash",
            )
            session.add(user2)
            session.flush()
            session.add(UserPreferences(user_id=user2.id, lang="de"))
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

        with session_factory() as session:
            session.add(
                SavedDraft(
                    user_id=user_id,
                    client_id="bad-wr",
                    source="live",
                    model_label="v3_seq",
                    blue_winrate=1.5,
                    draft_json={},
                    winrate_history_json=[],
                )
            )
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()

        # DB-level ON DELETE CASCADE removes all child rows when User is deleted
        with session_factory() as session:
            session.execute(delete(User).where(User.id == user_id))
            session.commit()

        with session_factory() as session:
            assert session.scalars(select(UserSession)).all() == []
            assert session.scalars(select(UserPreferences)).all() == []
            assert session.scalars(select(SavedDraft)).all() == []
    finally:
        engine.dispose()
        db._engine = None
        db.SessionLocal = None
