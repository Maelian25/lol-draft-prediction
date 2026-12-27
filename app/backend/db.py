"""SQLAlchemy 2.0 engine, session factory, and schema readiness helpers."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import Engine, create_engine, event, inspect
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.backend.config import get_settings, normalize_database_url

REQUIRED_TABLES = frozenset({"users", "user_sessions", "user_preferences", "saved_drafts"})


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


_engine: Engine | None = None
SessionLocal: sessionmaker[Session] | None = None


def create_db_engine(database_url: str) -> Engine:
    """Create a configured SQLAlchemy engine for SQLite or PostgreSQL."""
    normalized = normalize_database_url(database_url)
    sa_url = make_url(normalized)

    if sa_url.get_backend_name() == "sqlite":
        is_memory = sa_url.database in (None, "", ":memory:") or sa_url.query.get("mode") == "memory"
        if not is_memory and sa_url.database:
            Path(sa_url.database).parent.mkdir(parents=True, exist_ok=True)

        engine = create_engine(normalized, connect_args={"check_same_thread": False})

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
                if not is_memory:
                    cursor.execute("PRAGMA journal_mode=WAL")
            finally:
                cursor.close()

        return engine

    return create_engine(normalized, pool_pre_ping=True)


def configure_database(database_url: str) -> Engine:
    """Dispose any previous module engine and bind a fresh engine and SessionLocal."""
    global _engine, SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = create_db_engine(database_url)
    SessionLocal = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    return _engine


def get_engine() -> Engine:
    """Return the active module engine, initializing lazily from settings."""
    if _engine is None:
        return configure_database(get_settings().database_url)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return the module sessionmaker bound to the active engine."""
    if SessionLocal is None:
        get_engine()
    assert SessionLocal is not None
    return SessionLocal


def get_db() -> Iterator[Session]:
    """FastAPI dependency yielding a DB session and closing it unconditionally."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def check_schema_ready(engine: Engine) -> bool:
    """Return True iff all required auth and draft tables exist."""
    existing = set(inspect(engine).get_table_names())
    return REQUIRED_TABLES.issubset(existing)
