"""Alembic migration environment for SQLite and PostgreSQL."""

from __future__ import annotations

from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import create_engine, event, pool
from sqlalchemy.engine.url import make_url

from app.backend import models_db  # noqa: F401 - register ORM models on Base.metadata
from app.backend.config import get_settings, normalize_database_url
from app.backend.db import Base

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = Base.metadata


def _resolve_database_url() -> str:
    raw = (config.get_main_option("sqlalchemy.url") or "").strip()
    if not raw:
        raw = get_settings().database_url
    return normalize_database_url(raw)


def run_migrations_offline() -> None:
    url = _resolve_database_url()
    is_sqlite = make_url(url).get_backend_name() == "sqlite"

    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=is_sqlite,
    )

    # SQLite ignores PRAGMA foreign_keys inside a transaction, so emit before BEGIN.
    if is_sqlite:
        context.execute("PRAGMA foreign_keys=ON")

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    url = _resolve_database_url()
    sa_url = make_url(url)
    is_sqlite = sa_url.get_backend_name() == "sqlite"

    if is_sqlite:
        is_memory = sa_url.database in (None, "", ":memory:") or sa_url.query.get("mode") == "memory"
        if not is_memory and sa_url.database:
            Path(sa_url.database).parent.mkdir(parents=True, exist_ok=True)
        connectable = create_engine(
            url,
            poolclass=pool.NullPool,
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(connectable, "connect")
        def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
            finally:
                cursor.close()
    else:
        connectable = create_engine(url, poolclass=pool.NullPool)

    try:
        with connectable.connect() as connection:
            context.configure(
                connection=connection,
                target_metadata=target_metadata,
                render_as_batch=is_sqlite,
            )
            with context.begin_transaction():
                context.run_migrations()
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
