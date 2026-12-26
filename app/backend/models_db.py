"""SQLAlchemy 2.0 ORM models for authentication, preferences, and saved drafts."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    text,
    true,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.backend.db import Base


def _uuid_str() -> str:
    return str(uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True, nullable=False)
    username: Mapped[str] = mapped_column(String(32), nullable=False)
    # Dedicated lowercase mirror guarantees portable case-insensitive uniqueness across SQLite and Postgres.
    username_lower: Mapped[str] = mapped_column(String(32), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default=true(), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    sessions: Mapped[list[UserSession]] = relationship(
        "UserSession",
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    preferences: Mapped[UserPreferences | None] = relationship(
        "UserPreferences",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    saved_drafts: Mapped[list[SavedDraft]] = relationship(
        "SavedDraft",
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class UserSession(Base):
    __tablename__ = "user_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    token_hash: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    user_agent: Mapped[str | None] = mapped_column(String(256), nullable=True)

    user: Mapped[User] = relationship("User", back_populates="sessions")


class UserPreferences(Base):
    __tablename__ = "user_preferences"
    __table_args__ = (
        CheckConstraint("lang IN ('fr', 'en')", name="ck_user_preferences_lang"),
        CheckConstraint("theme IN ('dark', 'light')", name="ck_user_preferences_theme"),
        CheckConstraint("selected_model_id >= 1", name="ck_user_preferences_selected_model_id"),
    )

    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), primary_key=True
    )
    lang: Mapped[str] = mapped_column(String(2), default="fr", server_default="fr", nullable=False)
    theme: Mapped[str] = mapped_column(String(10), default="dark", server_default="dark", nullable=False)
    selected_model_id: Mapped[int] = mapped_column(Integer, default=4, server_default=text("4"), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    user: Mapped[User] = relationship("User", back_populates="preferences")


class SavedDraft(Base):
    __tablename__ = "saved_drafts"
    __table_args__ = (
        CheckConstraint(
            "source IN ('live', 'arena_ai', 'arena_sim', 'arena_friend')",
            name="ck_saved_drafts_source",
        ),
        CheckConstraint(
            "blue_winrate >= 0.0 AND blue_winrate <= 1.0",
            name="ck_saved_drafts_blue_winrate",
        ),
        CheckConstraint(
            "result IS NULL OR result IN ('blue_win', 'red_win', 'even')",
            name="ck_saved_drafts_result",
        ),
        UniqueConstraint("user_id", "client_id", name="uq_saved_drafts_user_client_id"),
        Index("ix_saved_drafts_user_created", "user_id", "created_at"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    client_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source: Mapped[str] = mapped_column(String(20), default="live", server_default="live", nullable=False)
    model_label: Mapped[str] = mapped_column(String(64), nullable=False)
    blue_winrate: Mapped[float] = mapped_column(Float, nullable=False)
    result: Mapped[str | None] = mapped_column(String(16), nullable=True)
    draft_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    winrate_history_json: Mapped[list[Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    user: Mapped[User] = relationship("User", back_populates="saved_drafts")
