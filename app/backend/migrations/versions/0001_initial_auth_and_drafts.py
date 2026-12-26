"""Initial auth, preferences, and saved drafts schema.

Revision ID: 0001_initial_auth_and_drafts
Revises:
Create Date: 2026-12-26
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0001_initial_auth_and_drafts"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("email", sa.String(length=254), nullable=False),
        sa.Column("username", sa.String(length=32), nullable=False),
        sa.Column("username_lower", sa.String(length=32), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.true(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)
    op.create_index("ix_users_username_lower", "users", ["username_lower"], unique=True)

    op.create_table(
        "user_sessions",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("user_agent", sa.String(length=256), nullable=True),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_user_sessions_user_id", "user_sessions", ["user_id"], unique=False)
    op.create_index("ix_user_sessions_token_hash", "user_sessions", ["token_hash"], unique=True)
    op.create_index("ix_user_sessions_expires_at", "user_sessions", ["expires_at"], unique=False)

    op.create_table(
        "user_preferences",
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("lang", sa.String(length=2), server_default="fr", nullable=False),
        sa.Column("theme", sa.String(length=10), server_default="dark", nullable=False),
        sa.Column("selected_model_id", sa.Integer(), server_default=sa.text("4"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("lang IN ('fr', 'en')", name="ck_user_preferences_lang"),
        sa.CheckConstraint("theme IN ('dark', 'light')", name="ck_user_preferences_theme"),
        sa.CheckConstraint("selected_model_id >= 1", name="ck_user_preferences_selected_model_id"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("user_id"),
    )

    op.create_table(
        "saved_drafts",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("user_id", sa.String(length=36), nullable=False),
        sa.Column("client_id", sa.String(length=64), nullable=True),
        sa.Column("source", sa.String(length=20), server_default="live", nullable=False),
        sa.Column("model_label", sa.String(length=64), nullable=False),
        sa.Column("blue_winrate", sa.Float(), nullable=False),
        sa.Column("result", sa.String(length=16), nullable=True),
        sa.Column("draft_json", sa.JSON(), nullable=False),
        sa.Column("winrate_history_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "source IN ('live', 'arena_ai', 'arena_sim', 'arena_friend')",
            name="ck_saved_drafts_source",
        ),
        sa.CheckConstraint(
            "blue_winrate >= 0.0 AND blue_winrate <= 1.0",
            name="ck_saved_drafts_blue_winrate",
        ),
        sa.CheckConstraint(
            "result IS NULL OR result IN ('blue_win', 'red_win', 'even')",
            name="ck_saved_drafts_result",
        ),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("user_id", "client_id", name="uq_saved_drafts_user_client_id"),
    )
    op.create_index("ix_saved_drafts_user_id", "saved_drafts", ["user_id"], unique=False)
    op.create_index("ix_saved_drafts_user_created", "saved_drafts", ["user_id", "created_at"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_saved_drafts_user_created", table_name="saved_drafts")
    op.drop_index("ix_saved_drafts_user_id", table_name="saved_drafts")
    op.drop_table("saved_drafts")

    op.drop_table("user_preferences")

    op.drop_index("ix_user_sessions_expires_at", table_name="user_sessions")
    op.drop_index("ix_user_sessions_token_hash", table_name="user_sessions")
    op.drop_index("ix_user_sessions_user_id", table_name="user_sessions")
    op.drop_table("user_sessions")

    op.drop_index("ix_users_username_lower", table_name="users")
    op.drop_index("ix_users_email", table_name="users")
    op.drop_table("users")
