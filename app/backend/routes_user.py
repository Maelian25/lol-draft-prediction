"""Authenticated user preferences and normalized saved drafts endpoints (/me/*)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.backend.config import get_settings
from app.backend.db import get_db
from app.backend.models_db import SavedDraft, User, UserPreferences, UserSession
from app.backend.routes_auth import PreferencesOut
from app.backend.security import (
    _as_utc,
    get_current_session,
    require_json_content_type,
    verify_csrf_origin,
)

router = APIRouter(prefix="/me", tags=["user"])

DraftSource = Literal["live", "arena_ai", "arena_sim", "arena_friend"]
DraftResult = Literal["blue_win", "red_win", "even"]

_MAX_DRAFT_JSON_BYTES = 4096
_MAX_WINRATE_HISTORY_BYTES = 8192


class NormalizedPickSlotIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    champion_id: int | None = Field(default=None, ge=1)
    role: int | None = Field(default=None, ge=0, le=4)


class NormalizedDraftStateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=0, le=20)
    blue_bans: list[int | None] = Field(min_length=5, max_length=5)
    red_bans: list[int | None] = Field(min_length=5, max_length=5)
    blue_picks: list[NormalizedPickSlotIn] = Field(min_length=5, max_length=5)
    red_picks: list[NormalizedPickSlotIn] = Field(min_length=5, max_length=5)

    @field_validator("blue_bans", "red_bans")
    @classmethod
    def _validate_ban_ids(cls, value: list[int | None]) -> list[int | None]:
        for champ_id in value:
            if champ_id is not None and champ_id < 1:
                raise ValueError("Ban champion_id must be >= 1")
        return value


class NormalizedWinratePointIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=1, le=20)
    label: str = Field(max_length=48)
    blue_winrate: float = Field(ge=0.0, le=1.0)
    champion_id: int | None = Field(default=None, ge=1)
    side: Literal["blue", "red"] | None = None
    phase: Literal["ban", "pick"] | None = None


class PreferencesUpdateIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lang: Literal["fr", "en"] | None = None
    theme: Literal["dark", "light"] | None = None
    selected_model_id: int | None = Field(default=None, ge=1)


class CreateDraftIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    client_id: str | None = Field(default=None, min_length=1, max_length=64)
    source: DraftSource = "live"
    model_label: str = Field(min_length=1, max_length=64)
    blue_winrate: float = Field(ge=0.0, le=1.0)
    result: DraftResult | None = None
    draft_json: NormalizedDraftStateIn
    winrate_history_json: list[NormalizedWinratePointIn] = Field(default_factory=list, max_length=20)
    created_at: datetime | None = None

    @field_validator("draft_json")
    @classmethod
    def _validate_draft_json_size(cls, value: NormalizedDraftStateIn) -> NormalizedDraftStateIn:
        encoded = json.dumps(value.model_dump(mode="json"), separators=(",", ":")).encode("utf-8")
        if len(encoded) > _MAX_DRAFT_JSON_BYTES:
            raise ValueError(f"draft_json exceeds {_MAX_DRAFT_JSON_BYTES} bytes")
        return value

    @field_validator("winrate_history_json")
    @classmethod
    def _validate_winrate_history_size(
        cls, value: list[NormalizedWinratePointIn]
    ) -> list[NormalizedWinratePointIn]:
        encoded = json.dumps(
            [point.model_dump(mode="json") for point in value], separators=(",", ":")
        ).encode("utf-8")
        if len(encoded) > _MAX_WINRATE_HISTORY_BYTES:
            raise ValueError(f"winrate_history_json exceeds {_MAX_WINRATE_HISTORY_BYTES} bytes")
        return value

    @field_validator("created_at")
    @classmethod
    def _normalize_created_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class ImportDraftsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drafts: list[CreateDraftIn] = Field(max_length=50)


class SavedDraftOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    client_id: str | None
    source: DraftSource
    model_label: str
    blue_winrate: float
    result: DraftResult | None
    draft_json: dict[str, Any]
    winrate_history_json: list[dict[str, Any]]
    created_at: datetime

    @field_validator("created_at", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _as_utc(value)


class DraftListOut(BaseModel):
    items: list[SavedDraftOut]
    total: int


class ImportDraftsOut(BaseModel):
    imported: int
    skipped: int
    skipped_limit: int = 0
    total: int


def _ensure_preferences(db: Session, user_id: str) -> UserPreferences:
    """Return the user's preferences row, creating defaults if missing."""
    preferences = db.get(UserPreferences, user_id)
    if preferences is not None:
        return preferences
    preferences = UserPreferences(user_id=user_id)
    db.add(preferences)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.get(UserPreferences, user_id)
        if existing is None:
            raise
        return existing
    return preferences


def _build_saved_draft(user_id: str, body: CreateDraftIn) -> SavedDraft:
    return SavedDraft(
        user_id=user_id,
        client_id=body.client_id,
        source=body.source,
        model_label=body.model_label,
        blue_winrate=body.blue_winrate,
        result=body.result,
        draft_json=body.draft_json.model_dump(mode="json"),
        winrate_history_json=[point.model_dump(mode="json") for point in body.winrate_history_json],
        created_at=body.created_at or datetime.now(timezone.utc),
    )


@router.get("/preferences", response_model=PreferencesOut)
def get_preferences(
    auth: tuple[User, UserSession] = Depends(get_current_session),
    db: Session = Depends(get_db),
) -> PreferencesOut:
    user, _ = auth
    return PreferencesOut.model_validate(_ensure_preferences(db, user.id))


@router.put(
    "/preferences",
    response_model=PreferencesOut,
    dependencies=[Depends(verify_csrf_origin), Depends(require_json_content_type)],
)
def update_preferences(
    body: PreferencesUpdateIn,
    auth: tuple[User, UserSession] = Depends(get_current_session),
    db: Session = Depends(get_db),
) -> PreferencesOut:
    user, _ = auth
    preferences = _ensure_preferences(db, user.id)
    if body.lang is not None:
        preferences.lang = body.lang
    if body.theme is not None:
        preferences.theme = body.theme
    if body.selected_model_id is not None:
        preferences.selected_model_id = body.selected_model_id
    preferences.updated_at = datetime.now(timezone.utc)
    db.commit()
    return PreferencesOut.model_validate(preferences)


@router.get("/drafts", response_model=DraftListOut)
def list_drafts(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    source: DraftSource | None = None,
    auth: tuple[User, UserSession] = Depends(get_current_session),
    db: Session = Depends(get_db),
) -> DraftListOut:
    user, _ = auth
    conditions = [SavedDraft.user_id == user.id]
    if source is not None:
        conditions.append(SavedDraft.source == source)

    total = int(db.scalar(select(func.count()).select_from(SavedDraft).where(*conditions)) or 0)
    rows = db.scalars(
        select(SavedDraft)
        .where(*conditions)
        .order_by(SavedDraft.created_at.desc(), SavedDraft.id.desc())
        .offset(offset)
        .limit(limit)
    ).all()
    return DraftListOut(items=[SavedDraftOut.model_validate(row) for row in rows], total=total)


@router.post(
    "/drafts",
    status_code=201,
    response_model=SavedDraftOut,
    dependencies=[Depends(verify_csrf_origin), Depends(require_json_content_type)],
)
def create_draft(
    body: CreateDraftIn,
    auth: tuple[User, UserSession] = Depends(get_current_session),
    db: Session = Depends(get_db),
) -> SavedDraftOut:
    user, _ = auth
    settings = get_settings()
    current_count = int(
        db.scalar(select(func.count()).select_from(SavedDraft).where(SavedDraft.user_id == user.id))
        or 0
    )
    if current_count >= settings.max_drafts_per_user:
        raise HTTPException(
            status_code=409,
            detail=f"Maximum saved drafts limit ({settings.max_drafts_per_user}) reached",
        )

    draft = _build_saved_draft(user.id, body)
    db.add(draft)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Draft with this client_id already exists") from None

    return SavedDraftOut.model_validate(draft)


@router.post(
    "/drafts/import",
    response_model=ImportDraftsOut,
    dependencies=[Depends(verify_csrf_origin), Depends(require_json_content_type)],
)
def import_drafts(
    body: ImportDraftsIn,
    auth: tuple[User, UserSession] = Depends(get_current_session),
    db: Session = Depends(get_db),
) -> ImportDraftsOut:
    user, _ = auth
    settings = get_settings()
    current_count = int(
        db.scalar(select(func.count()).select_from(SavedDraft).where(SavedDraft.user_id == user.id))
        or 0
    )
    seen_client_ids = set(
        db.scalars(
            select(SavedDraft.client_id).where(
                SavedDraft.user_id == user.id,
                SavedDraft.client_id.is_not(None),
            )
        ).all()
    )

    imported = 0
    skipped = 0
    skipped_limit = 0
    total = current_count
    to_insert: list[SavedDraft] = []

    for item in body.drafts:
        if item.client_id is not None and item.client_id in seen_client_ids:
            skipped += 1
            continue
        if total >= settings.max_drafts_per_user:
            skipped_limit += 1
            continue
        if item.client_id is not None:
            seen_client_ids.add(item.client_id)
        to_insert.append(_build_saved_draft(user.id, item))
        imported += 1
        total += 1

    if to_insert:
        db.add_all(to_insert)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            raise HTTPException(status_code=409, detail="Draft import conflict") from None

    return ImportDraftsOut(
        imported=imported,
        skipped=skipped,
        skipped_limit=skipped_limit,
        total=total,
    )


@router.delete(
    "/drafts/{draft_id}",
    status_code=204,
    dependencies=[Depends(verify_csrf_origin)],
)
def delete_draft(
    draft_id: str,
    auth: tuple[User, UserSession] = Depends(get_current_session),
    db: Session = Depends(get_db),
) -> None:
    user, _ = auth
    result = db.execute(
        delete(SavedDraft).where(SavedDraft.id == draft_id, SavedDraft.user_id == user.id)
    )
    db.commit()
    if (result.rowcount or 0) == 0:
        raise HTTPException(status_code=404, detail="Draft not found")


@router.delete(
    "/drafts",
    status_code=204,
    dependencies=[Depends(verify_csrf_origin)],
)
def delete_all_drafts(
    auth: tuple[User, UserSession] = Depends(get_current_session),
    db: Session = Depends(get_db),
) -> None:
    user, _ = auth
    db.execute(delete(SavedDraft).where(SavedDraft.user_id == user.id))
    db.commit()
