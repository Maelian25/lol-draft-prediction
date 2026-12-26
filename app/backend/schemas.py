"""Pydantic request and response schemas for the Draft Prediction API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DraftInput(BaseModel):
    """Input payload for POST /predict."""

    model_id: int = Field(default=4, ge=1)
    current_blue_picks: list[str] = Field(default_factory=list)
    current_blue_bans: list[str] = Field(default_factory=list)
    current_red_picks: list[str] = Field(default_factory=list)
    current_red_bans: list[str] = Field(default_factory=list)
    blue_roles_available: list[int] = Field(
        default_factory=lambda: [1, 1, 1, 1, 1], min_length=5, max_length=5
    )
    red_roles_available: list[int] = Field(
        default_factory=lambda: [1, 1, 1, 1, 1], min_length=5, max_length=5
    )
    blue_pick_roles: list[int | None] | None = None
    red_pick_roles: list[int | None] | None = None
    target_role: int | None = Field(default=None, ge=0, le=4)
    otp_penalty: float = Field(default=0.18, ge=0.0, le=1.0)
    wr_boost: float = Field(default=0.12, ge=0.0, le=1.0)
    step: int = Field(default=0, ge=0, le=19)
    next_phase: int = Field(default=0, ge=0, le=1)
    next_side: int = Field(default=1, ge=0, le=1)
