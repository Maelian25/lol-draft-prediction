"""Authentication endpoints (/auth/*) and shared auth/preferences response schemas."""

from __future__ import annotations

from datetime import datetime, timezone
import hmac
import re
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.backend.config import get_settings
from app.backend.db import get_db
from app.backend.models_db import User, UserPreferences, UserSession
from app.backend.security import (
    _as_utc,
    clear_session_cookie,
    create_user_session,
    extract_client_ip,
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

router = APIRouter(prefix="/auth", tags=["auth"])

_USERNAME_RE = re.compile(r"^[A-Za-z0-9_-]{3,32}$")
_REGISTER_MAX_REQUESTS = 5
_LOGIN_MAX_REQUESTS = 10
_RATE_LIMIT_WINDOW_SECONDS = 900


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    username: str
    created_at: datetime
    last_login_at: datetime | None

    @field_validator("created_at", "last_login_at", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime | None) -> datetime | None:
        return _as_utc(value) if value is not None else None


class PreferencesOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    lang: Literal["fr", "en"]
    theme: Literal["dark", "light"]
    selected_model_id: int
    updated_at: datetime

    @field_validator("updated_at", mode="after")
    @classmethod
    def _ensure_utc(cls, value: datetime) -> datetime:
        return _as_utc(value)


class AuthResponse(BaseModel):
    user: UserOut
    preferences: PreferencesOut


class RegisterInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: EmailStr
    username: str
    password: str = Field(min_length=10, max_length=128)
    invite_code: str | None = None

    @field_validator("username")
    @classmethod
    def _validate_username(cls, value: str) -> str:
        stripped = value.strip()
        if not _USERNAME_RE.fullmatch(stripped):
            raise ValueError("Username must match ^[A-Za-z0-9_-]{3,32}$")
        return stripped


class LoginInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    identifier: str
    password: str = Field(min_length=1, max_length=128)

    @field_validator("identifier")
    @classmethod
    def _validate_identifier(cls, value: str) -> str:
        stripped = value.strip()
        if not (1 <= len(stripped) <= 254):
            raise ValueError("Identifier must be 1 to 254 characters")
        return stripped


class ChangePasswordInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=10, max_length=128)


class DeleteAccountInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    password: str = Field(min_length=1, max_length=128)


def _auth_response(user: User, preferences: UserPreferences) -> AuthResponse:
    return AuthResponse(
        user=UserOut.model_validate(user),
        preferences=PreferencesOut.model_validate(preferences),
    )


def _ensure_preferences(db: Session, user: User) -> UserPreferences:
    """Return the user's preferences row, creating defaults if missing."""
    preferences = db.get(UserPreferences, user.id)
    if preferences is not None:
        return preferences
    preferences = UserPreferences(user_id=user.id)
    db.add(preferences)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.get(UserPreferences, user.id)
        if existing is None:
            raise
        return existing
    return preferences


@router.get("/config")
def auth_config() -> dict[str, Literal["invite", "open"]]:
    settings = get_settings()
    return {"registration_mode": "invite" if settings.invite_code else "open"}


@router.post(
    "/register",
    status_code=201,
    response_model=AuthResponse,
    dependencies=[Depends(verify_csrf_origin), Depends(require_json_content_type)],
)
def register(
    body: RegisterInput,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthResponse:
    settings = get_settings()
    client_ip = extract_client_ip(request, settings.trusted_proxy_hops)
    if not register_limiter.check(
        f"register:{client_ip}",
        max_requests=_REGISTER_MAX_REQUESTS,
        window_seconds=_RATE_LIMIT_WINDOW_SECONDS,
    ):
        raise HTTPException(status_code=429, detail="Too many requests")

    if settings.invite_code and not hmac.compare_digest(
        (body.invite_code or "").encode("utf-8"),
        settings.invite_code.encode("utf-8"),
    ):
        raise HTTPException(status_code=403, detail="Invalid invite code")

    email = str(body.email).strip().lower()
    username = body.username.strip()
    user = User(
        email=email,
        username=username,
        username_lower=username.lower(),
        password_hash=hash_password(body.password),
    )

    try:
        db.add(user)
        db.flush()
        preferences = UserPreferences(user_id=user.id)
        db.add(preferences)
        _, raw_token = create_user_session(db, user, request.headers.get("user-agent"), settings)
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=409, detail="Email or username already registered") from None

    set_session_cookie(response, raw_token, settings)
    return _auth_response(user, preferences)


@router.post(
    "/login",
    response_model=AuthResponse,
    dependencies=[Depends(verify_csrf_origin), Depends(require_json_content_type)],
)
def login(
    body: LoginInput,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> AuthResponse:
    settings = get_settings()
    client_ip = extract_client_ip(request, settings.trusted_proxy_hops)
    if not login_limiter.check(
        f"login:{client_ip}",
        max_requests=_LOGIN_MAX_REQUESTS,
        window_seconds=_RATE_LIMIT_WINDOW_SECONDS,
    ):
        raise HTTPException(status_code=429, detail="Too many requests")

    ident = body.identifier.lower()
    if "@" in ident:
        stmt = select(User).where(User.email == ident)
    else:
        stmt = select(User).where(User.username_lower == ident)
    user = db.scalar(stmt)

    if user is None or not user.is_active:
        verify_dummy_password(body.password)
        raise HTTPException(status_code=401, detail="Invalid credentials")
    if not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    user.last_login_at = datetime.now(timezone.utc)
    purge_expired_sessions(db)

    # Rotate away any previous cookie presented by this client.
    prior_token = request.cookies.get(settings.cookie_name)
    if prior_token:
        db.execute(
            delete(UserSession)
            .where(UserSession.token_hash == hash_session_token(prior_token))
            .execution_options(synchronize_session="fetch")
        )

    preferences = db.get(UserPreferences, user.id)
    if preferences is None:
        preferences = UserPreferences(user_id=user.id)
        db.add(preferences)

    _, raw_token = create_user_session(db, user, request.headers.get("user-agent"), settings)
    db.commit()

    set_session_cookie(response, raw_token, settings)
    return _auth_response(user, preferences)


@router.post(
    "/logout",
    status_code=204,
    dependencies=[Depends(verify_csrf_origin)],
)
def logout(
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
) -> None:
    settings = get_settings()
    raw_token = request.cookies.get(settings.cookie_name)
    if raw_token:
        db.execute(
            delete(UserSession)
            .where(UserSession.token_hash == hash_session_token(raw_token))
            .execution_options(synchronize_session="fetch")
        )
        db.commit()
    clear_session_cookie(response, settings)


@router.get("/me", response_model=AuthResponse)
def get_me(
    auth: tuple[User, UserSession] = Depends(get_current_session),
    db: Session = Depends(get_db),
) -> AuthResponse:
    user, _ = auth
    preferences = _ensure_preferences(db, user)
    return _auth_response(user, preferences)


@router.post(
    "/change-password",
    status_code=204,
    dependencies=[Depends(verify_csrf_origin), Depends(require_json_content_type)],
)
def change_password(
    body: ChangePasswordInput,
    request: Request,
    response: Response,
    auth: tuple[User, UserSession] = Depends(get_current_session),
    db: Session = Depends(get_db),
) -> None:
    user, _ = auth
    if not verify_password(body.current_password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    settings = get_settings()
    user.password_hash = hash_password(body.new_password)
    db.execute(
        delete(UserSession)
        .where(UserSession.user_id == user.id)
        .execution_options(synchronize_session="fetch")
    )
    _, raw_token = create_user_session(db, user, request.headers.get("user-agent"), settings)
    db.commit()

    set_session_cookie(response, raw_token, settings)


@router.delete(
    "/me",
    status_code=204,
    dependencies=[Depends(verify_csrf_origin), Depends(require_json_content_type)],
)
def delete_me(
    body: DeleteAccountInput,
    response: Response,
    auth: tuple[User, UserSession] = Depends(get_current_session),
    db: Session = Depends(get_db),
) -> None:
    user, _ = auth
    if not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")

    settings = get_settings()
    db.delete(user)
    db.commit()
    clear_session_cookie(response, settings)
