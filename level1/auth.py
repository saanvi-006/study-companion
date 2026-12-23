"""Authentication, JWT management, rate limiting, and per-user data isolation."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta
from typing import Annotated, TypeVar
from uuid import uuid4

import jwt
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher
from sqlalchemy import select
from sqlalchemy.orm import Session

from config import Settings
from models import User, UserSettings, get_db
from schemas import LoginRequest, MessageResponse, SignupRequest, TokenResponse, UserOut

ModelT = TypeVar("ModelT")

_password_hasher = PasswordHash((Argon2Hasher(),))
_bearer_scheme = HTTPBearer(auto_error=False)
_JWT_ALGORITHM = "HS256"


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using Argon2."""
    return _password_hasher.hash(plain_password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against its stored Argon2 hash."""
    return _password_hasher.verify(plain_password, password_hash)


class TokenRevocationStore:
    """In-memory JTI revocation list with automatic expiry pruning."""

    def __init__(self) -> None:
        self._revoked: dict[str, float] = {}

    def revoke(self, jti: str, expires_at_ts: float) -> None:
        self._prune()
        self._revoked[jti] = expires_at_ts

    def is_revoked(self, jti: str) -> bool:
        self._prune()
        return jti in self._revoked

    def _prune(self) -> None:
        now = time.time()
        expired = [token_id for token_id, exp in self._revoked.items() if exp <= now]
        for token_id in expired:
            del self._revoked[token_id]


class SlidingWindowRateLimiter:
    """Simple per-key sliding-window rate limiter (60-second window)."""

    def __init__(self, window_seconds: int = 60) -> None:
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, limit: int) -> None:
        """Record a hit or raise HTTP 429 if the window limit is exceeded."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._hits[key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please wait a minute and try again.",
            )
        bucket.append(now)


def create_access_token(user_id: str, settings: Settings) -> tuple[str, int]:
    """Create a signed JWT access token and return (token, expires_in_seconds)."""
    now = datetime.now(UTC)
    expires_delta = timedelta(minutes=settings.access_token_expire_minutes)
    exp = now + expires_delta
    payload = {
        "sub": user_id,
        "jti": str(uuid4()),
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, settings.secret_key, algorithm=_JWT_ALGORITHM)
    return token, int(expires_delta.total_seconds())


def decode_access_token(token: str, settings: Settings) -> dict:
    """Decode and validate a JWT access token."""
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[_JWT_ALGORITHM])
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session expired. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc

    if not payload.get("sub") or not payload.get("jti"):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


def _get_settings(request: Request) -> Settings:
    return request.app.state.settings


def _get_client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def rate_limit_auth(request: Request) -> None:
    """Enforce per-IP rate limiting on authentication endpoints."""
    settings: Settings = request.app.state.settings
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    ip = _get_client_ip(request)
    limiter.check(f"auth:{ip}", settings.rate_limit_auth_per_min)


def get_current_token_payload(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer_scheme)],
    settings: Annotated[Settings, Depends(_get_settings)],
) -> dict:
    """Validate Bearer token and check revocation list."""
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    payload = decode_access_token(credentials.credentials, settings)
    revocations: TokenRevocationStore = request.app.state.token_revocations
    if revocations.is_revoked(payload["jti"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session has been logged out. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return payload


def get_current_user(
    payload: Annotated[dict, Depends(get_current_token_payload)],
    db: Annotated[Session, Depends(get_db)],
) -> User:
    """Load the authenticated user or raise 401."""
    user = db.get(User, payload["sub"])
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def rate_limit_ai(
    request: Request,
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    """Enforce per-user rate limiting on AI endpoints and return the user."""
    settings: Settings = request.app.state.settings
    limiter: SlidingWindowRateLimiter = request.app.state.rate_limiter
    limiter.check(f"ai:{current_user.id}", settings.rate_limit_ai_per_min)
    return current_user


def require_owner(
    db: Session,
    model_cls: type[ModelT],
    record_id: str,
    user_id: str,
    not_found_detail: str = "Resource not found.",
) -> ModelT:
    """Fetch a record scoped strictly by id and user_id, raising 404 otherwise."""
    stmt = select(model_cls).where(
        model_cls.id == record_id,  # type: ignore[attr-defined]
        model_cls.user_id == user_id,  # type: ignore[attr-defined]
    )
    record = db.scalar(stmt)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=not_found_detail)
    return record


router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post(
    "/signup",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_auth)],
)
def signup(
    body: SignupRequest,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
) -> TokenResponse:
    existing = db.scalar(select(User).where(User.email == body.email))
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    user = User(
        email=body.email,
        password_hash=hash_password(body.password),
        display_name=body.display_name,
    )
    db.add(user)
    db.flush()
    db.add(UserSettings(user_id=user.id))
    db.commit()
    db.refresh(user)

    token, expires_in = create_access_token(user.id, request.app.state.settings)
    return TokenResponse(
        access_token=token,
        expires_in=expires_in,
        user=UserOut.model_validate(user),
    )


@router.post(
    "/login",
    response_model=TokenResponse,
    dependencies=[Depends(rate_limit_auth)],
)
def login(
    body: LoginRequest,
    request: Request,
    db: Annotated[Session, Depends(get_db)],
) -> TokenResponse:
    user = db.scalar(select(User).where(User.email == body.email))
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token, expires_in = create_access_token(user.id, request.app.state.settings)
    return TokenResponse(
        access_token=token,
        expires_in=expires_in,
        user=UserOut.model_validate(user),
    )


@router.post("/logout", response_model=MessageResponse)
def logout(
    request: Request,
    payload: Annotated[dict, Depends(get_current_token_payload)],
    _user: Annotated[User, Depends(get_current_user)],
) -> MessageResponse:
    revocations: TokenRevocationStore = request.app.state.token_revocations
    revocations.revoke(payload["jti"], float(payload["exp"]))
    return MessageResponse(detail="Logged out successfully.")


@router.get("/me", response_model=UserOut)
def get_me(current_user: Annotated[User, Depends(get_current_user)]) -> UserOut:
    return UserOut.model_validate(current_user)
