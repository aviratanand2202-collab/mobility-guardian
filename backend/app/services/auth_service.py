"""
Centralized Authentication, Password Hashing, JWT, Refresh Session,
Caregiver-Patient Ownership, Device Credential & RBAC Enforcement Service.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import secrets
from typing import Literal, Optional
from uuid import uuid4

from argon2 import PasswordHasher
from argon2.exceptions import Argon2Error
from fastapi import HTTPException, Request, status
import jwt
from sqlalchemy import select, update

from app.config import (
    get_cors_allowed_origins,
    get_jwt_secret,
    get_trusted_proxy_ips,
    get_ws_allowed_origins,
    is_auth_required,
    is_https_enforced,
    is_production,
)
from app.db import (
    CaregiverPatientLinkRow,
    ClinicianPatientAccessRow,
    PatientDeviceRow,
    RefreshSessionRow,
    UserRow,
    WsTicketRow,
    async_session,
)
from app.models import validate_safe_identifier

VALID_HUMAN_ROLES = frozenset({"patient", "caregiver", "clinician", "technical"})
VALID_CAREGIVER_LEVELS = frozenset({"primary_guardian", "secondary_caregiver"})
REFRESH_COOKIE_NAME = "mg_refresh_token"
DEVICE_TOKEN_PREFIX = "mgd_"
ACCESS_TOKEN_TTL_SECONDS = 15 * 60
REFRESH_TOKEN_TTL_DAYS = 7
WS_TICKET_TTL_SECONDS = 30
_JWT_ISSUER = "mobility-guardian"
_JWT_AUDIENCE = "mobility-guardian-api"

_PASSWORD_HASHER = PasswordHasher()
_DUMMY_PASSWORD_HASH = _PASSWORD_HASHER.hash("MobilityGuardianDummyConstantTimeCheck!2026")

AccessAction = Literal[
    "read_patient_data",
    "read_consent",
    "dismiss_alert",
    "manage_safety",
    "manage_consent",
    "read_medical",
    "write_clinical",
    "author_plans",
    "read_emergency",
]


@dataclass(frozen=True)
class AuthenticatedActor:
    user_id: str
    role: str  # "patient" | "caregiver" | "technical" | "legacy_dev"
    email: Optional[str] = None
    token_version: int = 1
    is_legacy_dev: bool = False


def hash_password(plain_password: str) -> str:
    """Hash a password using Argon2id."""
    if not isinstance(plain_password, str) or len(plain_password) < 10:
        raise ValueError("Password must be at least 10 characters.")
    return _PASSWORD_HASHER.hash(plain_password)


def verify_password(plain_password: str, stored_hash: str) -> bool:
    """Verify plaintext password against stored Argon2id hash."""
    try:
        return bool(_PASSWORD_HASHER.verify(stored_hash, plain_password))
    except Argon2Error:
        return False


def burn_constant_time_password_check(plain_password: str) -> None:
    """Execute a dummy Argon2id verification so non-existent account checks match timing."""
    verify_password(plain_password or "dummy_password_padding", _DUMMY_PASSWORD_HASH)


def hash_opaque_token(token: str) -> str:
    """Deterministic SHA-256 hex digest for high-entropy bearer/refresh/ticket tokens."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def normalize_email(email: str) -> str:
    cleaned = (email or "").strip().lower()
    if not cleaned or "@" not in cleaned or len(cleaned) > 254:
        raise ValueError("Valid email address is required.")
    local, _, domain = cleaned.partition("@")
    if not local or "." not in domain or any(ch.isspace() for ch in cleaned):
        raise ValueError("Valid email address is required.")
    return cleaned


def _normalize_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_request_https(conn: object) -> bool:
    """Return True if HTTP/WebSocket connection arrived via HTTPS/WSS or a trusted reverse proxy."""
    direct_scheme = (getattr(getattr(conn, "url", None), "scheme", None) or "").lower()
    if direct_scheme in ("https", "wss"):
        return True
    peer_ip = (getattr(getattr(conn, "client", None), "host", None) or "").strip()
    if peer_ip and peer_ip in get_trusted_proxy_ips():
        headers = getattr(conn, "headers", None) or {}
        forwarded = (headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        return forwarded in ("https", "wss")
    return False


def enforce_https_request(request: Request) -> None:
    """Fail closed if HTTPS transport is required and request used plaintext HTTP."""
    if not is_https_enforced():
        return
    if not is_request_https(request):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="HTTPS is required for authenticated API requests in production.",
        )


def enforce_cookie_csrf_origin(request: Request, *, check_fetch_site: bool = False) -> None:
    """Defense-in-depth CSRF check for cookie-bearing auth routes via Origin & Sec-Fetch-Site."""
    origin = (request.headers.get("origin") or "").strip().rstrip("/")
    if origin:
        try:
            allowed = get_cors_allowed_origins()
        except RuntimeError:
            allowed = []
        if origin not in allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cross-origin authentication request rejected.",
            )
    if check_fetch_site:
        fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
        if fetch_site == "cross-site":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cross-site refresh request rejected.",
            )


def validate_origin_header(origin: Optional[str], *, allowed_origins: list[str]) -> bool:
    """Validate browser Origin against explicit allowlist when present (or mandatory in production)."""
    norm_origin = (origin or "").strip().rstrip("/")
    if not norm_origin:
        return not is_production()
    return norm_origin in allowed_origins


def create_access_token(user: UserRow) -> tuple[str, int]:
    """Mint a short-lived signed JWT bound to user identity, role, and token_version."""
    now = datetime.now(timezone.utc)
    exp = now + timedelta(seconds=ACCESS_TOKEN_TTL_SECONDS)
    payload = {
        "sub": user.user_id,
        "role": user.role,
        "email": user.email,
        "tv": int(user.token_version),
        "jti": uuid4().hex,
        "iss": _JWT_ISSUER,
        "aud": _JWT_AUDIENCE,
        "iat": int(now.timestamp()),
        "exp": int(exp.timestamp()),
    }
    token = jwt.encode(payload, get_jwt_secret(), algorithm="HS256")
    return token, ACCESS_TOKEN_TTL_SECONDS


async def decode_and_verify_access_token(token: str) -> AuthenticatedActor:
    """Verify JWT signature, claims, expiry, active user status, and token_version."""
    try:
        payload = jwt.decode(
            token,
            get_jwt_secret(),
            algorithms=["HS256"],
            issuer=_JWT_ISSUER,
            audience=_JWT_AUDIENCE,
            options={"require": ["sub", "role", "tv", "iss", "aud", "exp", "iat", "jti"]},
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Access token expired.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid access token.")

    sub = payload.get("sub")
    role = payload.get("role")
    tv = payload.get("tv")
    if not isinstance(sub, str) or role not in VALID_HUMAN_ROLES or not isinstance(tv, int):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token claims.")

    async with async_session() as session:
        user = (
            await session.execute(select(UserRow).where(UserRow.user_id == sub))
        ).scalar_one_or_none()

    if user is None or not user.is_active:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account inactive or not found.")
    if int(user.token_version) != int(tv) or user.role != role:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has been revoked.")

    return AuthenticatedActor(
        user_id=user.user_id,
        role=user.role,
        email=user.email,
        token_version=int(user.token_version),
        is_legacy_dev=False,
    )


def _extract_bearer_token(request: Request) -> Optional[str]:
    auth_header = request.headers.get("authorization") or ""
    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


async def get_current_actor(request: Request) -> AuthenticatedActor:
    """Resolve authenticated human actor from Bearer JWT, or reject unauthenticated requests."""
    enforce_https_request(request)
    bearer = _extract_bearer_token(request)
    if bearer is not None:
        if bearer.startswith(DEVICE_TOKEN_PREFIX):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Device credentials cannot access human APIs.",
            )
        return await decode_and_verify_access_token(bearer)

    if not is_auth_required():
        return AuthenticatedActor(user_id="__legacy_dev__", role="legacy_dev", is_legacy_dev=True)

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required.",
        headers={"WWW-Authenticate": "Bearer"},
    )


async def authenticate_telemetry_caller(request: Request, target_patient_id: str) -> AuthenticatedActor:
    """
    Authorize POST /api/telemetry/ingest caller:
    - Requires an individual, ACTIVE patient device credential (`mgd_...`) bound to `target_patient_id`.
    - Rejects human JWTs (`patient`, `caregiver`, `technical`), revoked tokens, and unassigned devices.
    """
    enforce_https_request(request)
    bearer = _extract_bearer_token(request)
    if bearer is None:
        if not is_auth_required():
            return AuthenticatedActor(user_id="__legacy_dev__", role="legacy_dev", is_legacy_dev=True)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Patient device credential required.",
        )

    if not bearer.startswith(DEVICE_TOKEN_PREFIX):
        # Validate human JWT only to distinguish invalid/expired (401) from wrong credential type (403)
        await decode_and_verify_access_token(bearer)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Individual patient-bound device credential required for telemetry ingestion.",
        )

    tok_hash = hash_opaque_token(bearer)
    now = datetime.now(timezone.utc)
    async with async_session() as session:
        dev = (
            await session.execute(
                select(PatientDeviceRow).where(PatientDeviceRow.token_hash == tok_hash)
            )
        ).scalar_one_or_none()
        if dev is None or dev.status != "ACTIVE":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or revoked device credential.",
            )
        if dev.patient_id != target_patient_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Device credential is not authorized for this patient.",
            )
        dev.last_seen_at = now
        await session.commit()
    return AuthenticatedActor(user_id=dev.patient_id, role="patient", is_legacy_dev=False)


async def authorize_patient_access(
    actor: Optional[AuthenticatedActor],
    patient_id: str,
    *,
    action: AccessAction,
) -> Optional[str]:
    """
    Enforce role & server-side caregiver-patient ownership permissions.
    Returns effective caregiver access_level ("primary_guardian" | "secondary_caregiver")
    or None for patient self / legacy dev.
    """
    if not isinstance(actor, AuthenticatedActor):
        if is_auth_required():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
            )
        return "primary_guardian"

    if actor.is_legacy_dev:
        return "primary_guardian"

    if actor.role == "technical":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Technical users are restricted from accessing patient personal/location/medical data.",
        )

    if actor.role == "patient":
        if actor.user_id != patient_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Patients may only access their own records.",
            )
        if action in ("read_patient_data", "read_consent", "manage_consent"):
            return None
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Action requires an assigned caregiver.",
        )

    if actor.role == "clinician":
        async with async_session() as session:
            c_link = (
                await session.execute(
                    select(ClinicianPatientAccessRow).where(
                        ClinicianPatientAccessRow.clinician_id == actor.user_id,
                        ClinicianPatientAccessRow.patient_id == patient_id,
                        ClinicianPatientAccessRow.status == "ACTIVE",
                    )
                )
            ).scalar_one_or_none()
        if c_link is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Clinician is not assigned to this patient.",
            )
        if action in ("read_medical", "read_patient_data") and c_link.can_read_medical:
            return "clinician"
        if action == "write_clinical" and c_link.can_write_clinical:
            return "clinician"
        if action == "author_plans" and c_link.can_author_plans:
            return "clinician"
        if action == "read_emergency" and c_link.can_read_emergency:
            return "clinician"
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Clinician lacks permission for this action (no guardian, consent, or device-admin privileges).",
        )

    if actor.role == "caregiver":
        async with async_session() as session:
            link = (
                await session.execute(
                    select(CaregiverPatientLinkRow).where(
                        CaregiverPatientLinkRow.caregiver_id == actor.user_id,
                        CaregiverPatientLinkRow.patient_id == patient_id,
                        CaregiverPatientLinkRow.status == "ACTIVE",
                    )
                )
            ).scalar_one_or_none()
        if link is None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Caregiver is not assigned to this patient.",
            )
        level = link.access_level
        if action in ("read_patient_data", "read_consent", "dismiss_alert", "read_medical", "read_emergency"):
            if level in VALID_CAREGIVER_LEVELS:
                return level
        if action in ("manage_safety", "manage_consent", "write_clinical", "author_plans"):
            if level == "primary_guardian":
                return level
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Action requires primary_guardian authorization.",
            )
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden.")

    raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden.")


async def create_refresh_session(user_id: str) -> tuple[str, RefreshSessionRow]:
    raw_token = secrets.token_urlsafe(48)
    now = datetime.now(timezone.utc)
    row = RefreshSessionRow(
        session_id=uuid4().hex,
        user_id=user_id,
        token_hash=hash_opaque_token(raw_token),
        expires_at=now + timedelta(days=REFRESH_TOKEN_TTL_DAYS),
        revoked_at=None,
        created_at=now,
    )
    async with async_session() as session:
        session.add(row)
        await session.commit()
    return raw_token, row


async def rotate_refresh_session(raw_token: str) -> tuple[UserRow, str]:
    """Validate & rotate refresh token with reuse detection."""
    if not raw_token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Missing refresh token.")
    now = datetime.now(timezone.utc)
    tok_hash = hash_opaque_token(raw_token)

    async with async_session() as session:
        row = (
            await session.execute(
                select(RefreshSessionRow).where(RefreshSessionRow.token_hash == tok_hash)
            )
        ).scalar_one_or_none()

        if row is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid refresh session.")

        if row.revoked_at is not None:
            # Refresh token replay detected: revoke all sessions, bump token_version, close live WS
            await session.execute(
                update(RefreshSessionRow)
                .where(
                    RefreshSessionRow.user_id == row.user_id,
                    RefreshSessionRow.revoked_at.is_(None),
                )
                .values(revoked_at=now)
            )
            await session.execute(
                update(UserRow)
                .where(UserRow.user_id == row.user_id)
                .values(token_version=UserRow.token_version + 1)
            )
            await session.commit()
            from app.websocket.risk_stream import close_actor_connections

            await close_actor_connections(row.user_id, code=1008, reason="Refresh session compromised")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Refresh session compromised and revoked.",
            )

        exp = _normalize_utc(row.expires_at)
        if exp is None or now > exp:
            row.revoked_at = now
            await session.commit()
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh session expired.")

        user = (
            await session.execute(select(UserRow).where(UserRow.user_id == row.user_id))
        ).scalar_one_or_none()
        if user is None or not user.is_active:
            row.revoked_at = now
            await session.commit()
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account inactive.")

        # Rotate atomically: mark old session revoked and insert replacement
        upd = await session.execute(
            update(RefreshSessionRow)
            .where(
                RefreshSessionRow.session_id == row.session_id,
                RefreshSessionRow.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )
        if upd.rowcount != 1:
            await session.rollback()
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh session already used.")

        next_raw = secrets.token_urlsafe(48)
        next_row = RefreshSessionRow(
            session_id=uuid4().hex,
            user_id=user.user_id,
            token_hash=hash_opaque_token(next_raw),
            expires_at=now + timedelta(days=REFRESH_TOKEN_TTL_DAYS),
            revoked_at=None,
            created_at=now,
        )
        session.add(next_row)
        await session.commit()
        return user, next_raw


async def revoke_all_user_sessions(user_id: str) -> None:
    """Invalidate refresh sessions and all outstanding access JWTs for `user_id`."""
    now = datetime.now(timezone.utc)
    async with async_session() as session:
        await session.execute(
            update(RefreshSessionRow)
            .where(
                RefreshSessionRow.user_id == user_id,
                RefreshSessionRow.revoked_at.is_(None),
            )
            .values(revoked_at=now)
        )
        await session.execute(
            update(UserRow)
            .where(UserRow.user_id == user_id)
            .values(token_version=UserRow.token_version + 1)
        )
        await session.commit()


async def issue_ws_ticket(
    actor: AuthenticatedActor,
    target_patient_id: str,
    *,
    stream: Optional[str] = None,
) -> tuple[str, int]:
    """Issue a single-use short-lived ticket bound to actor, patient, and optional stream."""
    safe_patient = validate_safe_identifier(target_patient_id, "patient_id")
    await authorize_patient_access(actor, safe_patient, action="read_patient_data")

    if not actor.is_legacy_dev:
        from app.routers.consent import is_consented

        if not await is_consented(safe_patient):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Consent not granted for this patient.",
            )

    raw_ticket = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    row = WsTicketRow(
        ticket_hash=hash_opaque_token(raw_ticket),
        actor_id=actor.user_id,
        actor_role=actor.role,
        target_patient_id=safe_patient,
        stream=stream,
        token_version=actor.token_version,
        expires_at=now + timedelta(seconds=WS_TICKET_TTL_SECONDS),
        used_at=None,
        created_at=now,
    )
    async with async_session() as session:
        session.add(row)
        await session.commit()
    return raw_ticket, WS_TICKET_TTL_SECONDS


async def consume_ws_ticket(
    raw_ticket: str,
    target_patient_id: str,
    *,
    stream: Optional[str] = None,
) -> Optional[AuthenticatedActor]:
    """Atomically claim a single-use WebSocket ticket and re-verify current DB authorization."""
    if not raw_ticket:
        return None
    now = datetime.now(timezone.utc)
    tok_hash = hash_opaque_token(raw_ticket)

    async with async_session() as session:
        conditions = [
            WsTicketRow.ticket_hash == tok_hash,
            WsTicketRow.target_patient_id == target_patient_id,
            WsTicketRow.used_at.is_(None),
            WsTicketRow.expires_at > now,
        ]
        if stream is not None:
            conditions.append((WsTicketRow.stream.is_(None)) | (WsTicketRow.stream == stream))
        upd = await session.execute(
            update(WsTicketRow)
            .where(*conditions)
            .values(used_at=now)
        )
        if upd.rowcount != 1:
            await session.rollback()
            return None
        ticket = (
            await session.execute(select(WsTicketRow).where(WsTicketRow.ticket_hash == tok_hash))
        ).scalar_one()
        user = (
            await session.execute(select(UserRow).where(UserRow.user_id == ticket.actor_id))
        ).scalar_one_or_none()
        await session.commit()

    if user is None or not user.is_active or int(user.token_version) != int(ticket.token_version):
        return None

    actor = AuthenticatedActor(
        user_id=user.user_id,
        role=user.role,
        email=user.email,
        token_version=int(user.token_version),
        is_legacy_dev=False,
    )
    try:
        await authorize_patient_access(actor, target_patient_id, action="read_patient_data")
    except HTTPException:
        return None
    return actor


async def provision_user_account(
    *,
    user_id: str,
    email: str,
    password: str,
    role: str,
    display_name: Optional[str] = None,
) -> UserRow:
    """Server-side provisioning helper (never exposed directly for privileged roles on public signup)."""
    safe_uid = validate_safe_identifier(user_id, "user_id")
    norm_email = normalize_email(email)
    if role not in VALID_HUMAN_ROLES:
        raise ValueError(f"Unsupported role: {role!r}")
    pw_hash = hash_password(password)
    now = datetime.now(timezone.utc)

    async with async_session() as session:
        existing_email = (
            await session.execute(select(UserRow).where(UserRow.email == norm_email))
        ).scalar_one_or_none()
        if existing_email is not None:
            raise ValueError("Email already registered.")
        existing_id = (
            await session.execute(select(UserRow).where(UserRow.user_id == safe_uid))
        ).scalar_one_or_none()
        if existing_id is not None:
            raise ValueError("User ID already registered.")

        row = UserRow(
            user_id=safe_uid,
            email=norm_email,
            password_hash=pw_hash,
            role=role,
            display_name=(display_name.strip() if display_name and display_name.strip() else None),
            is_active=True,
            token_version=1,
            created_at=now,
        )
        session.add(row)
        await session.commit()
        return row


async def link_caregiver_patient(
    *,
    caregiver_id: str,
    patient_id: str,
    access_level: str = "primary_guardian",
    granted_by: Optional[str] = None,
    relationship: Optional[str] = None,
    member_display_name: Optional[str] = None,
    allow_legacy_dev: bool = False,
) -> CaregiverPatientLinkRow:
    """Create or update an active caregiver-patient ownership link, enforcing at most one active primary guardian."""
    safe_cg = validate_safe_identifier(caregiver_id, "caregiver_id")
    safe_pat = validate_safe_identifier(patient_id, "patient_id")
    if access_level not in VALID_CAREGIVER_LEVELS:
        raise ValueError(f"Invalid access_level: {access_level!r}")

    clean_rel = (relationship or "").strip()[:60] or None
    clean_label = (member_display_name or "").strip()[:80] or None
    now = datetime.now(timezone.utc)
    async with async_session() as session:
        is_legacy_actor = allow_legacy_dev and safe_cg == "__legacy_dev__" and not is_auth_required()
        if not is_legacy_actor:
            cg_user = (
                await session.execute(select(UserRow).where(UserRow.user_id == safe_cg))
            ).scalar_one_or_none()
            if cg_user is None or cg_user.role != "caregiver" or not cg_user.is_active:
                raise ValueError("Target account must be an active caregiver.")

        if access_level == "primary_guardian":
            other_primary = (
                await session.execute(
                    select(CaregiverPatientLinkRow).where(
                        CaregiverPatientLinkRow.patient_id == safe_pat,
                        CaregiverPatientLinkRow.access_level == "primary_guardian",
                        CaregiverPatientLinkRow.status == "ACTIVE",
                        CaregiverPatientLinkRow.caregiver_id != safe_cg,
                    )
                )
            ).scalar_one_or_none()
            if other_primary is not None:
                raise ValueError(f"Patient '{safe_pat}' already has an active primary guardian.")

        existing = (
            await session.execute(
                select(CaregiverPatientLinkRow).where(
                    CaregiverPatientLinkRow.caregiver_id == safe_cg,
                    CaregiverPatientLinkRow.patient_id == safe_pat,
                )
            )
        ).scalar_one_or_none()

        if existing is not None:
            existing.access_level = access_level
            existing.status = "ACTIVE"
            existing.granted_by = granted_by
            existing.revoked_at = None
            if clean_rel is not None:
                existing.relationship = clean_rel
            if clean_label is not None:
                existing.member_display_name = clean_label
            row = existing
        else:
            row = CaregiverPatientLinkRow(
                caregiver_id=safe_cg,
                patient_id=safe_pat,
                access_level=access_level,
                status="ACTIVE",
                relationship=clean_rel or "family_member",
                member_display_name=clean_label,
                granted_by=granted_by,
                created_at=now,
            )
            session.add(row)

        await session.commit()
        return row


async def create_patient_device(
    *,
    patient_id: str,
    device_name: str,
    created_by: Optional[str] = None,
) -> tuple[PatientDeviceRow, str]:
    """Provision an individual revocable bearer credential bound to `patient_id`."""
    safe_pat = validate_safe_identifier(patient_id, "patient_id")
    raw_token = f"{DEVICE_TOKEN_PREFIX}{secrets.token_urlsafe(32)}"
    now = datetime.now(timezone.utc)
    row = PatientDeviceRow(
        device_id=f"dev_{uuid4().hex[:12]}",
        patient_id=safe_pat,
        device_name=(device_name or "Primary Sensor").strip()[:80] or "Primary Sensor",
        token_hash=hash_opaque_token(raw_token),
        status="ACTIVE",
        created_by=created_by,
        created_at=now,
    )
    async with async_session() as session:
        session.add(row)
        await session.commit()
    return row, raw_token
