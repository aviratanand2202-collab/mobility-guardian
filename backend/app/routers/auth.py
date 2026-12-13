"""
Authentication, Refresh Rotation, Caregiver Assignment, Device Credential & WS Ticket Endpoints.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from app.config import (
    is_auth_required,
    is_cookie_secure,
    is_dev_simulation_enabled,
    is_public_registration_enabled,
)
from app.db import (
    CaregiverPatientLinkRow,
    PatientDeviceRow,
    RefreshSessionRow,
    UserRow,
    async_session,
)
from app.models import validate_safe_identifier
from app.services.auth_service import (
    ACCESS_TOKEN_TTL_SECONDS,
    REFRESH_COOKIE_NAME,
    REFRESH_TOKEN_TTL_DAYS,
    AuthenticatedActor,
    authorize_patient_access,
    burn_constant_time_password_check,
    create_access_token,
    create_patient_device,
    create_refresh_session,
    enforce_cookie_csrf_origin,
    enforce_https_request,
    get_current_actor,
    hash_opaque_token,
    issue_ws_ticket,
    link_caregiver_patient,
    normalize_email,
    provision_user_account,
    revoke_all_user_sessions,
    rotate_refresh_session,
    verify_password,
)
from app.services.rate_limiter import (
    check_login_rate_limit,
    check_register_rate_limit,
    clear_login_failures,
    record_login_failure,
)
from app.websocket.risk_stream import (
    close_actor_connections,
    close_actor_patient_connections,
)

router = APIRouter()


class RegisterPatientRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str
    password: str = Field(..., min_length=10, max_length=128)
    user_id: Optional[str] = None
    display_name: Optional[str] = Field(None, max_length=80)
    role: Optional[str] = "patient"


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str
    password: str = Field(..., min_length=1, max_length=128)


class WsTicketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: str
    stream: Optional[Literal["risk", "alerts"]] = None


class AssignCaregiverRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    caregiver_email: str
    patient_id: str
    access_level: str = "secondary_caregiver"


class RevokeCaregiverRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    caregiver_id: str
    patient_id: str


class DeviceProvisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: str
    device_name: str = Field(default="Primary Sensor", min_length=1, max_length=80)


def _set_refresh_cookie(response: Response, raw_refresh: str) -> None:
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=raw_refresh,
        max_age=REFRESH_TOKEN_TTL_DAYS * 24 * 3600,
        httponly=True,
        secure=is_cookie_secure(),
        samesite="lax",
        path="/api/auth",
    )


def _clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(
        key=REFRESH_COOKIE_NAME,
        httponly=True,
        secure=is_cookie_secure(),
        samesite="lax",
        path="/api/auth",
    )


async def _assigned_patients_for_caregiver(caregiver_id: str) -> list[dict]:
    async with async_session() as session:
        rows = (
            await session.execute(
                select(CaregiverPatientLinkRow)
                .where(
                    CaregiverPatientLinkRow.caregiver_id == caregiver_id,
                    CaregiverPatientLinkRow.status == "ACTIVE",
                )
                .order_by(CaregiverPatientLinkRow.created_at.asc())
            )
        ).scalars().all()
    return [
        {
            "patient_id": r.patient_id,
            "access_level": r.access_level,
            "relationship": getattr(r, "relationship", None) or "family_member",
            "display_name": getattr(r, "member_display_name", None) or r.patient_id,
        }
        for r in rows
    ]


async def _assigned_patients_for_clinician(clinician_id: str) -> list[dict]:
    from app.db import ClinicianPatientAccessRow

    async with async_session() as session:
        rows = (
            await session.execute(
                select(ClinicianPatientAccessRow)
                .where(
                    ClinicianPatientAccessRow.clinician_id == clinician_id,
                    ClinicianPatientAccessRow.status == "ACTIVE",
                )
                .order_by(ClinicianPatientAccessRow.created_at.asc())
            )
        ).scalars().all()
    return [
        {
            "patient_id": r.patient_id,
            "access_level": "clinician",
            "display_name": r.patient_id,
            "can_read_medical": bool(r.can_read_medical),
            "can_write_clinical": bool(r.can_write_clinical),
            "can_author_plans": bool(r.can_author_plans),
            "can_read_emergency": bool(r.can_read_emergency),
        }
        for r in rows
    ]


@router.get("/capabilities")
async def get_auth_capabilities():
    """Return non-sensitive runtime capability flags (auth enforcement, registration & dev simulator visibility)."""
    return {
        "auth_required": is_auth_required(),
        "dev_simulation_enabled": is_dev_simulation_enabled(),
        "public_registration_enabled": is_public_registration_enabled(),
    }


@router.post("/register", status_code=status.HTTP_201_CREATED)
async def register_patient(request: Request, response: Response, payload: RegisterPatientRequest):
    """
    Public self-registration strictly creates `patient` accounts only when enabled.
    Disabled by default in production (`ALLOW_PUBLIC_REGISTRATION=false`); use `provision_user.py` instead.
    Caregiver and technical roles cannot be self-registered publicly.
    """
    enforce_https_request(request)
    enforce_cookie_csrf_origin(request)
    if not is_public_registration_enabled():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Public registration is disabled. Contact your administrator for account provisioning.",
        )
    check_register_rate_limit(request)
    if (payload.role or "patient").strip().lower() != "patient":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Public registration is restricted to patient accounts only.",
        )

    uid = payload.user_id.strip() if payload.user_id and payload.user_id.strip() else f"patient_{uuid4().hex[:12]}"
    try:
        user = await provision_user_account(
            user_id=uid,
            email=payload.email,
            password=payload.password,
            role="patient",
            display_name=payload.display_name,
        )
    except ValueError as exc:
        msg = str(exc)
        if "already registered" in msg.lower():
            # Prevent unauthenticated account/user_id enumeration via uniform timing & response text.
            burn_constant_time_password_check(payload.password)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to complete registration with the provided details.",
            )
        raise HTTPException(status_code=422, detail=msg)

    access_token, expires_in = create_access_token(user)
    raw_refresh, _ = await create_refresh_session(user.user_id)
    _set_refresh_cookie(response, raw_refresh)

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "user": {
            "user_id": user.user_id,
            "email": user.email,
            "role": user.role,
            "display_name": user.display_name,
            "assigned_patients": [],
        },
    }


@router.post("/login")
async def login(request: Request, response: Response, payload: LoginRequest):
    enforce_https_request(request)
    enforce_cookie_csrf_origin(request)
    raw_email_key = (payload.email or "").strip().lower()
    check_login_rate_limit(request, raw_email_key)
    try:
        norm_email = normalize_email(payload.email)
    except ValueError:
        burn_constant_time_password_check(payload.password)
        record_login_failure(request, raw_email_key)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

    async with async_session() as session:
        user = (
            await session.execute(select(UserRow).where(UserRow.email == norm_email))
        ).scalar_one_or_none()

    if user is None:
        burn_constant_time_password_check(payload.password)
        record_login_failure(request, norm_email)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")

    if not verify_password(payload.password, user.password_hash):
        record_login_failure(request, norm_email)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password.")
    if not user.is_active:
        record_login_failure(request, norm_email)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is disabled.")

    clear_login_failures(request, norm_email)
    access_token, expires_in = create_access_token(user)
    raw_refresh, _ = await create_refresh_session(user.user_id)
    _set_refresh_cookie(response, raw_refresh)

    if user.role == "caregiver":
        assigned = await _assigned_patients_for_caregiver(user.user_id)
    elif user.role == "clinician":
        assigned = await _assigned_patients_for_clinician(user.user_id)
    else:
        assigned = []
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "user": {
            "user_id": user.user_id,
            "email": user.email,
            "role": user.role,
            "display_name": user.display_name,
            "assigned_patients": assigned,
        },
    }


@router.post("/refresh")
async def refresh_session(request: Request, response: Response):
    enforce_https_request(request)
    enforce_cookie_csrf_origin(request, check_fetch_site=True)
    raw_cookie = request.cookies.get(REFRESH_COOKIE_NAME) or ""
    user, next_raw = await rotate_refresh_session(raw_cookie)
    access_token, expires_in = create_access_token(user)
    _set_refresh_cookie(response, next_raw)

    if user.role == "caregiver":
        assigned = await _assigned_patients_for_caregiver(user.user_id)
    elif user.role == "clinician":
        assigned = await _assigned_patients_for_clinician(user.user_id)
    else:
        assigned = []
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": expires_in,
        "user": {
            "user_id": user.user_id,
            "email": user.email,
            "role": user.role,
            "display_name": user.display_name,
            "assigned_patients": assigned,
        },
    }


@router.post("/logout")
async def logout(
    request: Request,
    response: Response,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    enforce_https_request(request)
    enforce_cookie_csrf_origin(request, check_fetch_site=True)
    if not actor.is_legacy_dev:
        await revoke_all_user_sessions(actor.user_id)
        await close_actor_connections(actor.user_id, code=1008, reason="Session logged out")
    else:
        raw_cookie = request.cookies.get(REFRESH_COOKIE_NAME)
        if raw_cookie:
            tok_hash = hash_opaque_token(raw_cookie)
            async with async_session() as session:
                sess = (
                    await session.execute(
                        select(RefreshSessionRow).where(RefreshSessionRow.token_hash == tok_hash)
                    )
                ).scalar_one_or_none()
                if sess:
                    sess.revoked_at = datetime.now(timezone.utc)
                    await session.commit()
    _clear_refresh_cookie(response)
    return {"status": "logged_out"}


@router.get("/me")
async def get_me(actor: AuthenticatedActor = Depends(get_current_actor)):
    if actor.is_legacy_dev:
        assigned = await _assigned_patients_for_caregiver(actor.user_id)
        return {
            "user_id": actor.user_id,
            "role": "caregiver",
            "email": None,
            "assigned_patients": assigned,
            "legacy_dev_mode": True,
        }
    if actor.role == "caregiver":
        assigned = await _assigned_patients_for_caregiver(actor.user_id)
    elif actor.role == "clinician":
        assigned = await _assigned_patients_for_clinician(actor.user_id)
    else:
        assigned = []
    return {
        "user_id": actor.user_id,
        "role": actor.role,
        "email": actor.email,
        "assigned_patients": assigned,
    }


@router.post("/ws-ticket")
async def create_ws_ticket(
    payload: WsTicketRequest,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    if actor.is_legacy_dev:
        return {"ticket": "__legacy_dev__", "expires_in": 30}
    ticket, expires_in = await issue_ws_ticket(actor, payload.patient_id, stream=payload.stream)
    return {"ticket": ticket, "expires_in": expires_in}


@router.get("/caregivers/{patient_id}")
async def list_patient_caregivers(
    patient_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """List assigned active primary & secondary caregivers for a patient."""
    safe_patient = validate_safe_identifier(patient_id, "patient_id")
    access_level = await authorize_patient_access(actor, safe_patient, action="read_patient_data")
    can_view_emails = bool(actor.is_legacy_dev or access_level == "primary_guardian")

    async with async_session() as session:
        rows = (
            await session.execute(
                select(CaregiverPatientLinkRow, UserRow)
                .join(UserRow, UserRow.user_id == CaregiverPatientLinkRow.caregiver_id)
                .where(
                    CaregiverPatientLinkRow.patient_id == safe_patient,
                    CaregiverPatientLinkRow.status == "ACTIVE",
                    UserRow.is_active == True,  # noqa: E712
                )
                .order_by(
                    (CaregiverPatientLinkRow.access_level == "primary_guardian").desc(),
                    CaregiverPatientLinkRow.created_at.asc(),
                )
            )
        ).all()

    return [
        {
            "caregiver_id": link.caregiver_id,
            "patient_id": link.patient_id,
            "display_name": user.display_name or user.user_id,
            "email": user.email if can_view_emails else None,
            "access_level": link.access_level,
            "status": link.status,
            "created_at": link.created_at.isoformat() if link.created_at else None,
        }
        for link, user in rows
    ]


@router.post("/caregivers/assign")
async def assign_caregiver(
    payload: AssignCaregiverRequest,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """Primary guardian assigns a secondary caregiver (never elevates self/public)."""
    safe_patient = validate_safe_identifier(payload.patient_id, "patient_id")
    await authorize_patient_access(actor, safe_patient, action="manage_safety")
    if payload.access_level != "secondary_caregiver":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only secondary_caregiver assignments may be delegated via API.",
        )
    try:
        norm_email = normalize_email(payload.caregiver_email)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    async with async_session() as session:
        cg = (
            await session.execute(select(UserRow).where(UserRow.email == norm_email))
        ).scalar_one_or_none()
    if cg is None or cg.role != "caregiver" or not cg.is_active:
        raise HTTPException(status_code=404, detail="Target caregiver account not found.")

    try:
        link = await link_caregiver_patient(
            caregiver_id=cg.user_id,
            patient_id=safe_patient,
            access_level="secondary_caregiver",
            granted_by=actor.user_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    return {
        "status": "assigned",
        "caregiver_id": link.caregiver_id,
        "patient_id": link.patient_id,
        "access_level": link.access_level,
    }


@router.post("/caregivers/revoke")
async def revoke_caregiver(
    payload: RevokeCaregiverRequest,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """Primary guardian revokes a secondary caregiver assignment and closes their WebSockets."""
    safe_patient = validate_safe_identifier(payload.patient_id, "patient_id")
    safe_cg = validate_safe_identifier(payload.caregiver_id, "caregiver_id")
    await authorize_patient_access(actor, safe_patient, action="manage_safety")

    if safe_cg == actor.user_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Primary guardian cannot self-revoke via delegate endpoint.",
        )

    async with async_session() as session:
        link = (
            await session.execute(
                select(CaregiverPatientLinkRow).where(
                    CaregiverPatientLinkRow.caregiver_id == safe_cg,
                    CaregiverPatientLinkRow.patient_id == safe_patient,
                    CaregiverPatientLinkRow.status == "ACTIVE",
                )
            )
        ).scalar_one_or_none()
        if link is None:
            raise HTTPException(status_code=404, detail="Active caregiver assignment not found.")
        if link.access_level == "primary_guardian":
            raise HTTPException(status_code=403, detail="Cannot revoke primary guardian assignment via API.")
        link.status = "REVOKED"
        link.revoked_at = datetime.now(timezone.utc)
        await session.commit()

    await close_actor_patient_connections(safe_cg, safe_patient, code=1008, reason="Caregiver access revoked")
    return {"status": "revoked", "caregiver_id": safe_cg, "patient_id": safe_patient}


@router.post("/devices", status_code=status.HTTP_201_CREATED)
async def provision_device(
    payload: DeviceProvisionRequest,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """Primary guardian issues an individual, revocable device token bound to a single patient."""
    safe_patient = validate_safe_identifier(payload.patient_id, "patient_id")
    await authorize_patient_access(actor, safe_patient, action="manage_safety")
    row, raw_token = await create_patient_device(
        patient_id=safe_patient,
        device_name=payload.device_name,
        created_by=actor.user_id,
    )
    from app.services.audit_service import record_audit_event

    await record_audit_event(
        patient_id=safe_patient,
        actor_id="legacy_dev" if actor.is_legacy_dev else actor.user_id,
        actor_role="legacy_dev" if actor.is_legacy_dev else actor.role,
        action="DEVICE_PROVISIONED",
        entity_type="patient_device",
        entity_id=row.device_id,
    )
    return {
        "device_id": row.device_id,
        "patient_id": row.patient_id,
        "device_name": row.device_name,
        "status": row.status,
        "device_token": raw_token,
        "created_at": row.created_at.isoformat(),
    }


@router.get("/devices/{patient_id}")
async def list_patient_devices(
    patient_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_patient = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_patient, action="read_patient_data")
    async with async_session() as session:
        rows = (
            await session.execute(
                select(PatientDeviceRow)
                .where(PatientDeviceRow.patient_id == safe_patient)
                .order_by(PatientDeviceRow.created_at.desc())
            )
        ).scalars().all()
    return [
        {
            "device_id": r.device_id,
            "patient_id": r.patient_id,
            "device_name": r.device_name,
            "status": r.status,
            "last_seen_at": r.last_seen_at.isoformat() if r.last_seen_at else None,
            "created_at": r.created_at.isoformat(),
            "revoked_at": r.revoked_at.isoformat() if r.revoked_at else None,
        }
        for r in rows
    ]


@router.post("/devices/{device_id}/revoke")
async def revoke_device(
    device_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_dev = validate_safe_identifier(device_id, "device_id")
    async with async_session() as session:
        row = (
            await session.execute(select(PatientDeviceRow).where(PatientDeviceRow.device_id == safe_dev))
        ).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=404, detail="Device not found.")
        await authorize_patient_access(actor, row.patient_id, action="manage_safety")
        row.status = "REVOKED"
        row.revoked_at = datetime.now(timezone.utc)
        from app.services.audit_service import record_audit_event

        await record_audit_event(
            patient_id=row.patient_id,
            actor_id="legacy_dev" if actor.is_legacy_dev else actor.user_id,
            actor_role="legacy_dev" if actor.is_legacy_dev else actor.role,
            action="DEVICE_REVOKED",
            entity_type="patient_device",
            entity_id=row.device_id,
            session=session,
        )
        await session.commit()
    return {"status": "revoked", "device_id": row.device_id, "patient_id": row.patient_id}
