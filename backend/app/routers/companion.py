"""
Trusted Companion Mode endpoints.

Requirements & Privacy Architecture:
1. Caregiver creates an expiring companion invitation link for an authorized patient.
2. The invited companion explicitly consents to temporary location sharing before joining.
3. Companion does NOT become a permanent family member; personal ID is NEVER exposed
   on the caregiver dashboard (a privacy-preserving alias like "Trusted Companion" is used).
4. Timestamped companion location updates are verified against patient location to produce:
   - "With Companion" (distance <= threshold)
   - "Separated" (distance > threshold)
   - "Accompaniment Unverified" (missing, stale > 60s, or unavailable)
5. Caregiver can end the session at any time; companion can stop sharing at any time.
"""
from __future__ import annotations

import math
import secrets
from datetime import datetime, timezone, timedelta
from typing import Optional, Dict, Any
from pydantic import BaseModel, ConfigDict, Field, field_validator
from uuid import uuid4

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query, Request
from sqlalchemy import select, desc, update

from app.config import is_dev_simulation_enabled
from app.db import (
    async_session,
    AlertRecordRow,
    CompanionSessionRow,
    RiskScoreHistoryRow,
    save_wearable_reading,
    WearableReadingRow,
)
from app.models import (
    AccompanimentStatus,
    AlertRecord,
    AlertStatus,
    CompanionConsentRequest,
    CompanionLocationUpdate,
    CompanionSessionCreate,
    CompanionSessionStatus,
    CompanionSessionSummary,
    validate_safe_identifier,
)
from app.routers.consent import is_consented
from app.services.auth_service import (
    AuthenticatedActor,
    authorize_patient_access,
    enforce_https_request,
    get_current_actor,
    hash_opaque_token,
)
from app.services.telemetry_monitor import get_patient_op_lock
from app.websocket.risk_stream import push_alert_update


def _validate_path_id(value: str, field_name: str = "id") -> str:
    try:
        return validate_safe_identifier(value, field_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


class CompanionTokenPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invite_token: Optional[str] = None
    companion_token: Optional[str] = None


class CompanionConsentPayload(CompanionConsentRequest):
    invite_token: Optional[str] = None


def _reject_token_query_params(request: Request) -> None:
    """Reject companion/invite secrets transmitted via URL query parameters."""
    for key in ("companion_token", "invite_token", "token"):
        if key in request.query_params:
            raise HTTPException(
                status_code=400,
                detail="Companion tokens must not be passed in URL query parameters; use request headers or body.",
            )


def _extract_companion_secret(
    request: Request,
    x_companion_token: Optional[str],
    body_token: Optional[str],
) -> str:
    _reject_token_query_params(request)
    raw = (x_companion_token or body_token or "").strip()
    if not raw:
        raise HTTPException(status_code=401, detail="Companion token required.")
    return raw


def _verify_companion_token(row: CompanionSessionRow, candidate: str) -> bool:
    """Verify candidate token against stored SHA-256 hash using constant-time comparison."""
    cand_hash = hash_opaque_token(candidate.strip())
    stored_hash = getattr(row, "invite_token_hash", None)
    if stored_hash:
        return secrets.compare_digest(stored_hash, cand_hash)
    if row.invite_token and not row.invite_token.startswith("hashed:"):
        return secrets.compare_digest(hash_opaque_token(row.invite_token), cand_hash)
    return False


async def _find_session_by_invite_token(session, raw_token: str) -> Optional[CompanionSessionRow]:
    """Lookup CompanionSessionRow by SHA-256 hash (with legacy fallback for unmigrated test fixtures)."""
    tok_hash = hash_opaque_token(raw_token.strip())
    row = (
        await session.execute(
            select(CompanionSessionRow).where(CompanionSessionRow.invite_token_hash == tok_hash)
        )
    ).scalar_one_or_none()
    if row is not None:
        return row
    legacy = (
        await session.execute(
            select(CompanionSessionRow).where(CompanionSessionRow.invite_token == raw_token.strip())
        )
    ).scalar_one_or_none()
    return legacy


_FORBIDDEN_GPS_QUERY_PARAMS = frozenset({"patient_lat", "patient_lng", "lat", "lng"})


def _reject_coordinate_query_params(request: Request) -> None:
    """Reject raw GPS coordinate query parameters so coordinates never appear in URLs or access logs."""
    leaked = [k for k in request.query_params.keys() if k in _FORBIDDEN_GPS_QUERY_PARAMS]
    if leaked:
        raise HTTPException(
            status_code=422,
            detail="Patient GPS coordinates must not be passed in URL query parameters.",
        )
from app.routers.risk_history import _extract_location
from app.db import GroupSeparationStateRow
from app.state_machines.group_separation import evaluate_group_separation, GroupSeparationConfig

router = APIRouter()


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance in meters between two coordinates."""
    R = 6371000.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlon / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return round(R * c, 1)


@router.post("/sessions/create", response_model=CompanionSessionSummary)
async def create_companion_session(
    payload: CompanionSessionCreate,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """
    Caregiver starts a temporary companion session or associates an authorized family member.
    """
    await authorize_patient_access(actor, payload.patient_id, action="manage_safety")

    # Enforce patient authorization/consent check
    if not await is_consented(payload.patient_id):
        raise HTTPException(
            status_code=403,
            detail="Consent not granted for this patient. Cannot invite companion without authorized patient consent.",
        )

    effective_caregiver_id = payload.caregiver_id if actor.is_legacy_dev else actor.user_id

    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=payload.validity_minutes)
    session_id = uuid4().hex
    invite_token = secrets.token_urlsafe(32)

    is_direct_family_link = bool(payload.companion_id and payload.companion_id.strip())
    companion_uid = payload.companion_id.strip() if is_direct_family_link else None
    rel = payload.relationship or ("family" if is_direct_family_link else "trusted_companion")
    alias = (
        payload.companion_alias.strip()
        if payload.companion_alias and payload.companion_alias.strip()
        else (f"Family Member ({companion_uid})" if is_direct_family_link else "Trusted Companion")
    )

    init_lat = None
    init_lng = None
    init_ts = None

    async with async_session() as session:
        # End any previous active/pending session for this patient to ensure a single active association
        existing_res = await session.execute(
            select(CompanionSessionRow).where(
                CompanionSessionRow.patient_id == payload.patient_id,
                CompanionSessionRow.status.in_([
                    CompanionSessionStatus.ACTIVE.value,
                    CompanionSessionStatus.PENDING_INVITE.value,
                ]),
            )
        )
        for old_row in existing_res.scalars().all():
            old_row.status = CompanionSessionStatus.ENDED.value

        if companion_uid:
            comp_hist_res = await session.execute(
                select(RiskScoreHistoryRow)
                .where(RiskScoreHistoryRow.user_id == companion_uid)
                .order_by(desc(RiskScoreHistoryRow.timestamp), desc(RiskScoreHistoryRow.id))
                .limit(1)
            )
            comp_hist = comp_hist_res.scalar_one_or_none()
            if comp_hist:
                loc = _extract_location(comp_hist.raw_output_json)
                if loc and loc.lat is not None and loc.lng is not None:
                    init_lat = loc.lat
                    init_lng = loc.lng
                    init_ts = (
                        comp_hist.timestamp
                        if comp_hist.timestamp.tzinfo is not None
                        else comp_hist.timestamp.replace(tzinfo=timezone.utc)
                    )

        invite_token_hash = hash_opaque_token(invite_token)
        row = CompanionSessionRow(
            session_id=session_id,
            patient_id=payload.patient_id,
            caregiver_id=effective_caregiver_id,
            invite_token=f"hashed:{session_id}",
            invite_token_hash=invite_token_hash,
            status=CompanionSessionStatus.ACTIVE.value if is_direct_family_link else CompanionSessionStatus.PENDING_INVITE.value,
            created_at=now,
            expires_at=expires_at,
            consent_granted=True if is_direct_family_link else False,
            consent_granted_at=now if is_direct_family_link else None,
            companion_alias=alias,
            companion_user_id=companion_uid,
            relationship=rel,
            last_companion_lat=init_lat,
            last_companion_lng=init_lng,
            last_companion_timestamp=init_ts,
        )

        session.add(row)
        await session.commit()

    return CompanionSessionSummary(
        session_id=row.session_id,
        patient_id=row.patient_id,
        companion_user_id=row.companion_user_id,
        relationship=row.relationship,
        status=CompanionSessionStatus(row.status),
        invite_token=invite_token,
        created_at=row.created_at,
        expires_at=row.expires_at,
        consent_granted=row.consent_granted,
        consent_granted_at=row.consent_granted_at,
        companion_alias=row.companion_alias,
        last_companion_lat=row.last_companion_lat,
        last_companion_lng=row.last_companion_lng,
        last_companion_timestamp=row.last_companion_timestamp,
        is_location_stale=True if init_ts is None else (now - init_ts).total_seconds() > 60.0,
    )


@router.post("/invite/inspect")
async def get_invite_details(
    request: Request,
    payload: Optional[CompanionTokenPayload] = Body(default=None),
    x_companion_token: Optional[str] = Header(default=None, alias="X-Companion-Token"),
):
    """
    Companion views invitation details before granting explicit consent.
    Token is supplied via `X-Companion-Token` header or JSON body (never URL path/query).
    """
    enforce_https_request(request)
    raw_token = _extract_companion_secret(
        request,
        x_companion_token,
        (payload.invite_token or payload.companion_token) if payload else None,
    )
    now = datetime.now(timezone.utc)
    async with async_session() as session:
        row = await _find_session_by_invite_token(session, raw_token)

        if row is None:
            raise HTTPException(status_code=404, detail="Invitation link is invalid or does not exist.")

        # Check expiration
        expires_at = row.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)

        if now > expires_at:
            row.status = CompanionSessionStatus.EXPIRED.value
            await session.commit()
            raise HTTPException(status_code=410, detail="This invitation link has expired.")

        if row.status in (CompanionSessionStatus.ENDED.value, CompanionSessionStatus.REVOKED.value):
            raise HTTPException(status_code=400, detail="This companion session has already concluded.")

        if not await is_consented(row.patient_id):
            raise HTTPException(
                status_code=403,
                detail="Consent not granted or revoked for this patient.",
            )

        sep_alert_id = None
        state_res = await session.execute(
            select(GroupSeparationStateRow).where(GroupSeparationStateRow.patient_id == row.patient_id)
        )
        sep_row = state_res.scalar_one_or_none()
        if sep_row:
            sep_alert_id = sep_row.active_alert_id

        return {
            "session_id": row.session_id,
            "patient_id": row.patient_id,
            "status": row.status,
            "expires_at": expires_at.isoformat(),
            "companion_alias": row.companion_alias,
            "privacy_disclosure": (
                "You are invited as a temporary trusted companion for this walking session. "
                "You do not become a permanent family member, and your personal ID will never "
                "be exposed on the caregiver dashboard. Location sharing will automatically "
                "cease when the session ends or when you click Stop Sharing."
            ),
        }


@router.post("/invite/consent")
async def record_companion_consent(
    payload: CompanionConsentPayload,
    request: Request,
    x_companion_token: Optional[str] = Header(default=None, alias="X-Companion-Token"),
):
    """
    Companion explicitly grants or declines consent to share their location.
    Enforces single-use invitation consumption (prevents replay after activation).
    """
    enforce_https_request(request)
    raw_token = _extract_companion_secret(request, x_companion_token, payload.invite_token)
    now = datetime.now(timezone.utc)
    async with async_session() as session:
        row = await _find_session_by_invite_token(session, raw_token)

        if row is None:
            raise HTTPException(status_code=404, detail="Invitation link is invalid.")

        expires_at = row.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)

        if now > expires_at:
            row.status = CompanionSessionStatus.EXPIRED.value
            await session.commit()
            raise HTTPException(status_code=410, detail="This invitation link has expired.")

        if row.status in (CompanionSessionStatus.ENDED.value, CompanionSessionStatus.REVOKED.value):
            raise HTTPException(status_code=400, detail="This companion session has already concluded.")

        if row.status != CompanionSessionStatus.PENDING_INVITE.value:
            raise HTTPException(status_code=409, detail="This invitation has already been consumed.")

        if not await is_consented(row.patient_id):
            raise HTTPException(
                status_code=403,
                detail="Consent not granted or revoked for this patient.",
            )

        if not payload.granted:
            row.status = CompanionSessionStatus.REVOKED.value
            row.consent_granted = False
            await session.commit()
            return {"status": "declined", "session_id": row.session_id}

        row.status = CompanionSessionStatus.ACTIVE.value
        row.consent_granted = True
        row.consent_granted_at = now
        if payload.companion_alias and payload.companion_alias.strip():
            row.companion_alias = payload.companion_alias.strip()

        await session.commit()

        return {
            "status": "ACTIVE",
            "session_id": row.session_id,
            "companion_token": raw_token,
            "companion_alias": row.companion_alias,
            "message": "Consent recorded. You are now sharing temporary location for this session.",
        }


@router.post("/sessions/{session_id}/location")
async def update_companion_location(
    session_id: str,
    payload: CompanionLocationUpdate,
    request: Request,
):
    """
    Consenting companion transmits actual, timestamped device location updates.
    Enforces authorization, consent, and session active status.
    """
    enforce_https_request(request)
    _reject_token_query_params(request)
    session_id = _validate_path_id(session_id, "session_id")
    now = datetime.now(timezone.utc)
    async with async_session() as session:
        result = await session.execute(
            select(CompanionSessionRow).where(CompanionSessionRow.session_id == session_id)
        )
        row = result.scalar_one_or_none()

        if row is None:
            raise HTTPException(status_code=404, detail="Session not found.")

        # Enforce constant-time hash comparison
        if not _verify_companion_token(row, payload.companion_token):
            raise HTTPException(status_code=401, detail="Unauthorized companion token.")

        if not await is_consented(row.patient_id):
            raise HTTPException(
                status_code=403,
                detail="Patient consent has not been granted or has been revoked.",
            )

        # Enforce consent and active status
        if not row.consent_granted or row.status != CompanionSessionStatus.ACTIVE.value:
            raise HTTPException(
                status_code=403,
                detail="Location updates rejected: Companion consent has not been granted or session is inactive.",
            )

        # Enforce expiration
        expires_at = row.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)

        if now > expires_at:
            row.status = CompanionSessionStatus.EXPIRED.value
            await session.commit()
            raise HTTPException(status_code=410, detail="Session has expired. Location updates are discontinued.")

        ts = payload.timestamp or now
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)

        if row.last_companion_timestamp is not None:
            curr_ts = (
                row.last_companion_timestamp
                if row.last_companion_timestamp.tzinfo is not None
                else row.last_companion_timestamp.replace(tzinfo=timezone.utc)
            )
            if ts < curr_ts or (payload.timestamp is not None and ts <= curr_ts):
                return {
                    "status": "ignored_stale",
                    "session_id": row.session_id,
                    "timestamp": curr_ts.isoformat(),
                }

        row.last_companion_lat = payload.lat
        row.last_companion_lng = payload.lng
        row.last_companion_accuracy_m = payload.accuracy_m
        row.last_companion_timestamp = ts

        await session.commit()

        return {
            "status": "recorded",
            "session_id": row.session_id,
            "timestamp": ts.isoformat(),
        }


async def get_patient_configured_safe_zone(patient_id: str) -> tuple[Any, dict[str, Any]]:
    """
    Retrieve authoritative configured safe area boundary for a patient.
    Prefers caregiver-managed SQLite SafeZoneRow records; falls back to legacy
    engine/profile safe areas only when no DB SafeZoneRow exists for the patient.
    Returns (safe_boundary_obj, safe_zone_info_dict).
    """
    from app.services.safe_zone_service import (
        boundary_to_companion_info,
        resolve_db_safe_zones,
    )

    resolved = await resolve_db_safe_zones(patient_id)
    if resolved.source == "DB_ACTIVE" and resolved.boundary is not None:
        return resolved.boundary, boundary_to_companion_info(resolved.boundary)
    if resolved.source == "DB_ERROR":
        return None, {
            "configured": False,
            "read_error": True,
            "name": None,
            "description": f"Safe zone configuration unavailable for patient {patient_id} due to database read error.",
        }
    if resolved.source == "DB_INVALID":
        return None, {
            "configured": False,
            "invalid_config": True,
            "name": None,
            "description": f"Configured safe zone for patient {patient_id} contains invalid geometry.",
        }
    if resolved.source in ("DB_DISABLED", "DB_REMOVED"):
        return None, {
            "configured": False,
            "name": None,
            "description": f"No active safe zone configured for patient {patient_id}",
        }

    # source == "NONE": legacy fallback for explicit engine overrides / JSON profile-only patients
    try:
        from app.services.inference_service import get_inference_engine
        engine = get_inference_engine()
        boundary = engine.get_user_safe_area(patient_id)
        if boundary is None:
            engine.load_user_profile(patient_id)
            boundary = engine.get_user_safe_area(patient_id)

        if boundary and getattr(boundary, "zones", None):
            return boundary, boundary_to_companion_info(boundary)
    except Exception as exc:
        logger.warning(
            f"Legacy safe-zone fallback failed for patient '{patient_id}': {exc}"
        )

    return None, {
        "configured": False,
        "name": None,
        "description": f"No safe zone configured for patient {patient_id}",
    }


@router.get("/sessions/active/{patient_id}")
async def get_active_companion_session(
    patient_id: str,
    request: Request,
    threshold_meters: float = Query(50.0, description="Cohesion distance threshold in meters"),
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """
    Retrieve current active or pending companion session for the selected patient.
    Evaluates real-time Accompaniment Status:
    - 'With Companion': Both fresh, distance <= threshold
    - 'Separated': Both fresh, distance > threshold
    - 'Accompaniment Unverified': Missing, stale (>60s), or unavailable
    Patient location is resolved server-side from persisted, consent-checked telemetry.
    """
    _reject_coordinate_query_params(request)
    patient_id = _validate_path_id(patient_id, "patient_id")
    await authorize_patient_access(actor, patient_id, action="read_patient_data")
    if not await is_consented(patient_id):
        return {"active_session": None}

    now = datetime.now(timezone.utc)
    async with async_session() as session:
        result = await session.execute(
            select(CompanionSessionRow)
            .where(
                CompanionSessionRow.patient_id == patient_id,
                CompanionSessionRow.status.in_([
                    CompanionSessionStatus.ACTIVE.value,
                    CompanionSessionStatus.PENDING_INVITE.value,
                ]),
            )
            .order_by(desc(CompanionSessionRow.created_at))
        )
        row = result.scalars().first()

        if row is None:
            return {"active_session": None}

        # Check expiration
        expires_at = row.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)

        if now > expires_at:
            row.status = CompanionSessionStatus.EXPIRED.value
            await session.commit()
            return {"active_session": None}

        # If companion_user_id is set, sync their latest persisted telemetry from risk_score_history
        if row.companion_user_id:
            comp_hist_res = await session.execute(
                select(RiskScoreHistoryRow)
                .where(RiskScoreHistoryRow.user_id == row.companion_user_id)
                .order_by(desc(RiskScoreHistoryRow.timestamp), desc(RiskScoreHistoryRow.id))
                .limit(1)
            )
            comp_hist = comp_hist_res.scalar_one_or_none()
            if comp_hist:
                loc = _extract_location(comp_hist.raw_output_json)
                if loc and loc.lat is not None and loc.lng is not None:
                    hist_ts = (
                        comp_hist.timestamp
                        if comp_hist.timestamp.tzinfo is not None
                        else comp_hist.timestamp.replace(tzinfo=timezone.utc)
                    )
                    curr_ts = (
                        row.last_companion_timestamp
                        if row.last_companion_timestamp is None or row.last_companion_timestamp.tzinfo is not None
                        else row.last_companion_timestamp.replace(tzinfo=timezone.utc)
                    )
                    if curr_ts is None or hist_ts >= curr_ts:
                        row.last_companion_lat = loc.lat
                        row.last_companion_lng = loc.lng
                        row.last_companion_timestamp = hist_ts

        # Resolve patient's latest persisted, consent-checked location server-side (never from URL query params)
        patient_lat: Optional[float] = None
        patient_lng: Optional[float] = None
        pat_hist_res = await session.execute(
            select(RiskScoreHistoryRow)
            .where(RiskScoreHistoryRow.user_id == patient_id)
            .order_by(desc(RiskScoreHistoryRow.timestamp), desc(RiskScoreHistoryRow.id))
            .limit(1)
        )
        pat_hist = pat_hist_res.scalar_one_or_none()
        if pat_hist:
            p_loc = _extract_location(pat_hist.raw_output_json)
            if (
                p_loc
                and p_loc.lat is not None
                and p_loc.lng is not None
                and math.isfinite(p_loc.lat)
                and math.isfinite(p_loc.lng)
                and -90.0 <= p_loc.lat <= 90.0
                and -180.0 <= p_loc.lng <= 180.0
            ):
                patient_lat = p_loc.lat
                patient_lng = p_loc.lng

        # Evaluate accompaniment status
        accompaniment_status = AccompanimentStatus.ACCOMPANIMENT_UNVERIFIED
        separation_distance_m = None
        is_stale = True
        safe_zone_departure_accompanied = False

        # Retrieve actual configured safe zone for patient (NO hardcoded San Francisco coordinates)
        safe_boundary, safe_zone_info = await get_patient_configured_safe_zone(row.patient_id)

        if row.status == CompanionSessionStatus.ACTIVE.value and row.last_companion_lat is not None and row.last_companion_lng is not None:
            comp_ts = row.last_companion_timestamp
            if comp_ts is not None:
                if comp_ts.tzinfo is None:
                    comp_ts = comp_ts.replace(tzinfo=timezone.utc)
                age_sec = (now - comp_ts).total_seconds()
                is_stale = age_sec > 60.0

            if not is_stale and patient_lat is not None and patient_lng is not None:
                dist = haversine_meters(
                    patient_lat,
                    patient_lng,
                    row.last_companion_lat,
                    row.last_companion_lng,
                )
                separation_distance_m = dist

                outside_zone_together = False
                if safe_boundary is not None:
                    from ml.src.geofence import SafeAreaState
                    pat_state, _, _ = safe_boundary.evaluate(patient_lat, patient_lng)
                    comp_state, _, _ = safe_boundary.evaluate(row.last_companion_lat, row.last_companion_lng)
                    outside_zone_together = (
                        pat_state == SafeAreaState.OUTSIDE_SAFE_AREA
                        and comp_state == SafeAreaState.OUTSIDE_SAFE_AREA
                        and dist <= threshold_meters
                    )

                if dist <= threshold_meters:
                    accompaniment_status = AccompanimentStatus.WITH_COMPANION
                    safe_zone_departure_accompanied = outside_zone_together
                else:
                    accompaniment_status = AccompanimentStatus.SEPARATED
            else:
                accompaniment_status = AccompanimentStatus.ACCOMPANIMENT_UNVERIFIED

        sep_state_res = await session.execute(
            select(GroupSeparationStateRow).where(GroupSeparationStateRow.patient_id == row.patient_id)
        )
        sep_state = sep_state_res.scalar_one_or_none()
        sep_alert_id = sep_state.active_alert_id if sep_state else None

        if row.status != CompanionSessionStatus.ACTIVE.value:
            accompaniment_status = AccompanimentStatus.ACCOMPANIMENT_UNVERIFIED
        elif is_stale or row.last_companion_lat is None or patient_lat is None or patient_lng is None:
            accompaniment_status = AccompanimentStatus.ACCOMPANIMENT_UNVERIFIED
        elif sep_state is not None and sep_state.status:
            status_map = {
                "WITH_COMPANION": AccompanimentStatus.WITH_COMPANION,
                "SEPARATION_PENDING": AccompanimentStatus.SEPARATION_PENDING,
                "SEPARATED": AccompanimentStatus.SEPARATED,
                "REUNITE_PENDING": AccompanimentStatus.REJOINING,
                "COMPANION_OFFLINE": AccompanimentStatus.ACCOMPANIMENT_UNVERIFIED,
                "LOCATION_UNAVAILABLE": AccompanimentStatus.ACCOMPANIMENT_UNVERIFIED,
                "ACCOMPANIMENT_UNVERIFIED": AccompanimentStatus.ACCOMPANIMENT_UNVERIFIED,
            }
            if sep_state.status in status_map:
                accompaniment_status = status_map[sep_state.status]

        return {
            "active_session": {
                "session_id": row.session_id,
                "patient_id": row.patient_id,
                "companion_user_id": row.companion_user_id if row.relationship == "family" else None,
                "relationship": row.relationship,
                "status": row.status,
                "invite_token": None,
                "created_at": (row.created_at.replace(tzinfo=timezone.utc) if row.created_at.tzinfo is None else row.created_at.astimezone(timezone.utc)).isoformat(),
                "expires_at": expires_at.isoformat(),
                "consent_granted": row.consent_granted,
                "consent_granted_at": (row.consent_granted_at.replace(tzinfo=timezone.utc) if row.consent_granted_at.tzinfo is None else row.consent_granted_at.astimezone(timezone.utc)).isoformat() if row.consent_granted_at else None,
                "companion_alias": row.companion_alias,
                "last_companion_lat": row.last_companion_lat,
                "last_companion_lng": row.last_companion_lng,
                "last_companion_accuracy_m": row.last_companion_accuracy_m,
                "last_companion_timestamp": (row.last_companion_timestamp.replace(tzinfo=timezone.utc) if row.last_companion_timestamp.tzinfo is None else row.last_companion_timestamp.astimezone(timezone.utc)).isoformat() if row.last_companion_timestamp else None,
                "accompaniment_status": accompaniment_status.value,
                "display_status": "Together" if accompaniment_status == AccompanimentStatus.WITH_COMPANION else ("Location Unavailable" if accompaniment_status == AccompanimentStatus.ACCOMPANIMENT_UNVERIFIED else accompaniment_status.value),
                "separation_distance_m": separation_distance_m,
                "is_location_stale": is_stale,
                "safe_zone_departure_accompanied": safe_zone_departure_accompanied,
                "safe_zone": safe_zone_info,
                "active_alert_id": sep_alert_id,
            }
        }


async def _resolve_companion_separation_alerts(
    session,
    patient_id: str,
    resolved_at: datetime,
) -> list[dict]:
    """Auto-resolve active PENDING group_separation alerts and reset separation state."""
    pending_alerts = (
        await session.execute(
            select(AlertRecordRow).where(
                AlertRecordRow.user_id == patient_id,
                AlertRecordRow.zone_id == "group_separation",
                AlertRecordRow.status == AlertStatus.PENDING.value,
            )
        )
    ).scalars().all()
    ws_payloads: list[dict] = []
    for alert_row in pending_alerts:
        alert_row.status = AlertStatus.AUTO_RESOLVED.value
        alert_row.timestamp = resolved_at
        ws_payloads.append(
            AlertRecord(
                alert_id=alert_row.alert_id,
                user_id=alert_row.user_id,
                grid_cell_id=alert_row.grid_cell_id,
                timestamp=resolved_at,
                alert_tier=alert_row.alert_tier,
                status=AlertStatus.AUTO_RESOLVED,
                zone_id=alert_row.zone_id,
            ).model_dump(mode="json")
        )
    await session.execute(
        update(GroupSeparationStateRow)
        .where(GroupSeparationStateRow.patient_id == patient_id)
        .values(
            session_id=None,
            status="ACCOMPANIMENT_UNVERIFIED",
            consecutive_separated=0,
            consecutive_united=0,
            active_alert_id=None,
            updated_at=resolved_at,
        )
    )
    return ws_payloads


@router.post("/sessions/{session_id}/end")
async def end_companion_session(
    session_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """
    Caregiver concludes the companion session.
    """
    session_id = _validate_path_id(session_id, "session_id")
    async with async_session() as session:
        result = await session.execute(
            select(CompanionSessionRow).where(CompanionSessionRow.session_id == session_id)
        )
        row = result.scalar_one_or_none()

        if row is None:
            raise HTTPException(status_code=404, detail="Session not found.")

        patient_id = row.patient_id
    await authorize_patient_access(actor, patient_id, action="manage_safety")

    ws_payloads: list[dict] = []
    async with get_patient_op_lock(patient_id):
        async with async_session() as session:
            row = (
                await session.execute(
                    select(CompanionSessionRow).where(CompanionSessionRow.session_id == session_id)
                )
            ).scalar_one_or_none()
            if row is None:
                raise HTTPException(status_code=404, detail="Session not found.")
            now = datetime.now(timezone.utc)
            row.status = CompanionSessionStatus.ENDED.value
            ws_payloads = await _resolve_companion_separation_alerts(session, patient_id, now)
            await session.commit()

    for payload in ws_payloads:
        await push_alert_update(patient_id, payload)

    return {"status": "ended", "session_id": session_id}


@router.post("/sessions/{session_id}/stop-sharing")
async def companion_stop_sharing(
    session_id: str,
    request: Request,
    payload: Optional[CompanionTokenPayload] = Body(default=None),
    x_companion_token: Optional[str] = Header(default=None, alias="X-Companion-Token"),
):
    """
    Companion exercises their right to stop sharing location and leave the session at any time.
    Token must be supplied via `X-Companion-Token` header or JSON body (never URL query params).
    """
    enforce_https_request(request)
    companion_token = _extract_companion_secret(
        request,
        x_companion_token,
        (payload.companion_token or payload.invite_token) if payload else None,
    )
    session_id = _validate_path_id(session_id, "session_id")
    async with async_session() as session:
        result = await session.execute(
            select(CompanionSessionRow).where(CompanionSessionRow.session_id == session_id)
        )
        row = result.scalar_one_or_none()

        if row is None:
            raise HTTPException(status_code=404, detail="Session not found.")

        if not _verify_companion_token(row, companion_token):
            raise HTTPException(status_code=401, detail="Unauthorized token.")

        patient_id = row.patient_id

    ws_payloads: list[dict] = []
    async with get_patient_op_lock(patient_id):
        async with async_session() as session:
            row = (
                await session.execute(
                    select(CompanionSessionRow).where(CompanionSessionRow.session_id == session_id)
                )
            ).scalar_one_or_none()
            if row is None:
                raise HTTPException(status_code=404, detail="Session not found.")
            if not _verify_companion_token(row, companion_token):
                raise HTTPException(status_code=401, detail="Unauthorized token.")
            now = datetime.now(timezone.utc)
            row.status = CompanionSessionStatus.REVOKED.value
            row.consent_granted = False
            ws_payloads = await _resolve_companion_separation_alerts(session, patient_id, now)
            await session.commit()

    for payload in ws_payloads:
        await push_alert_update(patient_id, payload)

    return {"status": "revoked", "session_id": session_id, "message": "Location sharing stopped."}


class GroupSeparationEvaluateRequest(BaseModel):
    """JSON body payload for triggering group separation evaluation without URL coordinates."""

    model_config = ConfigDict(extra="forbid")

    patient_id: str
    patient_lat: float = Field(..., ge=-90.0, le=90.0)
    patient_lng: float = Field(..., ge=-180.0, le=180.0)
    patient_accuracy_m: float = Field(5.0, ge=0.0, le=10000.0)
    separation_distance_m: float = Field(50.0, gt=0.0, le=10000.0)
    persistence_readings: int = Field(2, ge=1, le=100)

    @field_validator("patient_lat", "patient_lng", "patient_accuracy_m", "separation_distance_m")
    @classmethod
    def _validate_finite_floats(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError("Numeric coordinate and threshold values must be finite.")
        return v


@router.post("/group-separation/evaluate")
async def trigger_group_separation_evaluation(
    payload: GroupSeparationEvaluateRequest,
    request: Request,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """
    Explicitly trigger group separation evaluation and manage persistent alert lifecycle.
    """
    _reject_coordinate_query_params(request)
    patient_id = _validate_path_id(payload.patient_id, "patient_id")
    await authorize_patient_access(actor, patient_id, action="manage_safety")
    cfg = GroupSeparationConfig(
        separation_distance_m=payload.separation_distance_m,
        persistence_readings=payload.persistence_readings,
    )
    result = await evaluate_group_separation(
        patient_id=patient_id,
        patient_lat=payload.patient_lat,
        patient_lng=payload.patient_lng,
        patient_accuracy_m=payload.patient_accuracy_m,
        patient_timestamp=datetime.now(timezone.utc),
        config=cfg,
    )
    return result.to_dict()


class CompanionSimulationStepRequest(BaseModel):
    """Development-only request payload for companion walking simulation."""
    patient_id: str
    scenario: str = "WALKING_TOGETHER"  # "WALKING_TOGETHER" | "SEPARATING" | "REJOINING"
    step_number: int = 1
    companion_id: Optional[str] = "comp_alex"
    companion_alias: Optional[str] = "Family Guide (Alex)"
    heart_rate_bpm: Optional[int] = None
    heart_rate_state: Optional[str] = "ON_WRIST"


@router.post("/simulation/step")
async def simulate_companion_walking_step(
    payload: CompanionSimulationStepRequest,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """
    Development-only endpoint to simulate an authorized companion walking alongside a patient.
    Disabled in production environments (`is_dev_simulation_enabled() == False`).
    """
    if not is_dev_simulation_enabled():
        raise HTTPException(
            status_code=403,
            detail="Development simulation endpoints are disabled in production.",
        )

    now = datetime.now(timezone.utc)
    patient_id = _validate_path_id(payload.patient_id, "patient_id")
    if not actor.is_legacy_dev and actor.role != "technical":
        await authorize_patient_access(actor, patient_id, action="manage_safety")

    # 1. Enforce patient authorization / consent
    if not await is_consented(patient_id):
        raise HTTPException(
            status_code=403,
            detail=f"Patient consent required: '{patient_id}' does not have authorized consent on file.",
        )

    comp_id = (payload.companion_id or "comp_alex").strip()
    comp_alias = payload.companion_alias or "Family Guide (Alex)"

    async with async_session() as session:
        # 2. Query or create active companion session
        sess_res = await session.execute(
            select(CompanionSessionRow)
            .where(
                CompanionSessionRow.patient_id == patient_id,
                CompanionSessionRow.status.in_([
                    CompanionSessionStatus.ACTIVE.value,
                    CompanionSessionStatus.PENDING_INVITE.value,
                ]),
            )
            .order_by(desc(CompanionSessionRow.created_at))
        )
        comp_session = sess_res.scalars().first()

        if comp_session is None:
            # Create a development companion session
            session_id = uuid4().hex
            sim_raw = f"sim_tok_{secrets.token_urlsafe(12)}"
            comp_session = CompanionSessionRow(
                session_id=session_id,
                patient_id=patient_id,
                caregiver_id="caregiver_primary",
                invite_token=f"hashed:{session_id}",
                invite_token_hash=hash_opaque_token(sim_raw),
                status=CompanionSessionStatus.ACTIVE.value,
                created_at=now,
                expires_at=now + timedelta(hours=24),
                consent_granted=True,
                consent_granted_at=now,
                companion_alias=comp_alias,
                companion_user_id=comp_id,
                relationship="family",
            )
            session.add(comp_session)
            await session.commit()
        elif comp_session.status == CompanionSessionStatus.PENDING_INVITE.value:
            comp_session.status = CompanionSessionStatus.ACTIVE.value
            comp_session.consent_granted = True
            comp_session.consent_granted_at = now
            comp_session.companion_user_id = comp_id
            comp_session.companion_alias = comp_alias
            await session.commit()

        # 3. Retrieve patient baseline position
        pat_res = await session.execute(
            select(RiskScoreHistoryRow)
            .where(RiskScoreHistoryRow.user_id == patient_id)
            .order_by(desc(RiskScoreHistoryRow.timestamp))
            .limit(1)
        )
        pat_hist = pat_res.scalar_one_or_none()

        # Default anchor is Bengaluru center if no history exists
        anchor_lat = 12.9716
        anchor_lng = 77.5946

        if pat_hist:
            loc = _extract_location(pat_hist.raw_output_json)
            if loc and loc.lat is not None and loc.lng is not None:
                # Check for historical Beijing coords vs Bengaluru
                if abs(loc.lat - 12.97) < 5.0:
                    anchor_lat = loc.lat
                    anchor_lng = loc.lng

        # Advance patient slightly with step_number (simulate walking along path)
        step = max(1, payload.step_number)
        walk_disp_m = (step - 1) * 1.5
        # Move slightly North-East
        pat_lat = anchor_lat + (walk_disp_m * 0.707 / 111320.0)
        meters_per_deg_lng = 111320.0 * math.cos(math.radians(pat_lat))
        pat_lng = anchor_lng + (walk_disp_m * 0.707 / meters_per_deg_lng)

        # 4. Generate independent companion coordinates (NEVER duplicate patient coords)
        scenario_upper = payload.scenario.upper()
        if "TOGETHER" in scenario_upper:
            # Companion walking side-by-side within 6-10 meters
            east_offset_m = 7.0 + ((step % 3) * 0.6)
            north_offset_m = 3.5 - ((step % 2) * 0.4)
        elif "SEPARAT" in scenario_upper:
            # Scenario: Gradually separating
            # Step 1: ~58 meters (exceeds 50m threshold -> reading 1: SEPARATION_PENDING)
            # Step 2+: ~115 meters (reading 2+: SEPARATED -> triggers persistent Alert)
            if step <= 1:
                east_offset_m = 42.0
                north_offset_m = 40.0  # distance = sqrt(42^2 + 40^2) = 58.0m
            else:
                east_offset_m = 80.0
                north_offset_m = 85.0  # distance = sqrt(80^2 + 85^2) = 116.7m
        elif "REJOIN" in scenario_upper or "REUNITE" in scenario_upper:
            # Scenario: Rejoining
            # Step 1: ~35 meters (under 50m threshold -> reading 1: REUNITE_PENDING)
            # Step 2+: ~7.5 meters (reading 2+: WITH_COMPANION -> auto-resolves Alert)
            if step <= 1:
                east_offset_m = 26.0
                north_offset_m = 24.0  # distance = sqrt(26^2 + 24^2) = 35.4m
            else:
                east_offset_m = 6.0
                north_offset_m = 4.0   # distance = sqrt(6^2 + 4^2) = 7.2m
        else:
            east_offset_m = 7.5
            north_offset_m = 3.0

        comp_lat = pat_lat + (north_offset_m / 111320.0)
        comp_lng = pat_lng + (east_offset_m / meters_per_deg_lng)

        # Update companion session record with fresh coordinates
        comp_session.last_companion_lat = comp_lat
        comp_session.last_companion_lng = comp_lng
        comp_session.last_companion_accuracy_m = 5.0
        comp_session.last_companion_timestamp = now
        await session.commit()

    # 5. Ingest heart rate reading if provided or relevant
    if payload.heart_rate_bpm is not None:
        await save_wearable_reading(
            user_id=patient_id,
            timestamp=now,
            heart_rate_bpm=payload.heart_rate_bpm,
            sensor_status="SIMULATED_TEST_STREAM",
            wear_state=payload.heart_rate_state or "ON_WRIST",
            
        )

    # 6. Evaluate group separation state machine
    result = await evaluate_group_separation(
        patient_id=patient_id,
        patient_lat=pat_lat,
        patient_lng=pat_lng,
        patient_accuracy_m=5.0,
        patient_timestamp=now,
    )

    display_map = {
        "WITH_COMPANION": "Together",
        "SEPARATION_PENDING": "Separation Pending",
        "SEPARATED": "Separated",
        "REUNITE_PENDING": "Rejoining",
        "COMPANION_OFFLINE": "Location Unavailable",
        "LOCATION_UNAVAILABLE": "Location Unavailable",
        "ACCOMPANIMENT_UNVERIFIED": "Location Unavailable",
    }
    display_status = display_map.get(result.status, result.status)

    return {
        "status": "success",
        "scenario": payload.scenario,
        "step_number": step,
        "group_status": result.status,
        "display_status": display_status,
        "distance_meters": result.distance_m,
        "patient_coords": [round(pat_lat, 6), round(pat_lng, 6)],
        "companion_coords": [round(comp_lat, 6), round(comp_lng, 6)],
        "action": result.action,
        "alert_id": result.alert_id,
        "alert_tier": result.alert_tier,
        "heart_rate": {
            "bpm": result.heart_rate_bpm,
            "z_score": result.heart_rate_z_score,
            "is_arousal": result.is_physiological_arousal,
            "provenance": result.heart_rate_provenance,
        },
        "companion_info": {
            "companion_id": comp_id,
            "companion_alias": comp_alias,
            "timestamp": now.isoformat(),
        },
        "data_provenance": "SIMULATED_COMPANION_DATA",
        "disclaimer": "Simulated companion demonstration data. Does not represent a real physical companion or clinical emergency monitoring.",
        "message": result.message,
    }
