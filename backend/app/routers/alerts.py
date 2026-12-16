"""
Alert lifecycle endpoints: SOS emergency triggering, caregiver acknowledgement,
primary-to-secondary escalation, dismissal with cell quarantine, and retrieval.
"""
from datetime import datetime, timezone
import json
import logging
import math
from typing import Any, List, Optional
from uuid import uuid4

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from sqlalchemy import select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert

from app.db import (
    async_session,
    AlertRecordRow,
    CaregiverPatientLinkRow,
    CellDismissalStateRow,
    ConsentRecordRow,
    RiskScoreHistoryRow,
    UserRow,
)
from app.models import (
    AlertRecord,
    AlertResolveRequest,
    AlertSourceType,
    AlertStatus,
    Dismissal,
    EscalateAlertRequest,
    EventCategory,
    SafetyIncidentCreate,
    SOSAlertRequest,
    UrgencyLevel,
    validate_safe_identifier,
)
from app.routers.consent import is_consented
from app.services.audit_service import record_audit_event
from app.services.auth_service import (
    DEVICE_TOKEN_PREFIX,
    AuthenticatedActor,
    _extract_bearer_token,
    authenticate_telemetry_caller,
    authorize_patient_access,
    enforce_https_request,
    get_current_actor,
    is_auth_required,
)
from app.services.geospatial import location_to_h3_cell
from app.services.telemetry_monitor import get_patient_op_lock
from app.state_machines.dismissal_quarantine import row_to_cell_state
from app.websocket.risk_stream import push_alert_update

logger = logging.getLogger("mobility_guardian.alerts")
router = APIRouter()

SOS_ZONE_ID = "sos_emergency"
_ACTIVE_ALERT_STATUSES = [
    AlertStatus.PENDING.value,
    AlertStatus.ACKNOWLEDGED.value,
    AlertStatus.ESCALATED.value,
]


def _normalize_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def _validate_path_id(value: str, field_name: str = "user_id") -> str:
    try:
        return validate_safe_identifier(value, field_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


async def _push_alert_ws_safe(user_id: str, alert_payload: dict[str, Any]) -> None:
    try:
        await push_alert_update(user_id, alert_payload)
    except Exception as exc:
        logger.warning(f"Alert WebSocket broadcast failed for '{user_id}': {exc}")


async def _authenticate_sos_caller(
    request: Optional[Request],
    target_patient_id: str,
) -> AuthenticatedActor:
    """Allow SOS triggering from a patient's own bound device token or authorized patient/caregiver JWT."""
    if request is None:
        if is_auth_required():
            raise HTTPException(status_code=401, detail="Authentication required.")
        return AuthenticatedActor(user_id="__legacy_dev__", role="legacy_dev", is_legacy_dev=True)

    enforce_https_request(request)
    bearer = _extract_bearer_token(request)
    if bearer is not None and bearer.startswith(DEVICE_TOKEN_PREFIX):
        return await authenticate_telemetry_caller(request, target_patient_id)

    actor = await get_current_actor(request)
    await authorize_patient_access(actor, target_patient_id, action="read_patient_data")
    return actor


def _extract_h3_from_output_json(raw_json: Optional[str]) -> Optional[str]:
    """Extract an H3 cell from serialized RiskScoreOutput JSON via coordinates or stored grid_cell_id."""
    if not raw_json:
        return None
    try:
        parsed = json.loads(raw_json)
    except Exception:
        return None
    if not isinstance(parsed, dict):
        return None
    loc = parsed.get("location")
    if isinstance(loc, dict):
        lat = loc.get("lat")
        lng = loc.get("lng")
        if (
            isinstance(lat, (int, float))
            and not isinstance(lat, bool)
            and isinstance(lng, (int, float))
            and not isinstance(lng, bool)
            and math.isfinite(float(lat))
            and math.isfinite(float(lng))
            and -90.0 <= float(lat) <= 90.0
            and -180.0 <= float(lng) <= 180.0
        ):
            return location_to_h3_cell(float(lat), float(lng))
    cell = parsed.get("grid_cell_id")
    if isinstance(cell, str) and cell.strip():
        return cell.strip()
    return None


async def _resolve_sos_grid_cell(session, payload: SOSAlertRequest) -> str:
    if payload.lat is not None and payload.lng is not None:
        return location_to_h3_cell(float(payload.lat), float(payload.lng))
    if payload.grid_cell_id:
        return payload.grid_cell_id

    hist_rows = (
        await session.execute(
            select(RiskScoreHistoryRow)
            .where(RiskScoreHistoryRow.user_id == payload.user_id)
            .order_by(RiskScoreHistoryRow.timestamp.desc(), RiskScoreHistoryRow.id.desc())
            .limit(5)
        )
    ).scalars().all()
    for hist_row in hist_rows:
        extracted = _extract_h3_from_output_json(getattr(hist_row, "raw_output_json", None))
        if extracted:
            return extracted
        if getattr(hist_row, "grid_cell_id", None):
            return hist_row.grid_cell_id

    consent_row = (
        await session.execute(
            select(ConsentRecordRow).where(ConsentRecordRow.user_id == payload.user_id)
        )
    ).scalar_one_or_none()
    if consent_row is not None:
        for cached_json in (consent_row.last_valid_output_json, consent_row.last_degraded_output_json):
            extracted = _extract_h3_from_output_json(cached_json)
            if extracted:
                return extracted

    last_alert = (
        await session.execute(
            select(AlertRecordRow)
            .where(AlertRecordRow.user_id == payload.user_id)
            .order_by(AlertRecordRow.timestamp.desc(), AlertRecordRow.alert_id.asc())
        )
    ).scalars().first()
    if last_alert is not None and last_alert.grid_cell_id:
        return last_alert.grid_cell_id

    return "sos_manual"


async def _get_secondary_caregiver_targets(session, patient_id: str) -> List[dict[str, Any]]:
    rows = (
        await session.execute(
            select(CaregiverPatientLinkRow, UserRow)
            .join(UserRow, UserRow.user_id == CaregiverPatientLinkRow.caregiver_id)
            .where(
                CaregiverPatientLinkRow.patient_id == patient_id,
                CaregiverPatientLinkRow.access_level == "secondary_caregiver",
                CaregiverPatientLinkRow.status == "ACTIVE",
                UserRow.is_active == True,  # noqa: E712
            )
            .order_by(CaregiverPatientLinkRow.caregiver_id.asc())
        )
    ).all()
    return [
        {
            "caregiver_id": link.caregiver_id,
            "display_name": user.display_name,
            "access_level": link.access_level,
        }
        for link, user in rows
    ]


@router.get("/user/{user_id}", response_model=List[AlertRecord])
async def get_user_alerts(
    user_id: str,
    status: Optional[str] = Query(None, description="Optional status filter (e.g. PENDING, DISMISSED_SAFE)"),
    zone_id: Optional[str] = Query(None, description="Optional safe zone ID filter"),
    limit: int = Query(50, ge=1, le=200, description="Max results (default 50, capped at 200)"),
    actor: AuthenticatedActor = Depends(get_current_actor),
) -> List[AlertRecord]:
    """
    Retrieve persisted alert records for a specific user, ordered descending by timestamp.
    Enables initial hydration after refresh, reconnect, or user switch.
    """
    user_id = _validate_path_id(user_id, "user_id")
    await authorize_patient_access(actor, user_id, action="read_patient_data")
    if not actor.is_legacy_dev and not await is_consented(user_id):
        raise HTTPException(status_code=403, detail="Consent not granted or revoked for this patient.")
    async with async_session() as session:
        query = (
            select(AlertRecordRow)
            .where(AlertRecordRow.user_id == user_id)
            .order_by(AlertRecordRow.timestamp.desc())
            .limit(limit)
        )
        if status is not None and status.strip():
            query = query.where(AlertRecordRow.status == status.strip())
        if zone_id is not None and zone_id.strip():
            query = query.where(AlertRecordRow.zone_id == zone_id.strip())
        result = await session.execute(query)
        rows = result.scalars().all()

    return [_row_to_alert_record(row) for row in rows]


@router.get("", response_model=List[AlertRecord])
async def list_alerts(
    user_id: Optional[str] = Query(None, description="User ID to filter alerts (required)"),
    status: Optional[str] = Query(None, description="Optional status filter"),
    zone_id: Optional[str] = Query(None, description="Optional safe zone ID filter"),
    limit: int = Query(50, ge=1, le=200, description="Max results (default 50, capped at 200)"),
    actor: AuthenticatedActor = Depends(get_current_actor),
) -> List[AlertRecord]:
    """
    Retrieve persisted alert records scoped to a user query parameter.
    Rejects un-scoped requests to prevent cross-user data leakage.
    """
    if not user_id or not user_id.strip():
        raise HTTPException(
            status_code=400,
            detail="user_id query parameter is required to retrieve alerts.",
        )
    return await get_user_alerts(
        user_id=user_id.strip(),
        status=status,
        zone_id=zone_id,
        limit=limit,
        actor=actor,
    )


async def _load_alert_for_action(
    alert_id: str,
    actor: AuthenticatedActor,
    *,
    action: str,
) -> AlertRecordRow:
    """Validate alert_id, verify existence, enforce RBAC, and verify consent."""
    safe_alert_id = _validate_path_id(alert_id, "alert_id")
    is_legacy = not isinstance(actor, AuthenticatedActor) or actor.is_legacy_dev
    async with async_session() as session:
        target_row = (
            await session.execute(
                select(AlertRecordRow).where(AlertRecordRow.alert_id == safe_alert_id)
            )
        ).scalar_one_or_none()
    if target_row is None:
        raise HTTPException(status_code=404, detail="alert not found")

    await authorize_patient_access(actor, target_row.user_id, action=action)
    if not is_legacy and not await is_consented(target_row.user_id):
        raise HTTPException(status_code=403, detail="Consent not granted or revoked for this patient.")
    return target_row


@router.post("/sos")
async def trigger_sos_alert(
    payload: SOSAlertRequest,
    request: Request = None,
):
    """
    Trigger an explicit Tier-3 SOS emergency alert for a consented patient.
    Supports patient/assigned-caregiver JWTs and patient-bound device tokens (`mgd_...`).
    Bypassing H3 dismissal quarantine ensures SOS cannot be suppressed by prior safe dismissals.
    """
    actor = await _authenticate_sos_caller(request, payload.user_id)
    if not await is_consented(payload.user_id):
        raise HTTPException(status_code=403, detail="Consent not granted or revoked for this patient.")

    now = datetime.now(timezone.utc)
    async with get_patient_op_lock(payload.user_id):
        async with async_session() as session:
            grid_cell_id = await _resolve_sos_grid_cell(session, payload)
            existing_pending = (
                await session.execute(
                    select(AlertRecordRow)
                    .where(
                        AlertRecordRow.user_id == payload.user_id,
                        AlertRecordRow.zone_id == SOS_ZONE_ID,
                        AlertRecordRow.status == AlertStatus.PENDING.value,
                    )
                    .order_by(AlertRecordRow.timestamp.desc(), AlertRecordRow.alert_id.asc())
                )
            ).scalars().first()

            if existing_pending is not None:
                existing_ts = _normalize_utc(existing_pending.timestamp) or now
                existing_pending.timestamp = now if now >= existing_ts else existing_ts
                existing_pending.grid_cell_id = grid_cell_id
                existing_pending.alert_tier = 3
                row = existing_pending
                created = False
            else:
                row = AlertRecordRow(
                    alert_id=uuid4().hex,
                    user_id=payload.user_id,
                    grid_cell_id=grid_cell_id,
                    timestamp=now,
                    alert_tier=3,
                    status=AlertStatus.PENDING.value,
                    zone_id=SOS_ZONE_ID,
                    event_category=EventCategory.EMERGENCY_SOS.value,
                    urgency_level=UrgencyLevel.EMERGENCY.value,
                    source_type=(
                        AlertSourceType.PATIENT.value
                        if actor and not actor.is_legacy_dev and actor.role == "patient"
                        else AlertSourceType.CAREGIVER.value
                    ),
                    title="Emergency SOS Triggered",
                    evidence_summary=payload.note,
                )
                session.add(row)
                created = True

            await session.commit()
            await session.refresh(row)

    alert_record = _row_to_alert_record(row)
    alert_dict = alert_record.model_dump(mode="json")
    await _push_alert_ws_safe(payload.user_id, alert_dict)

    return {
        "status": "triggered" if created else "already_active",
        "created": created,
        "alert": alert_dict,
    }


@router.post("/incident", status_code=201)
async def create_safety_incident(
    payload: SafetyIncidentCreate,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """Record a categorized safety incident (e.g. FALL, DISTRESS, WANDERING) with explicit urgency."""
    await authorize_patient_access(actor, payload.user_id, action="dismiss_alert")
    if payload.lat is not None and payload.lng is not None:
        grid_cell_id = location_to_h3_cell(payload.lat, payload.lng)
    else:
        grid_cell_id = "incident_manual"

    tier_map = {
        UrgencyLevel.INFO: 1,
        UrgencyLevel.REVIEW: 2,
        UrgencyLevel.URGENT: 3,
        UrgencyLevel.EMERGENCY: 3,
    }
    alert_tier = tier_map[payload.urgency_level]
    now = datetime.now(timezone.utc)
    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    actor_role = "legacy_dev" if actor.is_legacy_dev else actor.role
    source_type = (
        AlertSourceType.CLINICIAN.value
        if actor_role == "clinician"
        else AlertSourceType.CAREGIVER.value
    )
    row = AlertRecordRow(
        alert_id=uuid4().hex,
        user_id=payload.user_id,
        grid_cell_id=grid_cell_id,
        timestamp=now,
        alert_tier=alert_tier,
        status=AlertStatus.PENDING.value,
        zone_id=payload.zone_id,
        event_category=payload.event_category.value,
        urgency_level=payload.urgency_level.value,
        source_type=source_type,
        title=payload.title.strip(),
        evidence_summary=payload.evidence_summary.strip() if payload.evidence_summary else None,
    )
    async with get_patient_op_lock(payload.user_id):
        async with async_session() as session:
            session.add(row)
            await record_audit_event(
                patient_id=payload.user_id,
                actor_id=actor_id,
                actor_role=actor_role,
                action="SAFETY_INCIDENT_RECORDED",
                entity_type="alert",
                entity_id=row.alert_id,
                session=session,
            )
            await session.commit()
            await session.refresh(row)

    alert_dict = _row_to_alert_record(row).model_dump(mode="json")
    await _push_alert_ws_safe(payload.user_id, alert_dict)
    return {"status": "created", "alert": alert_dict}


@router.post("/{alert_id}/resolve")
async def resolve_alert(
    alert_id: str,
    payload: Optional[AlertResolveRequest] = Body(default=None),
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """Resolve an active alert with responder attribution and resolution notes."""
    target_row = await _load_alert_for_action(alert_id, actor, action="dismiss_alert")
    safe_alert_id = target_row.alert_id

    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    actor_role = "legacy_dev" if actor.is_legacy_dev else actor.role
    now = datetime.now(timezone.utc)
    notes = payload.resolution_notes.strip() if payload and payload.resolution_notes else None
    responder = (
        payload.assigned_responder_id.strip()
        if payload and payload.assigned_responder_id
        else actor_id
    )

    ws_payload: Optional[dict[str, Any]] = None
    async with get_patient_op_lock(target_row.user_id):
        async with async_session() as session:
            claim_res = await session.execute(
                update(AlertRecordRow)
                .where(
                    AlertRecordRow.alert_id == safe_alert_id,
                    AlertRecordRow.status.in_(_ACTIVE_ALERT_STATUSES),
                )
                .values(
                    status=AlertStatus.RESOLVED.value,
                    resolved_at=now,
                    resolved_by=actor_id,
                    resolution_notes=notes,
                    assigned_responder_id=responder,
                )
            )
            if claim_res.rowcount == 0:
                await session.rollback()
                current = (
                    await session.execute(
                        select(AlertRecordRow).where(AlertRecordRow.alert_id == safe_alert_id)
                    )
                ).scalar_one_or_none()
                if current is None:
                    raise HTTPException(status_code=404, detail="Alert not found.")
                if current.status == AlertStatus.RESOLVED.value:
                    return {
                        "status": "already_resolved",
                        "alert_id": safe_alert_id,
                        "alert": _row_to_alert_record(current).model_dump(mode="json"),
                    }
                raise HTTPException(
                    status_code=409,
                    detail=f"Cannot resolve alert from status '{current.status}'.",
                )

            await record_audit_event(
                patient_id=target_row.user_id,
                actor_id=actor_id,
                actor_role=actor_role,
                action="ALERT_RESOLVED",
                entity_type="alert",
                entity_id=safe_alert_id,
                session=session,
            )
            await session.commit()
            updated = (
                await session.execute(
                    select(AlertRecordRow).where(AlertRecordRow.alert_id == safe_alert_id)
                )
            ).scalar_one()
            ws_payload = _row_to_alert_record(updated).model_dump(mode="json")

    if ws_payload is not None:
        await _push_alert_ws_safe(target_row.user_id, ws_payload)

    return {"status": "resolved", "alert_id": safe_alert_id, "alert": ws_payload}


@router.get("/{alert_id}")
async def get_alert(
    alert_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    alert_id = _validate_path_id(alert_id, "alert_id")
    async with async_session() as session:
        result = await session.execute(
            select(AlertRecordRow).where(AlertRecordRow.alert_id == alert_id)
        )
        row = result.scalar_one_or_none()
    if row is None:
        raise HTTPException(status_code=404, detail="alert not found")
    await authorize_patient_access(actor, row.user_id, action="read_patient_data")
    if not actor.is_legacy_dev and not await is_consented(row.user_id):
        raise HTTPException(status_code=403, detail="Consent not granted or revoked for this patient.")
    return _row_to_alert_record(row)


@router.post("/{alert_id}/acknowledge")
async def acknowledge_alert(
    alert_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """Transition an active PENDING alert to ACKNOWLEDGED without suppressing H3 sensitivity."""
    target_row = await _load_alert_for_action(alert_id, actor, action="dismiss_alert")
    safe_alert_id = target_row.alert_id
    now = datetime.now(timezone.utc)
    is_legacy = not isinstance(actor, AuthenticatedActor) or actor.is_legacy_dev
    ack_actor_id = None if is_legacy else actor.user_id

    ws_payload: Optional[dict[str, Any]] = None
    async with get_patient_op_lock(target_row.user_id):
        async with async_session() as session:
            claim_res = await session.execute(
                update(AlertRecordRow)
                .where(
                    AlertRecordRow.alert_id == safe_alert_id,
                    AlertRecordRow.status == AlertStatus.PENDING.value,
                )
                .values(
                    status=AlertStatus.ACKNOWLEDGED.value,
                    acknowledged_at=now,
                    acknowledged_by=ack_actor_id,
                )
            )
            existing = (
                await session.execute(
                    select(AlertRecordRow).where(AlertRecordRow.alert_id == safe_alert_id)
                )
            ).scalar_one_or_none()
            if existing is None:
                raise HTTPException(status_code=404, detail="alert not found")

            if claim_res.rowcount == 0:
                if existing.status == AlertStatus.ACKNOWLEDGED.value:
                    alert_dict = _row_to_alert_record(existing).model_dump(mode="json")
                    return {
                        "status": "already_acknowledged",
                        "alert_status": existing.status,
                        "acknowledged_at": alert_dict["acknowledged_at"],
                        "acknowledged_by": alert_dict["acknowledged_by"],
                        "alert": alert_dict,
                    }
                raise HTTPException(
                    status_code=409,
                    detail=f"Alert is already {existing.status} and cannot be acknowledged.",
                )

            await session.commit()
            await session.refresh(existing)
            ws_payload = _row_to_alert_record(existing).model_dump(mode="json")

    await _push_alert_ws_safe(target_row.user_id, ws_payload)
    return {
        "status": "acknowledged",
        "alert_status": AlertStatus.ACKNOWLEDGED.value,
        "acknowledged_at": ws_payload["acknowledged_at"],
        "acknowledged_by": ws_payload["acknowledged_by"],
        "alert": ws_payload,
    }


@router.post("/{alert_id}/escalate")
async def escalate_alert(
    alert_id: str,
    payload: Optional[EscalateAlertRequest] = Body(default=None),
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """
    Escalate an active PENDING or ACKNOWLEDGED alert to Tier-3 ESCALATED status
    for primary-to-secondary caregiver handoff and external webhook dispatch.
    """
    target_row = await _load_alert_for_action(alert_id, actor, action="manage_safety")
    safe_alert_id = target_row.alert_id
    now = datetime.now(timezone.utc)
    is_legacy = not isinstance(actor, AuthenticatedActor) or actor.is_legacy_dev
    escalated_by_id = None if is_legacy else actor.user_id

    ws_payload: Optional[dict[str, Any]] = None
    secondary_targets: List[dict[str, Any]] = []
    async with get_patient_op_lock(target_row.user_id):
        async with async_session() as session:
            claim_res = await session.execute(
                update(AlertRecordRow)
                .where(
                    AlertRecordRow.alert_id == safe_alert_id,
                    AlertRecordRow.status.in_([
                        AlertStatus.PENDING.value,
                        AlertStatus.ACKNOWLEDGED.value,
                    ]),
                )
                .values(
                    status=AlertStatus.ESCALATED.value,
                    alert_tier=3,
                    escalated_at=now,
                    escalated_by=escalated_by_id,
                )
            )
            existing = (
                await session.execute(
                    select(AlertRecordRow).where(AlertRecordRow.alert_id == safe_alert_id)
                )
            ).scalar_one_or_none()
            if existing is None:
                raise HTTPException(status_code=404, detail="alert not found")

            secondary_targets = await _get_secondary_caregiver_targets(session, existing.user_id)
            if claim_res.rowcount == 0:
                if existing.status == AlertStatus.ESCALATED.value:
                    alert_dict = _row_to_alert_record(existing).model_dump(mode="json")
                    return {
                        "status": "already_escalated",
                        "alert_status": existing.status,
                        "escalated_at": alert_dict["escalated_at"],
                        "escalated_by": alert_dict["escalated_by"],
                        "escalated_to": secondary_targets,
                        "alert": alert_dict,
                    }
                raise HTTPException(
                    status_code=409,
                    detail=f"Alert is already {existing.status} and cannot be escalated.",
                )

            await session.commit()
            await session.refresh(existing)
            ws_payload = _row_to_alert_record(existing).model_dump(mode="json")

    await _push_alert_ws_safe(target_row.user_id, ws_payload)
    return {
        "status": "escalated",
        "alert_status": AlertStatus.ESCALATED.value,
        "escalated_at": ws_payload["escalated_at"],
        "escalated_by": ws_payload["escalated_by"],
        "escalated_to": secondary_targets,
        "reason": payload.reason.strip() if payload and payload.reason else None,
        "alert": ws_payload,
    }


@router.post("/{alert_id}/dismiss")
async def dismiss_alert(
    alert_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    target_row = await _load_alert_for_action(alert_id, actor, action="dismiss_alert")
    safe_alert_id = target_row.alert_id
    now = datetime.now(timezone.utc)
    is_legacy = not isinstance(actor, AuthenticatedActor) or actor.is_legacy_dev

    ws_payload: Optional[dict[str, Any]] = None
    count = 0
    sensitivity_multiplier = 1.0
    async with get_patient_op_lock(target_row.user_id):
        async with async_session() as session:
            # Atomically claim an active alert first so concurrent duplicate requests
            # serialize cleanly and cannot double-increment cell quarantine counts.
            claim_res = await session.execute(
                update(AlertRecordRow)
                .where(
                    AlertRecordRow.alert_id == safe_alert_id,
                    AlertRecordRow.status.in_(_ACTIVE_ALERT_STATUSES),
                )
                .values(
                    status=AlertStatus.DISMISSED_SAFE.value,
                    dismissed_at=now,
                    dismissed_by=None if is_legacy else actor.user_id,
                )
            )

            if claim_res.rowcount == 0:
                existing = (
                    await session.execute(
                        select(AlertRecordRow).where(AlertRecordRow.alert_id == safe_alert_id)
                    )
                ).scalar_one_or_none()
                if existing is None:
                    raise HTTPException(status_code=404, detail="alert not found")

                if existing.status == AlertStatus.DISMISSED_SAFE.value:
                    cell_row = (
                        await session.execute(
                            select(CellDismissalStateRow).where(
                                CellDismissalStateRow.grid_cell_id == existing.grid_cell_id
                            )
                        )
                    ).scalar_one_or_none()
                    cell_state = row_to_cell_state(existing.grid_cell_id, cell_row)
                    return {
                        "status": "already_dismissed",
                        "alert_status": existing.status,
                        "dismissal_count_in_window": (
                            existing.dismissal_count_in_window
                            if existing.dismissal_count_in_window is not None
                            else len(cell_state.dismissal_timestamps)
                        ),
                        "cell_sensitivity_multiplier": cell_state.sensitivity_multiplier(),
                    }

                raise HTTPException(
                    status_code=409,
                    detail=f"Alert is already {existing.status} and cannot be dismissed.",
                )

            row = (
                await session.execute(
                    select(AlertRecordRow).where(AlertRecordRow.alert_id == safe_alert_id)
                )
            ).scalar_one()

            if getattr(row, "zone_id", None) == SOS_ZONE_ID:
                # SOS alerts never participate in wandering cell dismissal quarantine.
                row.dismissal_decay_clock_start = None
                row.dismissal_count_in_window = 0
                await session.commit()
                await session.refresh(row)
                ws_payload = _row_to_alert_record(row).model_dump(mode="json")
            else:
                await session.execute(
                    sqlite_insert(CellDismissalStateRow)
                    .values(
                        grid_cell_id=row.grid_cell_id,
                        decay_clock_start=None,
                        dismissal_timestamps="[]",
                    )
                    .on_conflict_do_nothing(index_elements=[CellDismissalStateRow.grid_cell_id])
                )
                cell_row = (
                    await session.execute(
                        select(CellDismissalStateRow).where(
                            CellDismissalStateRow.grid_cell_id == row.grid_cell_id
                        )
                    )
                ).scalar_one()

                cell_state = row_to_cell_state(row.grid_cell_id, cell_row)
                allowed, count = cell_state.register_dismissal(now)

                if not allowed:
                    # Roll back claim so the alert preserves its prior active status until recalibrated.
                    await session.rollback()
                    return {
                        "status": "recalibration_required",
                        "message": "Routine change detected. Add this route to the "
                                   "Safe Mobility Profile permanently?",
                    }

                cell_row.decay_clock_start = cell_state.decay_clock_start
                cell_row.dismissal_timestamps = json.dumps(
                    [ts.isoformat() for ts in cell_state.dismissal_timestamps]
                )
                row.dismissal_decay_clock_start = cell_state.decay_clock_start
                row.dismissal_count_in_window = count
                sensitivity_multiplier = cell_state.sensitivity_multiplier()
                await session.commit()
                await session.refresh(row)
                ws_payload = _row_to_alert_record(row).model_dump(mode="json")

    if ws_payload is not None:
        await _push_alert_ws_safe(target_row.user_id, ws_payload)

    return {
        "status": "dismissed",
        "dismissal_count_in_window": count,
        "cell_sensitivity_multiplier": sensitivity_multiplier,
    }


def _infer_event_category(row: AlertRecordRow) -> EventCategory:
    raw_cat = getattr(row, "event_category", None)
    if raw_cat:
        try:
            return EventCategory(raw_cat)
        except ValueError:
            pass
    zid = getattr(row, "zone_id", None)
    if zid == SOS_ZONE_ID:
        return EventCategory.EMERGENCY_SOS
    if zid == "gps_degradation":
        return EventCategory.SIGNAL_DEGRADED
    if zid == "telemetry_silence":
        return EventCategory.DEVICE_OFFLINE
    if zid in ("behavioral_escalation", "loop_detection", "group_separation"):
        return EventCategory.WANDERING
    return EventCategory.GEOFENCE_BREACH


def _infer_urgency_level(row: AlertRecordRow, category: EventCategory) -> UrgencyLevel:
    raw_urg = getattr(row, "urgency_level", None)
    if raw_urg:
        try:
            return UrgencyLevel(raw_urg)
        except ValueError:
            pass
    if category == EventCategory.EMERGENCY_SOS:
        return UrgencyLevel.EMERGENCY
    if row.alert_tier >= 3:
        return UrgencyLevel.URGENT
    if row.alert_tier == 2:
        return UrgencyLevel.REVIEW
    return UrgencyLevel.INFO


def _row_to_alert_record(row: AlertRecordRow) -> AlertRecord:
    """Reconstruct an AlertRecord Pydantic model from an SQLite row."""
    dismissal = None
    if row.dismissed_at is not None and row.zone_id != SOS_ZONE_ID:
        dismissed_at = _normalize_utc(row.dismissed_at)
        decay_clock = _normalize_utc(row.dismissal_decay_clock_start) or dismissed_at
        dismissal = Dismissal(
            dismissed_at=dismissed_at,
            decay_clock_start=decay_clock,
            dismissal_count_in_window=min(int(row.dismissal_count_in_window or 0), 3),
        )
    ts = _normalize_utc(row.timestamp) or row.timestamp
    category = _infer_event_category(row)
    urgency = _infer_urgency_level(row, category)
    raw_src = getattr(row, "source_type", None)
    source_type = None
    if raw_src:
        try:
            source_type = AlertSourceType(raw_src)
        except ValueError:
            source_type = None
    return AlertRecord(
        alert_id=row.alert_id,
        user_id=row.user_id,
        grid_cell_id=row.grid_cell_id,
        timestamp=ts,
        alert_tier=row.alert_tier,
        status=AlertStatus(row.status),
        dismissal=dismissal,
        zone_id=getattr(row, "zone_id", None),
        acknowledged_at=_normalize_utc(getattr(row, "acknowledged_at", None)),
        acknowledged_by=getattr(row, "acknowledged_by", None),
        escalated_at=_normalize_utc(getattr(row, "escalated_at", None)),
        escalated_by=getattr(row, "escalated_by", None),
        event_category=category,
        urgency_level=urgency,
        source_type=source_type,
        title=getattr(row, "title", None),
        evidence_summary=getattr(row, "evidence_summary", None),
        assigned_responder_id=getattr(row, "assigned_responder_id", None),
        resolved_at=_normalize_utc(getattr(row, "resolved_at", None)),
        resolved_by=getattr(row, "resolved_by", None),
        resolution_notes=getattr(row, "resolution_notes", None),
    )
