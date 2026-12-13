"""
Consent endpoints (spec §2.7 dual-consent workflow). No telemetry should
be accepted for a user_id without a granted ConsentRecord on file.
"""
from datetime import datetime, timezone
import inspect
import secrets
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from sqlalchemy import select, update

from app.db import (
    async_session,
    AlertRecordRow,
    CompanionSessionRow,
    ConsentRecordRow,
    GroupSeparationStateRow,
)
from app.models import (
    AlertStatus,
    CompanionSessionStatus,
    ConsentRecord,
    ConsentRevokeRequest,
    ConsentRevokeScope,
    EndUserConsent,
    GuardianConsent,
    validate_safe_identifier,
)
from app.config import get_erasure_admin_token
from app.services.audit_service import record_audit_event
from app.services.auth_service import (
    AuthenticatedActor,
    authorize_patient_access,
    enforce_https_request,
    get_current_actor,
)
from app.services.telemetry_monitor import get_patient_op_lock
from app.websocket.risk_stream import close_user_connections

router = APIRouter()


def _validate_path_id(value: str, field_name: str = "user_id") -> str:
    try:
        return validate_safe_identifier(value, field_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@router.post("/record")
async def record_consent(
    consent: ConsentRecord,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    effective_actor = (
        actor
        if isinstance(actor, AuthenticatedActor)
        else AuthenticatedActor(user_id="__legacy_dev__", role="legacy_dev", is_legacy_dev=True)
    )
    await authorize_patient_access(actor, consent.user_id, action="manage_consent")

    async with get_patient_op_lock(consent.user_id):
        async with async_session() as session:
            existing = (
                await session.execute(
                    select(ConsentRecordRow).where(
                        ConsentRecordRow.user_id == consent.user_id
                    )
                )
            ).scalar_one_or_none()

            # Patient self-update may grant/revoke end_user_consent or revoke overall consent,
            # but cannot fabricate guardian approval without a primary guardian.
            if effective_actor.role == "patient" and not effective_actor.is_legacy_dev:
                guardian_granted = bool(existing.guardian_granted) if existing is not None else False
                guardian_granted_at = (
                    existing.guardian_granted_at
                    if existing is not None
                    else consent.guardian_consent.granted_at
                )
                guardian_id = existing.guardian_id if existing is not None else consent.guardian_consent.guardian_id
                if consent.guardian_consent.granted and not guardian_granted:
                    raise HTTPException(
                        status_code=403,
                        detail="Primary guardian authorization is required for guardian consent.",
                    )
                if not consent.guardian_consent.granted:
                    guardian_granted = False
                end_user_applicable = (
                    existing.end_user_consent_applicable
                    if existing is not None
                    else consent.end_user_consent_applicable
                )
                end_user_granted = (
                    consent.end_user_consent.granted
                    if consent.end_user_consent is not None
                    else (existing.end_user_granted if existing is not None else None)
                )
                end_user_granted_at = (
                    consent.end_user_consent.granted_at
                    if consent.end_user_consent is not None
                    else (existing.end_user_granted_at if existing is not None else None)
                )
            else:
                guardian_granted = consent.guardian_consent.granted
                guardian_granted_at = consent.guardian_consent.granted_at
                guardian_id = (
                    consent.guardian_consent.guardian_id
                    if effective_actor.is_legacy_dev
                    else effective_actor.user_id
                )
                end_user_applicable = consent.end_user_consent_applicable
                end_user_granted = (
                    consent.end_user_consent.granted
                    if consent.end_user_consent else None
                )
                end_user_granted_at = (
                    consent.end_user_consent.granted_at
                    if consent.end_user_consent else None
                )

            is_granted_now = bool(
                guardian_granted
                and (not end_user_applicable or bool(end_user_granted))
            )

            row = ConsentRecordRow(
                user_id=consent.user_id,
                guardian_granted=guardian_granted,
                guardian_granted_at=guardian_granted_at,
                guardian_id=guardian_id,
                end_user_consent_applicable=end_user_applicable,
                end_user_granted=end_user_granted,
                end_user_granted_at=end_user_granted_at,
                data_retention_ack=consent.data_retention_ack,
                safe_zones_managed=(
                    bool(existing.safe_zones_managed)
                    if existing is not None
                    else False
                ),
                last_valid_evaluated_at=(
                    existing.last_valid_evaluated_at
                    if existing is not None
                    else None
                ),
                last_valid_output_json=(
                    existing.last_valid_output_json
                    if existing is not None
                    else None
                ),
                last_degraded_evaluated_at=(
                    existing.last_degraded_evaluated_at
                    if existing is not None
                    else None
                ),
                last_degraded_output_json=(
                    existing.last_degraded_output_json
                    if existing is not None
                    else None
                ),
                gps_degraded_since=(
                    existing.gps_degraded_since
                    if existing is not None and is_granted_now
                    else None
                ),
                last_telemetry_received_at=(
                    existing.last_telemetry_received_at
                    if existing is not None and is_granted_now
                    else None
                ),
                care_consent_revoked=(False if is_granted_now else (bool(existing.care_consent_revoked) if existing is not None else False)),
                updated_by=None if effective_actor.is_legacy_dev else effective_actor.user_id,
            )
            await session.merge(row)
            if not is_granted_now:
                await session.execute(
                    update(CompanionSessionRow)
                    .where(
                        CompanionSessionRow.patient_id == consent.user_id,
                        CompanionSessionRow.status.in_([
                            CompanionSessionStatus.ACTIVE.value,
                            CompanionSessionStatus.PENDING_INVITE.value,
                        ]),
                    )
                    .values(
                        status=CompanionSessionStatus.REVOKED.value,
                        consent_granted=False,
                    )
                )
                revoked_now = datetime.now(timezone.utc)
                await session.execute(
                    update(AlertRecordRow)
                    .where(
                        AlertRecordRow.user_id == consent.user_id,
                        AlertRecordRow.zone_id.in_(["telemetry_silence", "gps_degradation", "group_separation"]),
                        AlertRecordRow.status == AlertStatus.PENDING.value,
                    )
                    .values(
                        status=AlertStatus.AUTO_RESOLVED.value,
                        timestamp=revoked_now,
                    )
                )
                await session.execute(
                    update(GroupSeparationStateRow)
                    .where(GroupSeparationStateRow.patient_id == consent.user_id)
                    .values(
                        session_id=None,
                        status="ACCOMPANIMENT_UNVERIFIED",
                        consecutive_separated=0,
                        consecutive_united=0,
                        active_alert_id=None,
                        updated_at=revoked_now,
                    )
                )
            await record_audit_event(
                patient_id=consent.user_id,
                actor_id="legacy_dev" if effective_actor.is_legacy_dev else effective_actor.user_id,
                actor_role="legacy_dev" if effective_actor.is_legacy_dev else effective_actor.role,
                action="CONSENT_RECORDED" if is_granted_now else "CONSENT_REVOKED",
                entity_type="consent_record",
                entity_id=consent.user_id,
                session=session,
            )
            await session.commit()

    if not is_granted_now:
        await close_user_connections(consent.user_id, code=1008, reason="Consent revoked")

    return {"status": "recorded", "user_id": consent.user_id}


@router.post("/revoke")
async def revoke_consent(
    payload: ConsentRevokeRequest,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """
    Revoke telemetry/monitoring consent (or all consent) while preserving authorized
    care profile and clinical records unless explicit data erasure is requested.
    """
    effective_actor = (
        actor
        if isinstance(actor, AuthenticatedActor)
        else AuthenticatedActor(user_id="__legacy_dev__", role="legacy_dev", is_legacy_dev=True)
    )
    await authorize_patient_access(actor, payload.user_id, action="manage_consent")

    now = datetime.now(timezone.utc)
    actor_id = "legacy_dev" if effective_actor.is_legacy_dev else effective_actor.user_id
    actor_role = "legacy_dev" if effective_actor.is_legacy_dev else effective_actor.role

    async with get_patient_op_lock(payload.user_id):
        async with async_session() as session:
            existing = (
                await session.execute(
                    select(ConsentRecordRow).where(ConsentRecordRow.user_id == payload.user_id)
                )
            ).scalar_one_or_none()
            if existing is None:
                raise HTTPException(status_code=404, detail="Consent record not found.")

            if effective_actor.role == "patient" and not effective_actor.is_legacy_dev:
                if existing.end_user_consent_applicable:
                    existing.end_user_granted = False
                    existing.end_user_granted_at = now
                else:
                    existing.guardian_granted = False
            else:
                existing.guardian_granted = False
                if existing.end_user_consent_applicable:
                    existing.end_user_granted = False
                    existing.end_user_granted_at = now

            existing.gps_degraded_since = None
            existing.last_telemetry_received_at = None
            if payload.scope == ConsentRevokeScope.ALL:
                existing.care_consent_revoked = True
            existing.updated_by = None if effective_actor.is_legacy_dev else effective_actor.user_id

            await session.execute(
                update(CompanionSessionRow)
                .where(
                    CompanionSessionRow.patient_id == payload.user_id,
                    CompanionSessionRow.status.in_([
                        CompanionSessionStatus.ACTIVE.value,
                        CompanionSessionStatus.PENDING_INVITE.value,
                    ]),
                )
                .values(
                    status=CompanionSessionStatus.REVOKED.value,
                    consent_granted=False,
                )
            )
            await session.execute(
                update(AlertRecordRow)
                .where(
                    AlertRecordRow.user_id == payload.user_id,
                    AlertRecordRow.zone_id.in_(["telemetry_silence", "gps_degradation", "group_separation"]),
                    AlertRecordRow.status == AlertStatus.PENDING.value,
                )
                .values(status=AlertStatus.AUTO_RESOLVED.value, timestamp=now)
            )
            await session.execute(
                update(GroupSeparationStateRow)
                .where(GroupSeparationStateRow.patient_id == payload.user_id)
                .values(
                    session_id=None,
                    status="ACCOMPANIMENT_UNVERIFIED",
                    consecutive_separated=0,
                    consecutive_united=0,
                    active_alert_id=None,
                    updated_at=now,
                )
            )

            await record_audit_event(
                patient_id=payload.user_id,
                actor_id=actor_id,
                actor_role=actor_role,
                action="CONSENT_REVOKED",
                entity_type="consent_record",
                entity_id=payload.user_id,
                session=session,
            )
            await session.commit()

    await close_user_connections(payload.user_id, code=1008, reason="Consent revoked")
    return {
        "status": "revoked",
        "user_id": payload.user_id,
        "scope": payload.scope.value,
        "care_records_preserved": payload.scope == ConsentRevokeScope.TELEMETRY,
    }


@router.delete("/{user_id}/data")
async def erase_patient_records(
    user_id: str,
    request: Request,
    delete_account: bool = Query(False, description="Also delete the patient login account row (role=patient)"),
    x_admin_erasure_token: Optional[str] = Header(default=None, alias="X-Admin-Erasure-Token"),
):
    """
    Irreversibly erase all persisted and in-memory data scoped to a patient.

    Authorization:
    - Strictly restricted to EITHER the patient themselves (`role == "patient"` for `user_id`)
      OR an explicit configured administrative erasure token (`X-Admin-Erasure-Token` matching
      `ERASURE_ADMIN_TOKEN`), or the local operator CLI (`backend/scripts/data_lifecycle.py`).
    - Caregiver consent-management permission (`primary_guardian`) alone is explicitly rejected (403).
    """
    from app.services.data_lifecycle import erase_patient_data

    enforce_https_request(request)
    safe_uid = _validate_path_id(user_id, "user_id")

    admin_token_cfg = get_erasure_admin_token()
    requester: Optional[str] = None
    if x_admin_erasure_token is not None:
        if not admin_token_cfg or not secrets.compare_digest(x_admin_erasure_token.strip(), admin_token_cfg):
            raise HTTPException(
                status_code=403,
                detail="Invalid or unconfigured administrative erasure token.",
            )
        requester = "admin_erasure_token"
    else:
        override = request.app.dependency_overrides.get(get_current_actor)
        if override is not None:
            actor = override()
            if inspect.isawaitable(actor):
                actor = await actor
        else:
            actor = await get_current_actor(request)
        if actor.is_legacy_dev or actor.role != "patient" or actor.user_id != safe_uid:
            raise HTTPException(
                status_code=403,
                detail=(
                    "Permanent patient data erasure may only be performed by the patient themselves "
                    "or an explicitly authorized administrative mechanism."
                ),
            )
        requester = actor.user_id

    return await erase_patient_data(
        safe_uid,
        delete_user_account=delete_account,
        requested_by=requester,
    )


@router.get("/{user_id}")
async def get_consent(
    user_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_uid = _validate_path_id(user_id, "user_id")
    await authorize_patient_access(actor, safe_uid, action="read_consent")
    async with async_session() as session:
        result = await session.execute(
            select(ConsentRecordRow).where(
                ConsentRecordRow.user_id == safe_uid
            )
        )
        row = result.scalar_one_or_none()
    if row is None:
        return {"status": "not_found", "user_id": safe_uid}
    return _row_to_consent_record(row)


async def is_consented(user_id: str) -> bool:
    async with async_session() as session:
        result = await session.execute(
            select(ConsentRecordRow).where(
                ConsentRecordRow.user_id == user_id
            )
        )
        row = result.scalar_one_or_none()
    if row is None or not row.guardian_granted:
        return False
    if row.end_user_consent_applicable:
        return bool(row.end_user_granted)
    return True


async def require_care_consent_not_fully_revoked(user_id: str) -> None:
    """
    Allow authorized care-record reads/writes when telemetry consent was never set or only
    `scope="telemetry"` was withdrawn, but fail closed (403) when `scope="all"` was revoked.
    """
    async with async_session() as session:
        row = (
            await session.execute(
                select(ConsentRecordRow).where(ConsentRecordRow.user_id == user_id)
            )
        ).scalar_one_or_none()
    if row is not None and bool(getattr(row, "care_consent_revoked", False)):
        raise HTTPException(
            status_code=403,
            detail="Full care and monitoring consent has been revoked for this patient.",
        )


def _row_to_consent_record(row: ConsentRecordRow) -> ConsentRecord:
    """Reconstruct a ConsentRecord Pydantic model from a DB row."""
    end_user_consent = None
    if row.end_user_granted is not None and row.end_user_granted_at is not None:
        end_user_consent = EndUserConsent(
            granted=row.end_user_granted,
            granted_at=row.end_user_granted_at,
        )
    return ConsentRecord(
        user_id=row.user_id,
        guardian_consent=GuardianConsent(
            granted=row.guardian_granted,
            granted_at=row.guardian_granted_at,
            guardian_id=row.guardian_id,
        ),
        end_user_consent_applicable=row.end_user_consent_applicable,
        end_user_consent=end_user_consent,
        data_retention_ack=row.data_retention_ack,
    )

