"""
Patient Care Profile, Append-Only Clinical Context & Non-PII Audit Endpoints (Phase 1).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, List
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import desc, select

from app.db import (
    AuditEventRow,
    PatientCareProfileRow,
    PatientClinicalRecordRow,
    async_session,
)
from app.models import (
    ClinicalCertaintyStatus,
    ClinicalRecordCreate,
    ClinicalRecordResponse,
    ClinicalRecordType,
    PatientCareProfileResponse,
    PatientCareProfileUpsert,
    validate_safe_identifier,
)
from app.routers.consent import require_care_consent_not_fully_revoked
from app.services.audit_service import compute_patient_ref_hmac, record_audit_event
from app.services.auth_service import (
    AuthenticatedActor,
    authorize_patient_access,
    get_current_actor,
)
from app.services.telemetry_monitor import get_patient_op_lock

router = APIRouter()


def _safe_json_loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _row_to_profile(patient_id: str, row: PatientCareProfileRow | None) -> PatientCareProfileResponse:
    if row is None:
        return PatientCareProfileResponse(patient_id=patient_id)
    return PatientCareProfileResponse(
        patient_id=row.patient_id,
        emergency_contacts=_safe_json_loads(row.emergency_contacts_json, []),
        allergies=_safe_json_loads(row.allergies_json, []),
        comorbidities=_safe_json_loads(row.comorbidities_json, []),
        communication_needs=row.communication_needs,
        preferred_language=row.preferred_language,
        baseline_cognition_notes=row.baseline_cognition_notes,
        baseline_mobility_notes=row.baseline_mobility_notes,
        mobility_aids=row.mobility_aids,
        supervision_requirement=row.supervision_requirement,
        known_triggers=_safe_json_loads(row.known_triggers_json, []),
        calming_strategies=_safe_json_loads(row.calming_strategies_json, []),
        safety_instructions=row.safety_instructions,
        updated_by=row.updated_by,
        updated_at=row.updated_at,
    )


def _row_to_clinical(row: PatientClinicalRecordRow) -> ClinicalRecordResponse:
    return ClinicalRecordResponse(
        record_id=row.record_id,
        patient_id=row.patient_id,
        record_type=ClinicalRecordType(row.record_type),
        title=row.title,
        clinical_stage=row.clinical_stage,
        certainty_status=ClinicalCertaintyStatus(row.certainty_status),
        details=row.details,
        source_label=row.source_label,
        effective_from=row.effective_from,
        superseded_at=row.superseded_at,
        superseded_by_record_id=row.superseded_by_record_id,
        author_id=row.author_id,
        author_role=row.author_role,
        created_at=row.created_at,
    )


@router.get("/profile/{patient_id}", response_model=PatientCareProfileResponse)
async def get_patient_care_profile(
    patient_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="read_medical")
    await require_care_consent_not_fully_revoked(safe_pid)
    async with async_session() as session:
        row = (
            await session.execute(
                select(PatientCareProfileRow).where(PatientCareProfileRow.patient_id == safe_pid)
            )
        ).scalar_one_or_none()
    return _row_to_profile(safe_pid, row)


@router.put("/profile/{patient_id}", response_model=PatientCareProfileResponse)
async def upsert_patient_care_profile(
    patient_id: str,
    payload: PatientCareProfileUpsert,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="manage_safety")
    await require_care_consent_not_fully_revoked(safe_pid)

    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    actor_role = "legacy_dev" if actor.is_legacy_dev else actor.role
    now = datetime.now(timezone.utc)

    async with get_patient_op_lock(safe_pid):
        async with async_session() as session:
            row = (
                await session.execute(
                    select(PatientCareProfileRow).where(PatientCareProfileRow.patient_id == safe_pid)
                )
            ).scalar_one_or_none()
            if row is None:
                row = PatientCareProfileRow(patient_id=safe_pid)
                session.add(row)

            row.emergency_contacts_json = json.dumps([c.model_dump() for c in payload.emergency_contacts])
            row.allergies_json = json.dumps([a.model_dump() for a in payload.allergies])
            row.comorbidities_json = json.dumps([c.strip() for c in payload.comorbidities if c.strip()])
            row.communication_needs = payload.communication_needs.strip() if payload.communication_needs else None
            row.preferred_language = payload.preferred_language.strip() if payload.preferred_language else None
            row.baseline_cognition_notes = (
                payload.baseline_cognition_notes.strip() if payload.baseline_cognition_notes else None
            )
            row.baseline_mobility_notes = (
                payload.baseline_mobility_notes.strip() if payload.baseline_mobility_notes else None
            )
            row.mobility_aids = payload.mobility_aids.strip() if payload.mobility_aids else None
            row.supervision_requirement = (
                payload.supervision_requirement.strip() if payload.supervision_requirement else None
            )
            row.known_triggers_json = json.dumps([t.strip() for t in payload.known_triggers if t.strip()])
            row.calming_strategies_json = json.dumps([s.strip() for s in payload.calming_strategies if s.strip()])
            row.safety_instructions = payload.safety_instructions.strip() if payload.safety_instructions else None
            row.updated_by = actor_id
            row.updated_at = now

            await record_audit_event(
                patient_id=safe_pid,
                actor_id=actor_id,
                actor_role=actor_role,
                action="CARE_PROFILE_UPDATED",
                entity_type="patient_care_profile",
                entity_id=safe_pid,
                session=session,
            )
            await session.commit()
            await session.refresh(row)
    return _row_to_profile(safe_pid, row)


@router.get("/clinical/{patient_id}", response_model=List[ClinicalRecordResponse])
async def list_clinical_records(
    patient_id: str,
    include_superseded: bool = True,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="read_medical")
    await require_care_consent_not_fully_revoked(safe_pid)
    async with async_session() as session:
        stmt = select(PatientClinicalRecordRow).where(PatientClinicalRecordRow.patient_id == safe_pid)
        if not include_superseded:
            stmt = stmt.where(PatientClinicalRecordRow.superseded_at.is_(None))
        stmt = stmt.order_by(desc(PatientClinicalRecordRow.created_at))
        rows = (await session.execute(stmt)).scalars().all()
    return [_row_to_clinical(r) for r in rows]


@router.post("/clinical/{patient_id}", response_model=ClinicalRecordResponse, status_code=status.HTTP_201_CREATED)
async def add_clinical_record(
    patient_id: str,
    payload: ClinicalRecordCreate,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """Append a clinical record; never overwrites prior records and prevents caregiver impersonation of clinicians."""
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="write_clinical")
    await require_care_consent_not_fully_revoked(safe_pid)

    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    actor_role = "legacy_dev" if actor.is_legacy_dev else actor.role

    # Strict provenance guard: non-clinicians cannot claim CLINICIAN_CONFIRMED directly.
    if (
        payload.certainty_status == ClinicalCertaintyStatus.CLINICIAN_CONFIRMED
        and actor_role not in ("clinician", "legacy_dev")
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Only a clinician account can record CLINICIAN_CONFIRMED entries. "
                "Use TRANSCRIBED_FROM_CLINICIAN_DOCUMENT or CAREGIVER_REPORTED."
            ),
        )

    now = datetime.now(timezone.utc)
    new_id = f"clin_{uuid4().hex[:14]}"
    effective_from = payload.effective_from or now

    async with get_patient_op_lock(safe_pid):
        async with async_session() as session:
            if payload.supersedes_record_id:
                safe_sup = validate_safe_identifier(payload.supersedes_record_id, "supersedes_record_id")
                prev = (
                    await session.execute(
                        select(PatientClinicalRecordRow).where(
                            PatientClinicalRecordRow.record_id == safe_sup,
                            PatientClinicalRecordRow.patient_id == safe_pid,
                        )
                    )
                ).scalar_one_or_none()
                if prev is None:
                    raise HTTPException(status_code=404, detail="Record to supersede not found.")
                if prev.superseded_at is not None:
                    raise HTTPException(status_code=409, detail="Target record is already superseded.")
                prev.superseded_at = now
                prev.superseded_by_record_id = new_id

            row = PatientClinicalRecordRow(
                record_id=new_id,
                patient_id=safe_pid,
                record_type=payload.record_type.value,
                title=payload.title.strip(),
                clinical_stage=payload.clinical_stage.strip() if payload.clinical_stage else None,
                certainty_status=payload.certainty_status.value,
                details=payload.details.strip() if payload.details else None,
                source_label=payload.source_label.strip() if payload.source_label else None,
                effective_from=effective_from,
                author_id=actor_id,
                author_role=actor_role,
                created_at=now,
            )
            session.add(row)
            await record_audit_event(
                patient_id=safe_pid,
                actor_id=actor_id,
                actor_role=actor_role,
                action="CLINICAL_RECORD_ADDED",
                entity_type="patient_clinical_record",
                entity_id=new_id,
                session=session,
            )
            await session.commit()
            await session.refresh(row)

    return _row_to_clinical(row)


@router.get("/audit/{patient_id}")
async def list_patient_audit_events(
    patient_id: str,
    limit: int = 50,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="manage_safety")
    await require_care_consent_not_fully_revoked(safe_pid)
    hmac_ref = compute_patient_ref_hmac(safe_pid)
    bounded = max(1, min(limit, 200))
    async with async_session() as session:
        rows = (
            await session.execute(
                select(AuditEventRow)
                .where(AuditEventRow.patient_ref_hmac == hmac_ref)
                .order_by(desc(AuditEventRow.occurred_at))
                .limit(bounded)
            )
        ).scalars().all()
    return [
        {
            "event_id": r.event_id,
            "actor_id": r.actor_id,
            "actor_role": r.actor_role,
            "action": r.action,
            "entity_type": r.entity_type,
            "entity_id": r.entity_id,
            "outcome": r.outcome,
            "occurred_at": r.occurred_at.isoformat() if r.occurred_at else None,
        }
        for r in rows
    ]
