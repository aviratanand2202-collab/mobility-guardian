"""
Phase 4 Endpoints: Descriptive Longitudinal Trends & Optional FHIR R4 Bundle Export.

Does NOT invent clinical thresholds, diagnoses, or unvalidated automated escalation rules.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, Query
from sqlalchemy import desc, select

from app.db import (
    AlertRecordRow,
    CareObservationRow,
    MedicationRow,
    PatientCareProfileRow,
    PatientClinicalRecordRow,
    UserRow,
    async_session,
)
from app.models import validate_safe_identifier
from app.routers.consent import require_care_consent_not_fully_revoked
from app.services.audit_service import record_audit_event
from app.services.auth_service import (
    AuthenticatedActor,
    authorize_patient_access,
    get_current_actor,
)

router = APIRouter()


@router.get("/trends/{patient_id}")
async def get_longitudinal_care_trends(
    patient_id: str,
    days: int = Query(14, ge=7, le=90),
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """
    Descriptive longitudinal summary of recorded care observations and safety events.
    Explicitly reports data completeness, provenance, and unvalidated informational status.
    """
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="read_medical")
    await require_care_consent_not_fully_revoked(safe_pid)

    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)

    async with async_session() as session:
        obs_rows = (
            await session.execute(
                select(CareObservationRow)
                .where(
                    CareObservationRow.patient_id == safe_pid,
                    CareObservationRow.observed_at >= cutoff,
                )
                .order_by(desc(CareObservationRow.observed_at))
            )
        ).scalars().all()
        alert_rows = (
            await session.execute(
                select(AlertRecordRow)
                .where(
                    AlertRecordRow.user_id == safe_pid,
                    AlertRecordRow.timestamp >= cutoff,
                )
                .order_by(desc(AlertRecordRow.timestamp))
            )
        ).scalars().all()

    obs_counts: dict[str, int] = {}
    logged_days: set[str] = set()
    for o in obs_rows:
        obs_counts[o.observation_type] = obs_counts.get(o.observation_type, 0) + 1
        if o.observed_at:
            logged_days.add(o.observed_at.date().isoformat())

    alert_counts: dict[str, int] = {}
    for a in alert_rows:
        cat = a.event_category or (a.zone_id or "GEOFENCE_BREACH")
        alert_counts[cat] = alert_counts.get(cat, 0) + 1

    completeness_ratio = round(len(logged_days) / float(days), 3)
    sufficient = len(logged_days) >= 3

    return {
        "patient_id": safe_pid,
        "window_days": days,
        "window_start": cutoff.isoformat(),
        "window_end": now.isoformat(),
        "clinical_validation_status": "INFORMATIONAL_UNVALIDATED",
        "disclaimer": (
            "Descriptive summary of recorded entries only. Not a medical diagnosis, clinical decision, "
            "or validated predictive threshold."
        ),
        "data_completeness": {
            "days_with_care_observations": len(logged_days),
            "window_days": days,
            "completeness_ratio": completeness_ratio,
            "sufficient_for_trend": sufficient,
            "uncertainty_note": (
                "Fewer than 3 days of recorded care observations in this window; interpret with caution."
                if not sufficient
                else "Reflects caregiver/clinician-logged entries only; unlogged days are not assumed normal."
            ),
        },
        "caregiver_recorded_observations": {
            "source": "caregiver_or_clinician_recorded",
            "total": len(obs_rows),
            "by_type": obs_counts,
        },
        "safety_events": {
            "source": "alert_records",
            "total": len(alert_rows),
            "by_category": alert_counts,
        },
    }


@router.get("/fhir/export/{patient_id}")
async def export_fhir_r4_bundle(
    patient_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """
    Optional FHIR R4 Collection Bundle built strictly from stored data and provenance.
    Never fabricates clinical codes or missing fields.
    """
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="read_medical")
    await require_care_consent_not_fully_revoked(safe_pid)

    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    actor_role = "legacy_dev" if actor.is_legacy_dev else actor.role

    async with async_session() as session:
        user_row = (
            await session.execute(select(UserRow).where(UserRow.user_id == safe_pid))
        ).scalar_one_or_none()
        profile_row = (
            await session.execute(
                select(PatientCareProfileRow).where(PatientCareProfileRow.patient_id == safe_pid)
            )
        ).scalar_one_or_none()
        clin_rows = (
            await session.execute(
                select(PatientClinicalRecordRow).where(
                    PatientClinicalRecordRow.patient_id == safe_pid,
                    PatientClinicalRecordRow.superseded_at.is_(None),
                )
            )
        ).scalars().all()
        med_rows = (
            await session.execute(
                select(MedicationRow).where(MedicationRow.patient_id == safe_pid)
            )
        ).scalars().all()
        obs_rows = (
            await session.execute(
                select(CareObservationRow)
                .where(CareObservationRow.patient_id == safe_pid)
                .order_by(desc(CareObservationRow.observed_at))
                .limit(100)
            )
        ).scalars().all()

        await record_audit_event(
            patient_id=safe_pid,
            actor_id=actor_id,
            actor_role=actor_role,
            action="FHIR_BUNDLE_EXPORTED",
            entity_type="fhir_bundle",
            entity_id=safe_pid,
            session=session,
        )
        await session.commit()

    entries: list[dict[str, Any]] = []
    patient_res: dict[str, Any] = {
        "resourceType": "Patient",
        "id": safe_pid,
    }
    if user_row and user_row.display_name:
        patient_res["name"] = [{"text": user_row.display_name}]
    if profile_row and profile_row.preferred_language:
        patient_res["communication"] = [{"language": {"text": profile_row.preferred_language}}]
    entries.append({"resource": patient_res})

    verif_map = {
        "CLINICIAN_CONFIRMED": "confirmed",
        "SUSPECTED": "provisional",
        "CAREGIVER_REPORTED": "unconfirmed",
        "TRANSCRIBED_FROM_CLINICIAN_DOCUMENT": "unconfirmed",
    }
    for c in clin_rows:
        if c.record_type == "DIAGNOSIS":
            entries.append({
                "resource": {
                    "resourceType": "Condition",
                    "id": c.record_id,
                    "subject": {"reference": f"Patient/{safe_pid}"},
                    "verificationStatus": {
                        "coding": [{"code": verif_map.get(c.certainty_status, "unconfirmed")}]
                    },
                    "code": {"text": c.title},
                    "recordedDate": c.created_at.isoformat() if c.created_at else None,
                }
            })

    med_status_map = {
        "DISCONTINUED": "stopped",
        "HELD": "on-hold",
        "CONTINUED": "active",
        "NEW": "active",
        "CHANGED": "active",
    }
    for m in med_rows:
        entries.append({
            "resource": {
                "resourceType": "MedicationRequest",
                "id": m.med_id,
                "status": med_status_map.get(m.reconciliation_status, "unknown"),
                "intent": "order",
                "subject": {"reference": f"Patient/{safe_pid}"},
                "medicationCodeableConcept": {"text": f"{m.name} {m.prescribed_dose} ({m.route})"},
                "dosageInstruction": [{"text": m.instructions or m.frequency_text}],
            }
        })

    for o in obs_rows:
        entries.append({
            "resource": {
                "resourceType": "Observation",
                "id": o.obs_id,
                "status": "final",
                "subject": {"reference": f"Patient/{safe_pid}"},
                "code": {"text": o.observation_type},
                "effectiveDateTime": o.observed_at.isoformat() if o.observed_at else None,
                "valueString": o.notes or o.details_json,
            }
        })

    return {
        "resourceType": "Bundle",
        "id": f"fhir_{uuid4().hex[:12]}",
        "type": "collection",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "entry": entries,
    }
