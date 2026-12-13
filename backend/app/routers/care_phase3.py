"""
Phase 3 Endpoints: Typed Daily Care Observations & Care Summaries.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from typing import Any, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import desc, select

from app.db import CareObservationRow, CareTaskRow, async_session
from app.models import CareObservationCreate, validate_safe_identifier
from app.routers.consent import require_care_consent_not_fully_revoked
from app.services.audit_service import record_audit_event
from app.services.auth_service import (
    AuthenticatedActor,
    authorize_patient_access,
    get_current_actor,
)
from app.services.telemetry_monitor import get_patient_op_lock

router = APIRouter()


def _obs_to_dict(row: CareObservationRow) -> dict[str, Any]:
    try:
        details = json.loads(row.details_json) if row.details_json else {}
    except Exception:
        details = {}
    return {
        "obs_id": row.obs_id,
        "patient_id": row.patient_id,
        "observation_type": row.observation_type,
        "observed_at": row.observed_at.isoformat() if row.observed_at else None,
        "recorded_at": row.recorded_at.isoformat() if row.recorded_at else None,
        "source_kind": row.source_kind,
        "author_id": row.author_id,
        "author_role": row.author_role,
        "severity": row.severity,
        "details": details,
        "notes": row.notes,
        "supersedes_obs_id": row.supersedes_obs_id,
    }


@router.get("/observations/{patient_id}")
async def list_care_observations(
    patient_id: str,
    observation_type: Optional[str] = None,
    limit: int = 50,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="read_medical")
    await require_care_consent_not_fully_revoked(safe_pid)
    async with async_session() as session:
        stmt = select(CareObservationRow).where(CareObservationRow.patient_id == safe_pid)
        if observation_type:
            stmt = stmt.where(CareObservationRow.observation_type == observation_type.strip())
        stmt = stmt.order_by(desc(CareObservationRow.observed_at)).limit(max(1, min(limit, 200)))
        rows = (await session.execute(stmt)).scalars().all()
    return [_obs_to_dict(r) for r in rows]


@router.post("/observations/{patient_id}", status_code=status.HTTP_201_CREATED)
async def create_care_observation(
    patient_id: str,
    payload: CareObservationCreate,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """
    Record an append-only typed care observation.
    Does NOT automatically generate emergency alerts or clinical diagnoses.
    """
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    if not actor.is_legacy_dev and actor.role == "clinician":
        await authorize_patient_access(actor, safe_pid, action="write_clinical")
    else:
        await authorize_patient_access(actor, safe_pid, action="dismiss_alert")
    await require_care_consent_not_fully_revoked(safe_pid)

    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    actor_role = "legacy_dev" if actor.is_legacy_dev else actor.role
    now = datetime.now(timezone.utc)
    obs_id = f"obs_{uuid4().hex[:14]}"
    observed_at = payload.observed_at or now
    obs_type = payload.details.observation_type

    async with get_patient_op_lock(safe_pid):
        async with async_session() as session:
            if payload.supersedes_obs_id:
                safe_sup = validate_safe_identifier(payload.supersedes_obs_id, "supersedes_obs_id")
                prev = (
                    await session.execute(
                        select(CareObservationRow).where(
                            CareObservationRow.obs_id == safe_sup,
                            CareObservationRow.patient_id == safe_pid,
                        )
                    )
                ).scalar_one_or_none()
                if prev is None:
                    raise HTTPException(status_code=404, detail="Observation to supersede not found.")

            row = CareObservationRow(
                obs_id=obs_id,
                patient_id=safe_pid,
                observation_type=obs_type,
                observed_at=observed_at,
                recorded_at=now,
                source_kind=payload.source_kind.value,
                author_id=actor_id,
                author_role=actor_role,
                severity=payload.severity.value,
                details_json=json.dumps(payload.details.model_dump(mode="json")),
                notes=payload.notes.strip() if payload.notes else None,
                supersedes_obs_id=payload.supersedes_obs_id,
            )
            session.add(row)
            await record_audit_event(
                patient_id=safe_pid,
                actor_id=actor_id,
                actor_role=actor_role,
                action="CARE_OBSERVATION_RECORDED",
                entity_type="care_observation",
                entity_id=obs_id,
                session=session,
            )
            await session.commit()
            await session.refresh(row)

    return _obs_to_dict(row)


@router.get("/daily-care-summary/{patient_id}")
async def get_daily_care_summary(
    patient_id: str,
    date: Optional[str] = Query(None, description="YYYY-MM-DD"),
    tz: str = Query("UTC", description="IANA timezone"),
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="read_patient_data")
    await require_care_consent_not_fully_revoked(safe_pid)
    try:
        zone = ZoneInfo(tz)
    except ZoneInfoNotFoundError:
        raise HTTPException(status_code=422, detail=f"Invalid timezone: {tz}")

    if date:
        try:
            target_date = datetime.strptime(date, "%Y-%m-%d").date()
        except ValueError:
            raise HTTPException(status_code=422, detail="date must be YYYY-MM-DD")
    else:
        target_date = datetime.now(zone).date()

    start_local = datetime.combine(target_date, datetime.min.time(), tzinfo=zone)
    end_local = start_local + timedelta(days=1)
    start_utc = start_local.astimezone(timezone.utc)
    end_utc = end_local.astimezone(timezone.utc)

    async with async_session() as session:
        obs_rows = (
            await session.execute(
                select(CareObservationRow)
                .where(
                    CareObservationRow.patient_id == safe_pid,
                    CareObservationRow.observed_at >= start_utc,
                    CareObservationRow.observed_at < end_utc,
                )
                .order_by(desc(CareObservationRow.observed_at))
            )
        ).scalars().all()
        open_tasks = (
            await session.execute(
                select(CareTaskRow).where(
                    CareTaskRow.patient_id == safe_pid,
                    CareTaskRow.status == "OPEN",
                )
            )
        ).scalars().all()

    by_type: dict[str, list[dict[str, Any]]] = {
        "FALL_INCIDENT": [],
        "BEHAVIOURAL": [],
        "MOBILITY": [],
        "HYDRATION_NUTRITION": [],
        "SLEEP": [],
    }
    for r in obs_rows:
        item = _obs_to_dict(r)
        by_type.setdefault(r.observation_type, []).append(item)

    return {
        "patient_id": safe_pid,
        "date": target_date.isoformat(),
        "timezone": tz,
        "provenance_note": "Includes only explicitly recorded care observations; missing categories indicate no entries were logged.",
        "total_recorded_observations": len(obs_rows),
        "observations_by_type": by_type,
        "pending_tasks_count": len(open_tasks),
    }
