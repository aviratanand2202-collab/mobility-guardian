"""
Phase 2 Endpoints: Care Plans, Discharge Plans & Readiness, Medications, Care Tasks & Clinician Access.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from typing import Any, Optional
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.exc import IntegrityError

from app.db import (
    CarePlanRow,
    CareTaskRow,
    ClinicianPatientAccessRow,
    DischargePlanRow,
    MedicationAdministrationRow,
    MedicationRow,
    MedicationScheduleRow,
    UserRow,
    async_session,
)
from app.models import (
    CarePlanCreate,
    CareTaskCreate,
    CareTaskStatus,
    CareTaskUpdate,
    ClinicianAccessAssign,
    DischargePlanUpsert,
    MedicationAdministrationCreate,
    MedicationAdminStatus,
    MedicationCreate,
    MedicationReconciliationStatus,
    MedicationScheduleCreate,
    MedicationScheduleType,
    validate_safe_identifier,
)
from app.routers.consent import require_care_consent_not_fully_revoked
from app.services.audit_service import record_audit_event
from app.services.auth_service import (
    AuthenticatedActor,
    authorize_patient_access,
    get_current_actor,
)
from app.services.telemetry_monitor import get_patient_op_lock

router = APIRouter()


def _loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _compute_readiness(items: list[dict[str, Any]]) -> dict[str, Any]:
    required_items = [it for it in items if bool(it.get("required", True))]
    completed_required = [it for it in required_items if it.get("status") == "DONE"]
    outstanding = [it for it in required_items if it.get("status") != "DONE"]
    if len(required_items) == 0:
        readiness_status = "NO_REQUIRED_ITEMS"
    elif len(outstanding) == 0:
        readiness_status = "READY"
    else:
        readiness_status = "INCOMPLETE"
    return {
        "readiness_status": readiness_status,
        "required_total": len(required_items),
        "required_completed": len(completed_required),
        "outstanding_required": outstanding,
        "clinical_approval_disclaimer": (
            "Checklist completion tracks caregiver preparation only and does not constitute clinical discharge approval."
        ),
    }


def _plan_to_dict(row: CarePlanRow) -> dict[str, Any]:
    return {
        "plan_id": row.plan_id,
        "patient_id": row.patient_id,
        "status": row.status,
        "supervision_requirement": row.supervision_requirement,
        "safety_precautions": row.safety_precautions,
        "care_instructions": row.care_instructions,
        "mobility_requirements": row.mobility_requirements,
        "communication_guidance": row.communication_guidance,
        "effective_from": row.effective_from.isoformat() if row.effective_from else None,
        "acknowledged_by": row.acknowledged_by,
        "acknowledged_at": row.acknowledged_at.isoformat() if row.acknowledged_at else None,
        "created_by": row.created_by,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def _discharge_to_dict(row: DischargePlanRow) -> dict[str, Any]:
    items = _loads(row.readiness_items_json, [])
    readiness = _compute_readiness(items)
    return {
        "discharge_id": row.discharge_id,
        "patient_id": row.patient_id,
        "care_plan_id": row.care_plan_id,
        "discharge_date": row.discharge_date.isoformat() if row.discharge_date else None,
        "destination": row.destination,
        "discharge_summary": row.discharge_summary,
        "home_care_instructions": row.home_care_instructions,
        "equipment_required": _loads(row.equipment_required_json, []),
        "follow_up_appointments": _loads(row.follow_up_appointments_json, []),
        "readiness_items": items,
        "acknowledged_by": row.acknowledged_by,
        "acknowledged_at": row.acknowledged_at.isoformat() if row.acknowledged_at else None,
        "created_by": row.created_by,
        "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        **readiness,
    }


# ---------- Care Plans ----------

@router.get("/plans/{patient_id}")
async def list_care_plans(
    patient_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="read_medical")
    await require_care_consent_not_fully_revoked(safe_pid)
    async with async_session() as session:
        rows = (
            await session.execute(
                select(CarePlanRow)
                .where(CarePlanRow.patient_id == safe_pid)
                .order_by(desc(CarePlanRow.created_at))
            )
        ).scalars().all()
    return [_plan_to_dict(r) for r in rows]


@router.post("/plans/{patient_id}", status_code=status.HTTP_201_CREATED)
async def create_care_plan(
    patient_id: str,
    payload: CarePlanCreate,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="author_plans")
    await require_care_consent_not_fully_revoked(safe_pid)
    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    actor_role = "legacy_dev" if actor.is_legacy_dev else actor.role
    now = datetime.now(timezone.utc)
    plan_id = f"plan_{uuid4().hex[:14]}"

    async with get_patient_op_lock(safe_pid):
        async with async_session() as session:
            existing_active = (
                await session.execute(
                    select(CarePlanRow).where(
                        CarePlanRow.patient_id == safe_pid,
                        CarePlanRow.status == "ACTIVE",
                    )
                )
            ).scalars().all()
            for old in existing_active:
                old.status = "SUPERSEDED"

            row = CarePlanRow(
                plan_id=plan_id,
                patient_id=safe_pid,
                status="ACTIVE",
                supervision_requirement=payload.supervision_requirement,
                safety_precautions=payload.safety_precautions,
                care_instructions=payload.care_instructions,
                mobility_requirements=payload.mobility_requirements,
                communication_guidance=payload.communication_guidance,
                effective_from=payload.effective_from or now,
                created_by=actor_id,
                created_at=now,
            )
            session.add(row)
            await record_audit_event(
                patient_id=safe_pid,
                actor_id=actor_id,
                actor_role=actor_role,
                action="CARE_PLAN_CREATED",
                entity_type="care_plan",
                entity_id=plan_id,
                session=session,
            )
            await session.commit()
            await session.refresh(row)
    return _plan_to_dict(row)


@router.post("/plans/{patient_id}/{plan_id}/acknowledge")
async def acknowledge_care_plan(
    patient_id: str,
    plan_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    safe_plan = validate_safe_identifier(plan_id, "plan_id")
    await authorize_patient_access(actor, safe_pid, action="dismiss_alert")
    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    now = datetime.now(timezone.utc)
    async with async_session() as session:
        row = (
            await session.execute(
                select(CarePlanRow).where(
                    CarePlanRow.plan_id == safe_plan,
                    CarePlanRow.patient_id == safe_pid,
                )
            )
        ).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=404, detail="Care plan not found.")
        row.acknowledged_by = actor_id
        row.acknowledged_at = now
        await session.commit()
        await session.refresh(row)
    return _plan_to_dict(row)


# ---------- Discharge Plans & Configurable Readiness ----------

@router.get("/discharge/{patient_id}")
async def get_discharge_plan(
    patient_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="read_medical")
    await require_care_consent_not_fully_revoked(safe_pid)
    async with async_session() as session:
        row = (
            await session.execute(
                select(DischargePlanRow)
                .where(DischargePlanRow.patient_id == safe_pid)
                .order_by(desc(DischargePlanRow.updated_at))
                .limit(1)
            )
        ).scalar_one_or_none()
    if row is None:
        return {
            "patient_id": safe_pid,
            "discharge_id": None,
            "readiness_items": [],
            **_compute_readiness([]),
        }
    return _discharge_to_dict(row)


@router.put("/discharge/{patient_id}")
async def upsert_discharge_plan(
    patient_id: str,
    payload: DischargePlanUpsert,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="author_plans")
    await require_care_consent_not_fully_revoked(safe_pid)
    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    actor_role = "legacy_dev" if actor.is_legacy_dev else actor.role
    now = datetime.now(timezone.utc)

    async with get_patient_op_lock(safe_pid):
        async with async_session() as session:
            row = (
                await session.execute(
                    select(DischargePlanRow)
                    .where(DischargePlanRow.patient_id == safe_pid)
                    .order_by(desc(DischargePlanRow.updated_at))
                    .limit(1)
                )
            ).scalar_one_or_none()
            if row is None:
                row = DischargePlanRow(
                    discharge_id=f"dis_{uuid4().hex[:14]}",
                    patient_id=safe_pid,
                    created_by=actor_id,
                    created_at=now,
                )
                session.add(row)

            row.care_plan_id = payload.care_plan_id
            row.discharge_date = payload.discharge_date
            row.destination = payload.destination
            row.discharge_summary = payload.discharge_summary
            row.home_care_instructions = payload.home_care_instructions
            row.equipment_required_json = json.dumps(payload.equipment_required)
            row.follow_up_appointments_json = json.dumps(
                [a.model_dump(mode="json") for a in payload.follow_up_appointments]
            )
            row.readiness_items_json = json.dumps(
                [it.model_dump(mode="json") for it in payload.readiness_items]
            )
            row.updated_at = now

            await record_audit_event(
                patient_id=safe_pid,
                actor_id=actor_id,
                actor_role=actor_role,
                action="DISCHARGE_PLAN_SAVED",
                entity_type="discharge_plan",
                entity_id=row.discharge_id,
                session=session,
            )
            await session.commit()
            await session.refresh(row)
    return _discharge_to_dict(row)


@router.post("/discharge/{patient_id}/{discharge_id}/readiness/{item_id}/acknowledge")
async def complete_readiness_item(
    patient_id: str,
    discharge_id: str,
    item_id: str,
    status_value: str = "DONE",
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    safe_dis = validate_safe_identifier(discharge_id, "discharge_id")
    safe_item = validate_safe_identifier(item_id, "item_id")
    await authorize_patient_access(actor, safe_pid, action="dismiss_alert")
    if status_value not in ("PENDING", "DONE", "NA"):
        raise HTTPException(status_code=422, detail="status_value must be PENDING, DONE, or NA.")

    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    now = datetime.now(timezone.utc)
    async with get_patient_op_lock(safe_pid):
        async with async_session() as session:
            row = (
                await session.execute(
                    select(DischargePlanRow).where(
                        DischargePlanRow.discharge_id == safe_dis,
                        DischargePlanRow.patient_id == safe_pid,
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                raise HTTPException(status_code=404, detail="Discharge plan not found.")
            items = _loads(row.readiness_items_json, [])
            found = False
            for it in items:
                if it.get("item_id") == safe_item:
                    it["status"] = status_value
                    it["completed_at"] = now.isoformat() if status_value == "DONE" else None
                    it["acknowledged_by"] = actor_id if status_value == "DONE" else None
                    found = True
                    break
            if not found:
                raise HTTPException(status_code=404, detail="Readiness item not found.")
            row.readiness_items_json = json.dumps(items)
            row.updated_at = now
            await session.commit()
            await session.refresh(row)
    return _discharge_to_dict(row)


# ---------- Medications, Schedules & Duplicate-Safe Administrations ----------

@router.get("/medications/{patient_id}")
async def list_medications(
    patient_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="read_medical")
    await require_care_consent_not_fully_revoked(safe_pid)
    async with async_session() as session:
        meds = (
            await session.execute(
                select(MedicationRow)
                .where(MedicationRow.patient_id == safe_pid)
                .order_by(desc(MedicationRow.created_at))
            )
        ).scalars().all()
        scheds = (
            await session.execute(
                select(MedicationScheduleRow).where(MedicationScheduleRow.patient_id == safe_pid)
            )
        ).scalars().all()
        admins = (
            await session.execute(
                select(MedicationAdministrationRow).where(MedicationAdministrationRow.patient_id == safe_pid)
            )
        ).scalars().all()

    admin_by_occ: dict[tuple[str, str], dict[str, Any]] = {}
    for a in admins:
        admin_by_occ[(a.schedule_id, a.scheduled_for)] = {
            "admin_id": a.admin_id,
            "status": a.status,
            "recorded_at": a.recorded_at.isoformat() if a.recorded_at else None,
            "recorded_by": a.recorded_by,
        }

    now_utc = datetime.now(timezone.utc)
    sched_by_med: dict[str, list[dict[str, Any]]] = {}
    for s in scheds:
        slots = _loads(s.time_slots_json, [])
        tz_name = s.timezone or "UTC"
        try:
            tz = ZoneInfo(tz_name)
        except ZoneInfoNotFoundError:
            tz = timezone.utc
        today_local = now_utc.astimezone(tz).date()
        today_slots_status: list[dict[str, Any]] = []
        if s.schedule_type == MedicationScheduleType.RECURRING.value:
            for slot in slots:
                occ_utc_iso = _slot_local_to_utc(today_local, slot, tz).isoformat()
                rec = admin_by_occ.get((s.schedule_id, occ_utc_iso))
                today_slots_status.append({
                    "scheduled_date": today_local.isoformat(),
                    "time_slot": slot,
                    "scheduled_for_utc": occ_utc_iso,
                    "recorded_status": rec["status"] if rec else None,
                    "recorded_by": rec["recorded_by"] if rec else None,
                    "recorded_at": rec["recorded_at"] if rec else None,
                })
        sched_by_med.setdefault(s.med_id, []).append({
            "schedule_id": s.schedule_id,
            "schedule_type": s.schedule_type,
            "time_slots": slots,
            "timezone": tz_name,
            "prn_min_interval_minutes": s.prn_min_interval_minutes,
            "prn_max_daily_doses": s.prn_max_daily_doses,
            "responsible_caregiver_id": s.responsible_caregiver_id,
            "is_active": s.is_active,
            "today_slots_status": today_slots_status,
        })
    return [
        {
            "med_id": m.med_id,
            "patient_id": m.patient_id,
            "name": m.name,
            "prescribed_dose": m.prescribed_dose,
            "route": m.route,
            "frequency_text": m.frequency_text,
            "reconciliation_status": m.reconciliation_status,
            "instructions": m.instructions,
            "source_label": m.source_label,
            "is_high_risk": m.is_high_risk,
            "schedules": sched_by_med.get(m.med_id, []),
            "created_at": m.created_at.isoformat() if m.created_at else None,
        }
        for m in meds
    ]


@router.post("/medications/{patient_id}", status_code=status.HTTP_201_CREATED)
async def add_medication(
    patient_id: str,
    payload: MedicationCreate,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="author_plans")
    await require_care_consent_not_fully_revoked(safe_pid)
    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    actor_role = "legacy_dev" if actor.is_legacy_dev else actor.role
    now = datetime.now(timezone.utc)
    med_id = f"med_{uuid4().hex[:14]}"
    row = MedicationRow(
        med_id=med_id,
        patient_id=safe_pid,
        name=payload.name.strip(),
        prescribed_dose=payload.prescribed_dose.strip(),
        route=payload.route.strip(),
        frequency_text=payload.frequency_text.strip(),
        start_date=payload.start_date,
        end_date=payload.end_date,
        reconciliation_status=payload.reconciliation_status.value,
        instructions=payload.instructions.strip() if payload.instructions else None,
        source_label=payload.source_label.strip() if payload.source_label else None,
        is_high_risk=payload.is_high_risk,
        created_by=actor_id,
        created_at=now,
        updated_at=now,
    )
    async with get_patient_op_lock(safe_pid):
        async with async_session() as session:
            session.add(row)
            await record_audit_event(
                patient_id=safe_pid,
                actor_id=actor_id,
                actor_role=actor_role,
                action="MEDICATION_ADDED",
                entity_type="medication",
                entity_id=med_id,
                session=session,
            )
            await session.commit()
    return {"med_id": med_id, "patient_id": safe_pid, "name": row.name, "reconciliation_status": row.reconciliation_status}


@router.put("/medications/{patient_id}/{med_id}/reconciliation")
async def update_medication_reconciliation(
    patient_id: str,
    med_id: str,
    reconciliation_status: MedicationReconciliationStatus,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    safe_med = validate_safe_identifier(med_id, "med_id")
    await authorize_patient_access(actor, safe_pid, action="author_plans")
    now = datetime.now(timezone.utc)
    async with get_patient_op_lock(safe_pid):
        async with async_session() as session:
            row = (
                await session.execute(
                    select(MedicationRow).where(
                        MedicationRow.med_id == safe_med,
                        MedicationRow.patient_id == safe_pid,
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                raise HTTPException(status_code=404, detail="Medication not found.")
            row.reconciliation_status = reconciliation_status.value
            row.updated_at = now
            await session.commit()
    return {"med_id": safe_med, "reconciliation_status": reconciliation_status.value}


@router.post("/medications/{patient_id}/{med_id}/schedules", status_code=status.HTTP_201_CREATED)
async def add_medication_schedule(
    patient_id: str,
    med_id: str,
    payload: MedicationScheduleCreate,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    safe_med = validate_safe_identifier(med_id, "med_id")
    await authorize_patient_access(actor, safe_pid, action="author_plans")

    try:
        ZoneInfo(payload.timezone)
    except ZoneInfoNotFoundError:
        raise HTTPException(status_code=422, detail=f"Invalid IANA timezone: {payload.timezone}")

    if payload.schedule_type == MedicationScheduleType.RECURRING and not payload.time_slots:
        raise HTTPException(status_code=422, detail="Recurring schedules require at least one time slot.")

    schedule_id = f"sch_{uuid4().hex[:14]}"
    async with get_patient_op_lock(safe_pid):
        async with async_session() as session:
            med = (
                await session.execute(
                    select(MedicationRow).where(
                        MedicationRow.med_id == safe_med,
                        MedicationRow.patient_id == safe_pid,
                    )
                )
            ).scalar_one_or_none()
            if med is None:
                raise HTTPException(status_code=404, detail="Medication not found.")
            row = MedicationScheduleRow(
                schedule_id=schedule_id,
                med_id=safe_med,
                patient_id=safe_pid,
                schedule_type=payload.schedule_type.value,
                time_slots_json=json.dumps(payload.time_slots),
                timezone=payload.timezone,
                prn_min_interval_minutes=payload.prn_min_interval_minutes,
                prn_max_daily_doses=payload.prn_max_daily_doses,
                responsible_caregiver_id=payload.responsible_caregiver_id,
                is_active=True,
                created_at=datetime.now(timezone.utc),
            )
            session.add(row)
            await session.commit()
    return {"schedule_id": schedule_id, "med_id": safe_med, "timezone": payload.timezone}


def _slot_local_to_utc(
    local_date,
    slot_hhmm: str,
    tz: ZoneInfo | timezone,
    *,
    strict: bool = False,
    disambiguate_utc: Optional[datetime] = None,
) -> datetime:
    hh, mm = (int(p) for p in slot_hhmm.split(":"))
    naive_local = datetime(local_date.year, local_date.month, local_date.day, hh, mm)
    dt_f0 = naive_local.replace(tzinfo=tz, fold=0)
    dt_f1 = naive_local.replace(tzinfo=tz, fold=1)
    utc_f0 = dt_f0.astimezone(timezone.utc)
    utc_f1 = dt_f1.astimezone(timezone.utc)

    if strict:
        # Check for nonexistent wall-clock time during DST spring-forward
        if utc_f0.astimezone(tz).replace(tzinfo=None) != naive_local:
            tz_label = getattr(tz, "key", str(tz))
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Scheduled local time {slot_hhmm} on {local_date.isoformat()} does not exist "
                    f"in timezone {tz_label} due to DST spring-forward."
                ),
            )
        # Check for ambiguous wall-clock time during DST fall-back
        if utc_f0 != utc_f1:
            if disambiguate_utc is not None:
                norm_dis = disambiguate_utc.astimezone(timezone.utc)
                if norm_dis == utc_f0:
                    return utc_f0
                if norm_dis == utc_f1:
                    return utc_f1
            tz_label = getattr(tz, "key", str(tz))
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Scheduled local time {slot_hhmm} on {local_date.isoformat()} is ambiguous "
                    f"in timezone {tz_label} due to DST fall-back; supply an explicit UTC scheduled_for."
                ),
            )
    return utc_f0


def _resolve_occurrence_utc(sched: MedicationScheduleRow, payload: MedicationAdministrationCreate) -> datetime:
    tz = ZoneInfo(sched.timezone or "UTC")
    if sched.schedule_type == MedicationScheduleType.PRN.value:
        return payload.scheduled_for or datetime.now(timezone.utc)

    slots: list[str] = _loads(sched.time_slots_json, [])
    if not slots:
        raise HTTPException(status_code=422, detail="Recurring schedule has no configured time slots.")

    if payload.scheduled_date:
        try:
            target_date = datetime.strptime(payload.scheduled_date, "%Y-%m-%d").date()
        except ValueError:
            raise HTTPException(status_code=422, detail="scheduled_date must be YYYY-MM-DD.")
    elif payload.scheduled_for is not None:
        target_date = payload.scheduled_for.astimezone(tz).date()
    else:
        target_date = datetime.now(timezone.utc).astimezone(tz).date()

    if payload.time_slot:
        slot = payload.time_slot.strip()
        if slot not in slots:
            raise HTTPException(status_code=422, detail=f"Time slot '{slot}' is not configured on this schedule.")
        return _slot_local_to_utc(target_date, slot, tz, strict=True, disambiguate_utc=payload.scheduled_for)

    if payload.scheduled_for is None:
        raise HTTPException(status_code=422, detail="Provide time_slot or scheduled_for for recurring medication.")

    local_dt = payload.scheduled_for.astimezone(tz)
    exact_hhmm = local_dt.strftime("%H:%M")
    if exact_hhmm in slots:
        return _slot_local_to_utc(target_date, exact_hhmm, tz, strict=True, disambiguate_utc=payload.scheduled_for)

    # Snap alternate timestamps on the same local date to the nearest configured slot
    best_slot = min(
        slots,
        key=lambda sl: abs((local_dt - _slot_local_to_utc(target_date, sl, tz).astimezone(tz)).total_seconds()),
    )
    return _slot_local_to_utc(target_date, best_slot, tz, strict=True, disambiguate_utc=payload.scheduled_for)


@router.patch("/medications/{patient_id}/schedules/{schedule_id}")
async def update_medication_schedule(
    patient_id: str,
    schedule_id: str,
    payload: MedicationScheduleCreate,
    is_active: bool = True,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    safe_sch = validate_safe_identifier(schedule_id, "schedule_id")
    await authorize_patient_access(actor, safe_pid, action="author_plans")
    try:
        ZoneInfo(payload.timezone)
    except ZoneInfoNotFoundError:
        raise HTTPException(status_code=422, detail=f"Invalid IANA timezone: {payload.timezone}")
    if payload.schedule_type == MedicationScheduleType.RECURRING and not payload.time_slots:
        raise HTTPException(status_code=422, detail="Recurring schedules require at least one time slot.")

    async with get_patient_op_lock(safe_pid):
        async with async_session() as session:
            row = (
                await session.execute(
                    select(MedicationScheduleRow).where(
                        MedicationScheduleRow.schedule_id == safe_sch,
                        MedicationScheduleRow.patient_id == safe_pid,
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                raise HTTPException(status_code=404, detail="Medication schedule not found.")
            row.schedule_type = payload.schedule_type.value
            row.time_slots_json = json.dumps(payload.time_slots)
            row.timezone = payload.timezone
            row.prn_min_interval_minutes = payload.prn_min_interval_minutes
            row.prn_max_daily_doses = payload.prn_max_daily_doses
            row.responsible_caregiver_id = payload.responsible_caregiver_id
            row.is_active = is_active
            await session.commit()
    return {"schedule_id": safe_sch, "time_slots": payload.time_slots, "timezone": payload.timezone, "is_active": is_active}


@router.post("/medications/{patient_id}/administrations", status_code=status.HTTP_201_CREATED)
async def record_medication_administration(
    patient_id: str,
    payload: MedicationAdministrationCreate,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="dismiss_alert")
    await require_care_consent_not_fully_revoked(safe_pid)

    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    actor_role = "legacy_dev" if actor.is_legacy_dev else actor.role
    now = datetime.now(timezone.utc)
    admin_id = f"adm_{uuid4().hex[:14]}"

    async with get_patient_op_lock(safe_pid):
        async with async_session() as session:
            sched = (
                await session.execute(
                    select(MedicationScheduleRow).where(
                        MedicationScheduleRow.schedule_id == payload.schedule_id,
                        MedicationScheduleRow.patient_id == safe_pid,
                    )
                )
            ).scalar_one_or_none()
            if sched is None or not sched.is_active:
                raise HTTPException(status_code=404, detail="Active medication schedule not found.")

            med = (
                await session.execute(
                    select(MedicationRow).where(MedicationRow.med_id == sched.med_id)
                )
            ).scalar_one_or_none()
            if med is None or med.reconciliation_status in (
                MedicationReconciliationStatus.DISCONTINUED.value,
                MedicationReconciliationStatus.HELD.value,
            ):
                raise HTTPException(
                    status_code=409,
                    detail="Cannot administer a held or discontinued medication.",
                )

            occurrence_utc = _resolve_occurrence_utc(sched, payload)
            occ_iso = occurrence_utc.isoformat()

            # PRN safety checks (minimum interval & daily cap in schedule timezone)
            if sched.schedule_type == MedicationScheduleType.PRN.value and payload.status == MedicationAdminStatus.GIVEN:
                prior_given = (
                    await session.execute(
                        select(MedicationAdministrationRow)
                        .where(
                            MedicationAdministrationRow.schedule_id == sched.schedule_id,
                            MedicationAdministrationRow.status == MedicationAdminStatus.GIVEN.value,
                        )
                        .order_by(desc(MedicationAdministrationRow.recorded_at))
                    )
                ).scalars().all()

                if sched.prn_min_interval_minutes and prior_given:
                    last_ts = prior_given[0].recorded_at
                    if last_ts.tzinfo is None:
                        last_ts = last_ts.replace(tzinfo=timezone.utc)
                    elapsed_min = (occurrence_utc - last_ts).total_seconds() / 60.0
                    if elapsed_min < float(sched.prn_min_interval_minutes):
                        raise HTTPException(
                            status_code=409,
                            detail=(
                                f"PRN minimum interval of {sched.prn_min_interval_minutes} minutes has not elapsed."
                            ),
                        )

                if sched.prn_max_daily_doses:
                    tz = ZoneInfo(sched.timezone or "UTC")
                    target_day = occurrence_utc.astimezone(tz).date()
                    same_day_count = 0
                    for g in prior_given:
                        g_ts = g.recorded_at if g.recorded_at.tzinfo else g.recorded_at.replace(tzinfo=timezone.utc)
                        if g_ts.astimezone(tz).date() == target_day:
                            same_day_count += 1
                    if same_day_count >= sched.prn_max_daily_doses:
                        raise HTTPException(
                            status_code=409,
                            detail=f"PRN daily maximum of {sched.prn_max_daily_doses} doses reached.",
                        )

            row = MedicationAdministrationRow(
                admin_id=admin_id,
                schedule_id=sched.schedule_id,
                med_id=sched.med_id,
                patient_id=safe_pid,
                scheduled_for=occ_iso,
                status=payload.status.value,
                recorded_at=now,
                recorded_by=actor_id,
                notes=payload.notes.strip() if payload.notes else None,
            )
            session.add(row)
            await record_audit_event(
                patient_id=safe_pid,
                actor_id=actor_id,
                actor_role=actor_role,
                action="MEDICATION_ADMINISTRATION_RECORDED",
                entity_type="medication_administration",
                entity_id=admin_id,
                session=session,
            )
            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                raise HTTPException(
                    status_code=409,
                    detail="Duplicate administration for this scheduled occurrence is prevented.",
                )

    return {
        "admin_id": admin_id,
        "schedule_id": payload.schedule_id,
        "med_id": sched.med_id,
        "scheduled_for": occ_iso,
        "status": payload.status.value,
        "recorded_by": actor_id,
        "recorded_at": now.isoformat(),
    }


@router.get("/medications/{patient_id}/administrations")
async def list_medication_administrations(
    patient_id: str,
    limit: int = 50,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="read_medical")
    await require_care_consent_not_fully_revoked(safe_pid)
    async with async_session() as session:
        rows = (
            await session.execute(
                select(MedicationAdministrationRow)
                .where(MedicationAdministrationRow.patient_id == safe_pid)
                .order_by(desc(MedicationAdministrationRow.recorded_at))
                .limit(max(1, min(limit, 200)))
            )
        ).scalars().all()
    return [
        {
            "admin_id": r.admin_id,
            "schedule_id": r.schedule_id,
            "med_id": r.med_id,
            "scheduled_for": r.scheduled_for,
            "status": r.status,
            "recorded_at": r.recorded_at.isoformat() if r.recorded_at else None,
            "recorded_by": r.recorded_by,
            "notes": r.notes,
        }
        for r in rows
    ]


# ---------- Care Tasks & Handovers ----------

@router.get("/tasks/{patient_id}")
async def list_care_tasks(
    patient_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="read_patient_data")
    async with async_session() as session:
        rows = (
            await session.execute(
                select(CareTaskRow)
                .where(CareTaskRow.patient_id == safe_pid)
                .order_by(desc(CareTaskRow.created_at))
            )
        ).scalars().all()
    return [
        {
            "task_id": r.task_id,
            "patient_id": r.patient_id,
            "care_plan_id": r.care_plan_id,
            "title": r.title,
            "category": r.category,
            "responsible_caregiver_id": r.responsible_caregiver_id,
            "due_at": r.due_at.isoformat() if r.due_at else None,
            "status": r.status,
            "completed_at": r.completed_at.isoformat() if r.completed_at else None,
            "completed_by": r.completed_by,
            "handover_notes": r.handover_notes,
            "created_by": r.created_by,
        }
        for r in rows
    ]


@router.post("/tasks/{patient_id}", status_code=status.HTTP_201_CREATED)
async def create_care_task(
    patient_id: str,
    payload: CareTaskCreate,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="manage_safety")
    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    now = datetime.now(timezone.utc)
    task_id = f"tsk_{uuid4().hex[:14]}"
    row = CareTaskRow(
        task_id=task_id,
        patient_id=safe_pid,
        care_plan_id=payload.care_plan_id,
        title=payload.title.strip(),
        category=payload.category.strip(),
        responsible_caregiver_id=payload.responsible_caregiver_id,
        due_at=payload.due_at,
        status=CareTaskStatus.OPEN.value,
        handover_notes=payload.handover_notes.strip() if payload.handover_notes else None,
        created_by=actor_id,
        created_at=now,
    )
    async with async_session() as session:
        session.add(row)
        await session.commit()
    return {"task_id": task_id, "patient_id": safe_pid, "title": row.title, "status": row.status}


@router.patch("/tasks/{patient_id}/{task_id}")
async def update_care_task(
    patient_id: str,
    task_id: str,
    payload: CareTaskUpdate,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    safe_task = validate_safe_identifier(task_id, "task_id")
    await authorize_patient_access(actor, safe_pid, action="dismiss_alert")
    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    now = datetime.now(timezone.utc)
    async with async_session() as session:
        row = (
            await session.execute(
                select(CareTaskRow).where(
                    CareTaskRow.task_id == safe_task,
                    CareTaskRow.patient_id == safe_pid,
                )
            )
        ).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=404, detail="Care task not found.")
        if payload.status is not None:
            row.status = payload.status.value
            if payload.status in (CareTaskStatus.DONE, CareTaskStatus.SKIPPED):
                row.completed_at = now
                row.completed_by = actor_id
            else:
                row.completed_at = None
                row.completed_by = None
        if payload.handover_notes is not None:
            row.handover_notes = payload.handover_notes.strip() or None
        if payload.responsible_caregiver_id is not None:
            row.responsible_caregiver_id = payload.responsible_caregiver_id.strip() or None
        await session.commit()
        await session.refresh(row)
    return {"task_id": row.task_id, "status": row.status, "completed_by": row.completed_by, "handover_notes": row.handover_notes}


# ---------- Dedicated Clinician-Patient Access Management (Primary Guardian Only) ----------

@router.get("/clinicians/{patient_id}")
async def list_patient_clinicians(
    patient_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="read_patient_data")
    async with async_session() as session:
        rows = (
            await session.execute(
                select(ClinicianPatientAccessRow).where(
                    ClinicianPatientAccessRow.patient_id == safe_pid,
                    ClinicianPatientAccessRow.status == "ACTIVE",
                )
            )
        ).scalars().all()
    return [
        {
            "clinician_id": r.clinician_id,
            "patient_id": r.patient_id,
            "can_read_medical": r.can_read_medical,
            "can_write_clinical": r.can_write_clinical,
            "can_author_plans": r.can_author_plans,
            "can_read_emergency": r.can_read_emergency,
            "status": r.status,
        }
        for r in rows
    ]


@router.post("/clinicians/{patient_id}")
async def assign_clinician_access(
    patient_id: str,
    payload: ClinicianAccessAssign,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="manage_safety")
    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    actor_role = "legacy_dev" if actor.is_legacy_dev else actor.role
    now = datetime.now(timezone.utc)

    async with async_session() as session:
        existing = (
            await session.execute(
                select(ClinicianPatientAccessRow).where(
                    ClinicianPatientAccessRow.clinician_id == payload.clinician_id,
                    ClinicianPatientAccessRow.patient_id == safe_pid,
                )
            )
        ).scalar_one_or_none()
        if existing is None:
            existing = ClinicianPatientAccessRow(
                clinician_id=payload.clinician_id,
                patient_id=safe_pid,
                granted_by=actor_id,
                created_at=now,
            )
            session.add(existing)
        existing.can_read_medical = payload.can_read_medical
        existing.can_write_clinical = payload.can_write_clinical
        existing.can_author_plans = payload.can_author_plans
        existing.can_read_emergency = payload.can_read_emergency
        existing.status = "ACTIVE"
        existing.revoked_at = None

        await record_audit_event(
            patient_id=safe_pid,
            actor_id=actor_id,
            actor_role=actor_role,
            action="CLINICIAN_ACCESS_GRANTED",
            entity_type="clinician_patient_access",
            entity_id=payload.clinician_id,
            session=session,
        )
        await session.commit()
    return {"status": "granted", "clinician_id": payload.clinician_id, "patient_id": safe_pid}


@router.delete("/clinicians/{patient_id}/{clinician_id}")
async def revoke_clinician_access(
    patient_id: str,
    clinician_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    safe_clin = validate_safe_identifier(clinician_id, "clinician_id")
    await authorize_patient_access(actor, safe_pid, action="manage_safety")
    actor_id = "legacy_dev" if actor.is_legacy_dev else actor.user_id
    actor_role = "legacy_dev" if actor.is_legacy_dev else actor.role
    now = datetime.now(timezone.utc)
    async with async_session() as session:
        row = (
            await session.execute(
                select(ClinicianPatientAccessRow).where(
                    ClinicianPatientAccessRow.clinician_id == safe_clin,
                    ClinicianPatientAccessRow.patient_id == safe_pid,
                )
            )
        ).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=404, detail="Clinician assignment not found.")
        row.status = "REVOKED"
        row.revoked_at = now
        await record_audit_event(
            patient_id=safe_pid,
            actor_id=actor_id,
            actor_role=actor_role,
            action="CLINICIAN_ACCESS_REVOKED",
            entity_type="clinician_patient_access",
            entity_id=safe_clin,
            session=session,
        )
        await session.commit()
    return {"status": "revoked", "clinician_id": safe_clin, "patient_id": safe_pid}
