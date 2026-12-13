"""Phase 2 acceptance & regression tests: care plans, discharge readiness, meds, tasks & clinician RBAC."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import app.db as db_mod
from app.db import (
    CarePlanRow,
    CareTaskRow,
    ClinicianPatientAccessRow,
    DischargePlanRow,
    MedicationAdministrationRow,
    MedicationRow,
    MedicationScheduleRow,
    apply_schema_and_migrations,
)
from app.main import app
from app.services.auth_service import AuthenticatedActor, get_current_actor
from app.services.data_lifecycle import erase_patient_data


@asynccontextmanager
async def _isolated_phase2_db(tmp_path: Path):
    db_file = tmp_path / "phase2_test.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", echo=False)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    orig_engine = db_mod.engine
    orig_session = db_mod.async_session
    db_mod.engine = engine
    db_mod.async_session = session_maker

    import app.routers.auth as auth_mod
    import app.routers.care as care_mod
    import app.routers.care_phase2 as care2_mod
    import app.routers.consent as consent_mod
    import app.routers.family as family_mod
    import app.services.audit_service as audit_mod
    import app.services.auth_service as auth_svc_mod
    import app.services.data_lifecycle as lifecycle_mod

    patched = [
        (auth_mod, "async_session", session_maker),
        (care_mod, "async_session", session_maker),
        (care2_mod, "async_session", session_maker),
        (consent_mod, "async_session", session_maker),
        (family_mod, "async_session", session_maker),
        (audit_mod, "async_session", session_maker),
        (auth_svc_mod, "async_session", session_maker),
        (lifecycle_mod, "async_session", session_maker),
    ]
    originals = [(m, attr, getattr(m, attr)) for m, attr, _ in patched]
    for m, attr, val in patched:
        setattr(m, attr, val)

    await apply_schema_and_migrations(engine)
    try:
        yield session_maker
    finally:
        for m, attr, orig in originals:
            setattr(m, attr, orig)
        db_mod.engine = orig_engine
        db_mod.async_session = orig_session
        await engine.dispose()


def test_phase2_discharge_medications_tasks_clinician_rbac_and_erasure(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_DEV", "false")

    async def _run():
        async with _isolated_phase2_db(tmp_path) as session_maker:
            primary_actor = AuthenticatedActor(user_id="cg_prim_p2", role="caregiver")
            secondary_actor = AuthenticatedActor(user_id="cg_sec_p2", role="caregiver")
            clinician_actor = AuthenticatedActor(user_id="clin_dr_lee", role="clinician")

            async with session_maker() as session:
                session.add_all([
                    db_mod.CaregiverPatientLinkRow(
                        caregiver_id="cg_prim_p2",
                        patient_id="pat_p2_01",
                        access_level="primary_guardian",
                        status="ACTIVE",
                    ),
                    db_mod.CaregiverPatientLinkRow(
                        caregiver_id="cg_sec_p2",
                        patient_id="pat_p2_01",
                        access_level="secondary_caregiver",
                        status="ACTIVE",
                    ),
                ])
                await session.commit()

            current = {"actor": primary_actor}
            app.dependency_overrides[get_current_actor] = lambda: current["actor"]

            try:
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    # 1. Assign clinician with granular medical/plan permissions
                    assign_res = await client.post(
                        "/api/care/clinicians/pat_p2_01",
                        json={
                            "clinician_id": "clin_dr_lee",
                            "can_read_medical": True,
                            "can_write_clinical": True,
                            "can_author_plans": True,
                            "can_read_emergency": True,
                        },
                    )
                    assert assign_res.status_code == 200

                    # 2. Clinician RBAC isolation checks
                    current["actor"] = clinician_actor
                    # Clinician can record CLINICIAN_CONFIRMED entry for assigned patient
                    clin_rec = await client.post(
                        "/api/care/clinical/pat_p2_01",
                        json={
                            "record_type": "DIAGNOSIS",
                            "title": "Alzheimer's Dementia",
                            "certainty_status": "CLINICIAN_CONFIRMED",
                        },
                    )
                    assert clin_rec.status_code == 201

                    # Clinician CANNOT access unassigned patient
                    assert (await client.get("/api/care/profile/pat_unassigned")).status_code == 403
                    # Clinician CANNOT provision devices, manage consent, or assign caregivers
                    assert (
                        await client.post(
                            "/api/auth/devices",
                            json={"patient_id": "pat_p2_01", "device_name": "Sensor"},
                        )
                    ).status_code == 403
                    assert (
                        await client.post(
                            "/api/consent/revoke",
                            json={"user_id": "pat_p2_01", "scope": "telemetry"},
                        )
                    ).status_code == 403

                    # 3. Clinician authors Care Plan + Patient-Specific Discharge Plan
                    plan_res = await client.post(
                        "/api/care/plans/pat_p2_01",
                        json={
                            "supervision_requirement": "Nighttime supervision",
                            "safety_precautions": "Clear hallway rugs",
                        },
                    )
                    assert plan_res.status_code == 201
                    plan_id = plan_res.json()["plan_id"]

                    dis_res = await client.put(
                        "/api/care/discharge/pat_p2_01",
                        json={
                            "care_plan_id": plan_id,
                            "destination": "Home with daughter",
                            "readiness_items": [
                                {"item_id": "i_req", "description": "Confirm supervision", "required": True, "status": "PENDING"},
                                {"item_id": "i_opt", "description": "Optional grab bar", "required": False, "status": "PENDING"},
                            ],
                        },
                    )
                    assert dis_res.status_code == 200
                    assert dis_res.json()["readiness_status"] == "INCOMPLETE"
                    assert "does not constitute clinical discharge approval" in dis_res.json()["clinical_approval_disclaimer"]
                    dis_id = dis_res.json()["discharge_id"]

                    # Secondary caregiver completes ONLY the required item -> becomes READY even with optional item PENDING and zero SafeZones
                    current["actor"] = secondary_actor
                    ack_item = await client.post(
                        f"/api/care/discharge/pat_p2_01/{dis_id}/readiness/i_req/acknowledge?status_value=DONE"
                    )
                    assert ack_item.status_code == 200
                    assert ack_item.json()["readiness_status"] == "READY"
                    assert ack_item.json()["required_completed"] == 1

                    # 4. Medications: Recurring duplicate prevention + PRN min interval + timezone validation
                    current["actor"] = clinician_actor
                    med_res = await client.post(
                        "/api/care/medications/pat_p2_01",
                        json={
                            "name": "Donepezil",
                            "prescribed_dose": "5 mg",
                            "route": "Oral",
                            "frequency_text": "Once daily",
                            "reconciliation_status": "NEW",
                        },
                    )
                    assert med_res.status_code == 201
                    med_id = med_res.json()["med_id"]

                    bad_tz = await client.post(
                        f"/api/care/medications/pat_p2_01/{med_id}/schedules",
                        json={"schedule_type": "RECURRING", "time_slots": ["08:00"], "timezone": "Not/A_Zone"},
                    )
                    assert bad_tz.status_code == 422

                    sch_res = await client.post(
                        f"/api/care/medications/pat_p2_01/{med_id}/schedules",
                        json={"schedule_type": "RECURRING", "time_slots": ["08:00"], "timezone": "America/New_York"},
                    )
                    assert sch_res.status_code == 201
                    sch_id = sch_res.json()["schedule_id"]

                    prn_med = await client.post(
                        "/api/care/medications/pat_p2_01",
                        json={
                            "name": "Acetaminophen",
                            "prescribed_dose": "500 mg",
                            "route": "Oral",
                            "frequency_text": "PRN pain",
                            "reconciliation_status": "CONTINUED",
                        },
                    )
                    prn_sch = await client.post(
                        f"/api/care/medications/pat_p2_01/{prn_med.json()['med_id']}/schedules",
                        json={
                            "schedule_type": "PRN",
                            "timezone": "America/New_York",
                            "prn_min_interval_minutes": 240,
                            "prn_max_daily_doses": 2,
                        },
                    )
                    assert prn_sch.status_code == 201
                    prn_sch_id = prn_sch.json()["schedule_id"]

                    current["actor"] = secondary_actor
                    occ = "2026-12-13T13:00:00Z"
                    adm1 = await client.post(
                        "/api/care/medications/pat_p2_01/administrations",
                        json={"schedule_id": sch_id, "scheduled_for": occ, "status": "GIVEN"},
                    )
                    assert adm1.status_code == 201
                    # Duplicate occurrence rejected with 409
                    adm_dup = await client.post(
                        "/api/care/medications/pat_p2_01/administrations",
                        json={"schedule_id": sch_id, "scheduled_for": occ, "status": "GIVEN"},
                    )
                    assert adm_dup.status_code == 409

                    # PRN interval guard
                    prn1 = await client.post(
                        "/api/care/medications/pat_p2_01/administrations",
                        json={
                            "schedule_id": prn_sch_id,
                            "scheduled_for": datetime.now(timezone.utc).isoformat(),
                            "status": "GIVEN",
                        },
                    )
                    assert prn1.status_code == 201
                    prn2 = await client.post(
                        "/api/care/medications/pat_p2_01/administrations",
                        json={
                            "schedule_id": prn_sch_id,
                            "scheduled_for": datetime.now(timezone.utc).isoformat(),
                            "status": "GIVEN",
                        },
                    )
                    assert prn2.status_code == 409

                    # 5. Care tasks & handover + Family Hub summary
                    current["actor"] = primary_actor
                    t_res = await client.post(
                        "/api/care/tasks/pat_p2_01",
                        json={"title": "Evening hydration check", "handover_notes": "Prefers warm water"},
                    )
                    assert t_res.status_code == 201
                    task_id = t_res.json()["task_id"]

                    fam = await client.get("/api/family/overview")
                    assert fam.status_code == 200
                    m_entry = next(m for m in fam.json()["members"] if m["patient_id"] == "pat_p2_01")
                    assert m_entry["pending_tasks_count"] == 1
                    assert m_entry["active_medications_count"] == 2
                    assert m_entry["discharge_readiness"] == "READY"

                    current["actor"] = secondary_actor
                    t_done = await client.patch(
                        f"/api/care/tasks/pat_p2_01/{task_id}",
                        json={"status": "DONE", "handover_notes": "Drank 250ml"},
                    )
                    assert t_done.status_code == 200
                    assert t_done.json()["status"] == "DONE"

                    # 6. Erasure cleans all Phase 2 tables
                    erasure = await erase_patient_data("pat_p2_01", requested_by="admin_test")
                    assert erasure["deleted"]["care_plans"] == 1
                    assert erasure["deleted"]["discharge_plans"] == 1
                    assert erasure["deleted"]["medications"] == 2
                    assert erasure["deleted"]["medication_schedules"] == 2
                    assert erasure["deleted"]["medication_administrations"] == 2
                    assert erasure["deleted"]["care_tasks"] == 1
                    assert erasure["deleted"]["clinician_patient_access"] == 1
            finally:
                app.dependency_overrides.clear()

    asyncio.run(_run())
