"""Phase 1 acceptance & regression tests: care profile, clinical provenance, alerts, audit & erasure."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
from pathlib import Path

from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import app.db as db_mod
from app.db import AuditEventRow, PatientCareProfileRow, PatientClinicalRecordRow, apply_schema_and_migrations
from app.main import app
from app.services.audit_service import compute_patient_ref_hmac
from app.services.auth_service import AuthenticatedActor, get_current_actor
from app.services.data_lifecycle import erase_patient_data


@asynccontextmanager
async def _isolated_phase1_db(tmp_path: Path):
    db_file = tmp_path / "phase1_test.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", echo=False)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    orig_engine = db_mod.engine
    orig_session = db_mod.async_session
    db_mod.engine = engine
    db_mod.async_session = session_maker

    # Patch module-level async_session references imported by routers/services
    import app.routers.alerts as alerts_mod
    import app.routers.auth as auth_mod
    import app.routers.care as care_mod
    import app.routers.consent as consent_mod
    import app.services.audit_service as audit_mod
    import app.services.auth_service as auth_svc_mod
    import app.services.data_lifecycle as lifecycle_mod

    patched = [
        (alerts_mod, "async_session", session_maker),
        (auth_mod, "async_session", session_maker),
        (care_mod, "async_session", session_maker),
        (consent_mod, "async_session", session_maker),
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


def test_phase1_care_profile_clinical_provenance_alerts_and_erasure(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_DEV", "false")

    async def _run():
        async with _isolated_phase1_db(tmp_path) as isolated_phase1_db:
            primary_actor = AuthenticatedActor(user_id="cg_primary_1", role="caregiver")
            secondary_actor = AuthenticatedActor(user_id="cg_secondary_1", role="caregiver")
            tech_actor = AuthenticatedActor(user_id="tech_1", role="technical")

            async with isolated_phase1_db() as session:
                session.add_all([
                    db_mod.CaregiverPatientLinkRow(
                        caregiver_id="cg_primary_1",
                        patient_id="pat_managed_01",
                        access_level="primary_guardian",
                        status="ACTIVE",
                    ),
                    db_mod.CaregiverPatientLinkRow(
                        caregiver_id="cg_secondary_1",
                        patient_id="pat_managed_01",
                        access_level="secondary_caregiver",
                        status="ACTIVE",
                    ),
                ])
                await session.commit()

            current_actor = {"actor": primary_actor}
            app.dependency_overrides[get_current_actor] = lambda: current_actor["actor"]

            try:
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    # 1. Care profile CRUD for managed patient (no UserRow login required)
                    put_res = await client.put(
                        "/api/care/profile/pat_managed_01",
                        json={
                            "emergency_contacts": [
                                {"name": "Sarah", "relationship": "Daughter", "phone": "555-0101"}
                            ],
                            "allergies": [{"allergen": "Penicillin", "reaction": "Rash", "severity": "Moderate"}],
                            "comorbidities": ["Hypertension"],
                            "communication_needs": "Speak calmly and slowly",
                            "calming_strategies": ["Play soft music"],
                            "known_triggers": ["Loud crowds"],
                            "safety_instructions": "Accompany outdoors",
                        },
                    )
                    assert put_res.status_code == 200, put_res.text
                    assert put_res.json()["emergency_contacts"][0]["name"] == "Sarah"

                    # Secondary caregiver can read, cannot edit (403)
                    current_actor["actor"] = secondary_actor
                    assert (await client.get("/api/care/profile/pat_managed_01")).status_code == 200
                    assert (await client.put("/api/care/profile/pat_managed_01", json={})).status_code == 403

                    # Technical user blocked from patient care profile (403)
                    current_actor["actor"] = tech_actor
                    assert (await client.get("/api/care/profile/pat_managed_01")).status_code == 403

                    # 2. Clinical records provenance & supersession
                    current_actor["actor"] = primary_actor
                    forbid_res = await client.post(
                        "/api/care/clinical/pat_managed_01",
                        json={
                            "record_type": "DIAGNOSIS",
                            "title": "Alzheimer's Disease",
                            "certainty_status": "CLINICIAN_CONFIRMED",
                        },
                    )
                    assert forbid_res.status_code == 403

                    c1 = await client.post(
                        "/api/care/clinical/pat_managed_01",
                        json={
                            "record_type": "DIAGNOSIS",
                            "title": "Moderate Alzheimer's Disease",
                            "clinical_stage": "Moderate",
                            "certainty_status": "TRANSCRIBED_FROM_CLINICIAN_DOCUMENT",
                            "source_label": "Discharge Summary",
                        },
                    )
                    assert c1.status_code == 201, c1.text
                    rec1_id = c1.json()["record_id"]

                    c2 = await client.post(
                        "/api/care/clinical/pat_managed_01",
                        json={
                            "record_type": "DIAGNOSIS",
                            "title": "Moderate Alzheimer's Disease (Updated)",
                            "certainty_status": "TRANSCRIBED_FROM_CLINICIAN_DOCUMENT",
                            "supersedes_record_id": rec1_id,
                        },
                    )
                    assert c2.status_code == 201
                    hist = (await client.get("/api/care/clinical/pat_managed_01")).json()
                    assert len(hist) == 2
                    superseded_item = next(r for r in hist if r["record_id"] == rec1_id)
                    assert superseded_item["superseded_by_record_id"] == c2.json()["record_id"]

                    # 3. Record consent, then categorized safety incident & resolution
                    now_iso = datetime.now(timezone.utc).isoformat()
                    cons_rec = await client.post(
                        "/api/consent/record",
                        json={
                            "user_id": "pat_managed_01",
                            "guardian_consent": {"granted": True, "granted_at": now_iso, "guardian_id": "cg_primary_1"},
                            "end_user_consent_applicable": False,
                            "data_retention_ack": True,
                        },
                    )
                    assert cons_rec.status_code == 200

                    inc = await client.post(
                        "/api/alerts/incident",
                        json={
                            "user_id": "pat_managed_01",
                            "event_category": "FALL",
                            "urgency_level": "URGENT",
                            "title": "Near-fall in hallway",
                            "evidence_summary": "Caregiver observed stumble",
                        },
                    )
                    assert inc.status_code == 201, inc.text
                    alert_id = inc.json()["alert"]["alert_id"]
                    assert inc.json()["alert"]["event_category"] == "FALL"
                    assert inc.json()["alert"]["urgency_level"] == "URGENT"

                    res_resp = await client.post(
                        f"/api/alerts/{alert_id}/resolve",
                        json={"resolution_notes": "Checked vitals, no injury"},
                    )
                    assert res_resp.status_code == 200
                    assert res_resp.json()["alert"]["status"] == "RESOLVED"
                    assert res_resp.json()["alert"]["resolution_notes"] == "Checked vitals, no injury"

                    # 4. Scoped consent revocation preserves care profile/clinical access
                    rev_resp = await client.post(
                        "/api/consent/revoke",
                        json={"user_id": "pat_managed_01", "scope": "telemetry"},
                    )
                    assert rev_resp.status_code == 200
                    assert rev_resp.json()["care_records_preserved"] is True
                    assert (await client.get("/api/care/profile/pat_managed_01")).status_code == 200

                    # 5. Audit uses keyed HMAC (not raw ID or plain sha256)
                    aud_rows = (await client.get("/api/care/audit/pat_managed_01")).json()
                    assert len(aud_rows) >= 4
                    expected_hmac = compute_patient_ref_hmac("pat_managed_01")
                    plain_sha = hashlib.sha256(b"pat_managed_01").hexdigest()
                    assert expected_hmac != plain_sha

                    # 6. Erasure deletes care profile & clinical records, leaving non-PII erasure receipt
                    erasure = await erase_patient_data("pat_managed_01", requested_by="admin_test")
                    assert erasure["deleted"]["patient_care_profiles"] == 1
                    assert erasure["deleted"]["patient_clinical_records"] == 2

                    async with isolated_phase1_db() as check_sess:
                        prof_left = (
                            await check_sess.execute(
                                select(PatientCareProfileRow).where(PatientCareProfileRow.patient_id == "pat_managed_01")
                            )
                        ).scalar_one_or_none()
                        clin_left = (
                            await check_sess.execute(
                                select(PatientClinicalRecordRow).where(PatientClinicalRecordRow.patient_id == "pat_managed_01")
                            )
                        ).scalars().all()
                        erasure_audit = (
                            await check_sess.execute(
                                select(AuditEventRow).where(
                                    AuditEventRow.patient_ref_hmac == expected_hmac,
                                    AuditEventRow.action == "PATIENT_DATA_ERASED",
                                )
                            )
                        ).scalar_one_or_none()
                        assert prof_left is None
                        assert len(clin_left) == 0
                        assert erasure_audit is not None
            finally:
                app.dependency_overrides.clear()

    asyncio.run(_run())
