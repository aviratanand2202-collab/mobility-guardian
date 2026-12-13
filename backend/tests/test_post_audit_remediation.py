"""Targeted Post-Audit Remediation Tests: medication idempotency/DST/concurrency, consent scopes, clinician /me."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import app.db as db_mod
from app.db import apply_schema_and_migrations
from app.main import app
from app.services.auth_service import AuthenticatedActor, get_current_actor


@asynccontextmanager
async def _isolated_rem_db(tmp_path: Path):
    db_file = tmp_path / "rem_test.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", echo=False)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    orig_engine = db_mod.engine
    orig_session = db_mod.async_session
    db_mod.engine = engine
    db_mod.async_session = session_maker

    import app.routers.auth as auth_mod
    import app.routers.care as care_mod
    import app.routers.care_phase2 as care2_mod
    import app.routers.care_phase3 as care3_mod
    import app.routers.care_phase4 as care4_mod
    import app.routers.consent as consent_mod
    import app.services.audit_service as audit_mod
    import app.services.auth_service as auth_svc_mod
    import app.services.data_lifecycle as lifecycle_mod

    patched = [
        (auth_mod, "async_session", session_maker),
        (care_mod, "async_session", session_maker),
        (care2_mod, "async_session", session_maker),
        (care3_mod, "async_session", session_maker),
        (care4_mod, "async_session", session_maker),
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


def test_recurring_medication_idempotency_dst_concurrency_and_consent_scopes(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_DEV", "false")

    async def _run():
        async with _isolated_rem_db(tmp_path) as session_maker:
            cg_actor = AuthenticatedActor(user_id="cg_rem_1", role="caregiver")
            clin_actor = AuthenticatedActor(user_id="clin_rem_1", role="clinician")
            async with session_maker() as session:
                session.add_all([
                    db_mod.CaregiverPatientLinkRow(
                        caregiver_id="cg_rem_1",
                        patient_id="pat_rem_01",
                        access_level="primary_guardian",
                        status="ACTIVE",
                    ),
                    db_mod.ClinicianPatientAccessRow(
                        clinician_id="clin_rem_1",
                        patient_id="pat_rem_01",
                        can_read_medical=True,
                        can_write_clinical=True,
                        can_author_plans=True,
                        can_read_emergency=True,
                        status="ACTIVE",
                    ),
                ])
                await session.commit()

            current = {"actor": cg_actor}
            app.dependency_overrides[get_current_actor] = lambda: current["actor"]
            try:
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    # 1. Clinician /api/auth/me returns assigned patients
                    current["actor"] = clin_actor
                    me_res = await client.get("/api/auth/me")
                    assert me_res.status_code == 200
                    assert me_res.json()["assigned_patients"][0]["patient_id"] == "pat_rem_01"

                    # 2. Invalid 24h time slots rejected (422)
                    med = await client.post(
                        "/api/care/medications/pat_rem_01",
                        json={
                            "name": "Rivastigmine",
                            "prescribed_dose": "3 mg",
                            "route": "Oral",
                            "frequency_text": "Twice daily",
                            "reconciliation_status": "NEW",
                        },
                    )
                    assert med.status_code == 201
                    med_id = med.json()["med_id"]

                    for bad_slot in (["25:00"], ["08:60"], ["8:00"]):
                        bad_sch = await client.post(
                            f"/api/care/medications/pat_rem_01/{med_id}/schedules",
                            json={"schedule_type": "RECURRING", "time_slots": bad_slot, "timezone": "America/New_York"},
                        )
                        assert bad_sch.status_code == 422

                    sch = await client.post(
                        f"/api/care/medications/pat_rem_01/{med_id}/schedules",
                        json={
                            "schedule_type": "RECURRING",
                            "time_slots": ["08:00", "20:00"],
                            "timezone": "America/New_York",
                        },
                    )
                    assert sch.status_code == 201
                    sch_id = sch.json()["schedule_id"]

                    # 3. Deterministic occurrence resolution: alternate click timestamps on same day snap to 08:00 slot
                    current["actor"] = cg_actor
                    click1 = await client.post(
                        "/api/care/medications/pat_rem_01/administrations",
                        json={"schedule_id": sch_id, "scheduled_for": "2026-03-07T13:01:12Z", "status": "GIVEN"},
                    )
                    assert click1.status_code == 201
                    assert click1.json()["scheduled_for"] == "2026-03-07T13:00:00+00:00"

                    # Second click 3 minutes later snaps to same 08:00 EST slot -> 409 Conflict
                    click2 = await client.post(
                        "/api/care/medications/pat_rem_01/administrations",
                        json={"schedule_id": sch_id, "scheduled_for": "2026-03-07T13:04:45Z", "status": "GIVEN"},
                    )
                    assert click2.status_code == 409

                    # Multiple daily slots: 20:00 slot on same day succeeds
                    evening = await client.post(
                        "/api/care/medications/pat_rem_01/administrations",
                        json={
                            "schedule_id": sch_id,
                            "scheduled_date": "2026-03-07",
                            "time_slot": "20:00",
                            "status": "GIVEN",
                        },
                    )
                    assert evening.status_code == 201

                    # DST spring-forward date (2026-03-08 08:00 EDT == 12:00 UTC) + concurrent requests
                    r1, r2 = await asyncio.gather(
                        client.post(
                            "/api/care/medications/pat_rem_01/administrations",
                            json={
                                "schedule_id": sch_id,
                                "scheduled_date": "2026-03-08",
                                "time_slot": "08:00",
                                "status": "GIVEN",
                            },
                        ),
                        client.post(
                            "/api/care/medications/pat_rem_01/administrations",
                            json={
                                "schedule_id": sch_id,
                                "scheduled_date": "2026-03-08",
                                "time_slot": "08:00",
                                "status": "MISSED",
                            },
                        ),
                    )
                    statuses = sorted([r1.status_code, r2.status_code])
                    assert statuses == [201, 409]
                    winner = r1 if r1.status_code == 201 else r2
                    assert winner.json()["scheduled_for"] == "2026-03-08T12:00:00+00:00"

                    # Schedule change preserves prior administration history
                    upd = await client.patch(
                        f"/api/care/medications/pat_rem_01/schedules/{sch_id}",
                        json={"schedule_type": "RECURRING", "time_slots": ["09:00"], "timezone": "America/New_York"},
                    )
                    assert upd.status_code == 200
                    hist = (await client.get("/api/care/medications/pat_rem_01/administrations")).json()
                    assert len(hist) == 3

                    # 4. Consent scope enforcement: scope="telemetry" vs scope="all"
                    now_iso = datetime.now(timezone.utc).isoformat()
                    await client.post(
                        "/api/consent/record",
                        json={
                            "user_id": "pat_rem_01",
                            "guardian_consent": {"granted": True, "granted_at": now_iso, "guardian_id": "cg_rem_1"},
                            "end_user_consent_applicable": False,
                            "data_retention_ack": True,
                        },
                    )
                    rev_tel = await client.post(
                        "/api/consent/revoke",
                        json={"user_id": "pat_rem_01", "scope": "telemetry"},
                    )
                    assert rev_tel.status_code == 200
                    assert rev_tel.json()["care_records_preserved"] is True
                    # Care profile & observations remain accessible under scope="telemetry"
                    assert (await client.get("/api/care/profile/pat_rem_01")).status_code == 200
                    assert (
                        await client.post(
                            "/api/care/observations/pat_rem_01",
                            json={"details": {"observation_type": "SLEEP", "duration_hours": 7.0}},
                        )
                    ).status_code == 201

                    # scope="all" blocks all care reads & writes (403)
                    rev_all = await client.post(
                        "/api/consent/revoke",
                        json={"user_id": "pat_rem_01", "scope": "all"},
                    )
                    assert rev_all.status_code == 200
                    assert rev_all.json()["care_records_preserved"] is False
                    assert (await client.get("/api/care/profile/pat_rem_01")).status_code == 403
                    assert (
                        await client.post(
                            "/api/care/observations/pat_rem_01",
                            json={"details": {"observation_type": "SLEEP", "duration_hours": 7.0}},
                        )
                    ).status_code == 403
                    assert (await client.get("/api/care/fhir/export/pat_rem_01")).status_code == 403

                    # 5. DST nonexistent & ambiguous local time handling (re-grant consent first)
                    await client.post(
                        "/api/consent/record",
                        json={
                            "user_id": "pat_rem_01",
                            "guardian_consent": {"granted": True, "granted_at": now_iso, "guardian_id": "cg_rem_1"},
                            "end_user_consent_applicable": False,
                            "data_retention_ack": True,
                        },
                    )
                    current["actor"] = cg_actor
                    dst_med = await client.post(
                        "/api/care/medications/pat_rem_01",
                        json={
                            "name": "DST Test Med",
                            "prescribed_dose": "10 mg",
                            "route": "Oral",
                            "frequency_text": "Special DST slot",
                            "reconciliation_status": "NEW",
                        },
                    )
                    # Nonexistent 02:30 on 2026-03-08 (America/New_York spring-forward) -> 422
                    spring_sch = await client.post(
                        f"/api/care/medications/pat_rem_01/{dst_med.json()['med_id']}/schedules",
                        json={"schedule_type": "RECURRING", "time_slots": ["02:30"], "timezone": "America/New_York"},
                    )
                    assert spring_sch.status_code == 201
                    spring_bad = await client.post(
                        "/api/care/medications/pat_rem_01/administrations",
                        json={
                            "schedule_id": spring_sch.json()["schedule_id"],
                            "scheduled_date": "2026-03-08",
                            "time_slot": "02:30",
                            "status": "GIVEN",
                        },
                    )
                    assert spring_bad.status_code == 422

                    # Ambiguous 01:30 on 2026-11-01 (America/New_York fall-back):
                    # rejected without disambiguating UTC timestamp, accepted with explicit UTC fold=0 and fold=1
                    fall_sch = await client.post(
                        f"/api/care/medications/pat_rem_01/{dst_med.json()['med_id']}/schedules",
                        json={"schedule_type": "RECURRING", "time_slots": ["01:30"], "timezone": "America/New_York"},
                    )
                    fall_sch_id = fall_sch.json()["schedule_id"]
                    fall_ambig = await client.post(
                        "/api/care/medications/pat_rem_01/administrations",
                        json={
                            "schedule_id": fall_sch_id,
                            "scheduled_date": "2026-11-01",
                            "time_slot": "01:30",
                            "status": "GIVEN",
                        },
                    )
                    assert fall_ambig.status_code == 422

                    fall_f0 = await client.post(
                        "/api/care/medications/pat_rem_01/administrations",
                        json={
                            "schedule_id": fall_sch_id,
                            "scheduled_date": "2026-11-01",
                            "time_slot": "01:30",
                            "scheduled_for": "2026-11-01T05:30:00Z",
                            "status": "GIVEN",
                        },
                    )
                    assert fall_f0.status_code == 201
                    fall_f1 = await client.post(
                        "/api/care/medications/pat_rem_01/administrations",
                        json={
                            "schedule_id": fall_sch_id,
                            "scheduled_date": "2026-11-01",
                            "time_slot": "01:30",
                            "scheduled_for": "2026-11-01T06:30:00Z",
                            "status": "GIVEN",
                        },
                    )
                    assert fall_f1.status_code == 201
            finally:
                app.dependency_overrides.clear()

    asyncio.run(_run())


def test_audit_hmac_key_validation_and_determinism(monkeypatch):
    import app.config as cfg

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", "prod_jwt_secret_at_least_32_bytes_long_1234")
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")

    # Rejects short or placeholder AUDIT_HMAC_KEY
    monkeypatch.setenv("AUDIT_HMAC_KEY", "too_short")
    try:
        cfg.get_audit_hmac_key()
        assert False, "Expected RuntimeError for short AUDIT_HMAC_KEY"
    except RuntimeError:
        pass

    monkeypatch.setenv("AUDIT_HMAC_KEY", "REPLACE_WITH_AT_LEAST_32_BYTE_AUDIT_HMAC_KEY")
    try:
        cfg.get_audit_hmac_key()
        assert False, "Expected RuntimeError for placeholder AUDIT_HMAC_KEY"
    except RuntimeError:
        pass

    # Valid dedicated key is deterministic across repeated calls and distinct from JWT_SECRET
    valid_audit_key = "dedicated_audit_hmac_key_32_bytes_minimum_98765"
    monkeypatch.setenv("AUDIT_HMAC_KEY", valid_audit_key)
    k1 = cfg.get_audit_hmac_key()
    k2 = cfg.get_audit_hmac_key()
    assert k1 == k2 == valid_audit_key.encode("utf-8")
    summary = cfg.validate_startup_config()
    assert summary["audit_hmac_key_configured"] is True
