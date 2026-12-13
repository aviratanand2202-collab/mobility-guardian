"""Phase 4 acceptance tests: descriptive longitudinal trends & optional FHIR R4 export."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

import app.db as db_mod
from app.db import apply_schema_and_migrations
from app.main import app
from app.services.auth_service import AuthenticatedActor, get_current_actor


@asynccontextmanager
async def _isolated_phase4_db(tmp_path: Path):
    db_file = tmp_path / "phase4_test.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", echo=False)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    orig_engine = db_mod.engine
    orig_session = db_mod.async_session
    db_mod.engine = engine
    db_mod.async_session = session_maker

    import app.routers.care as care_mod
    import app.routers.care_phase2 as care2_mod
    import app.routers.care_phase3 as care3_mod
    import app.routers.care_phase4 as care4_mod
    import app.routers.consent as consent_mod
    import app.services.audit_service as audit_mod
    import app.services.auth_service as auth_svc_mod

    patched = [
        (care_mod, "async_session", session_maker),
        (care2_mod, "async_session", session_maker),
        (care3_mod, "async_session", session_maker),
        (care4_mod, "async_session", session_maker),
        (consent_mod, "async_session", session_maker),
        (audit_mod, "async_session", session_maker),
        (auth_svc_mod, "async_session", session_maker),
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


def test_phase4_trends_completeness_and_fhir_export(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_DEV", "false")

    async def _run():
        async with _isolated_phase4_db(tmp_path) as session_maker:
            cg_actor = AuthenticatedActor(user_id="cg_p4", role="caregiver")
            tech_actor = AuthenticatedActor(user_id="tech_p4", role="technical")
            async with session_maker() as session:
                session.add(
                    db_mod.CaregiverPatientLinkRow(
                        caregiver_id="cg_p4",
                        patient_id="pat_p4_01",
                        access_level="primary_guardian",
                        status="ACTIVE",
                    )
                )
                await session.commit()

            current = {"actor": cg_actor}
            app.dependency_overrides[get_current_actor] = lambda: current["actor"]
            try:
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    # 1. Sparse data trends report insufficient data explicitly
                    t_empty = await client.get("/api/care/trends/pat_p4_01?days=14")
                    assert t_empty.status_code == 200
                    assert t_empty.json()["clinical_validation_status"] == "INFORMATIONAL_UNVALIDATED"
                    assert t_empty.json()["data_completeness"]["sufficient_for_trend"] is False

                    # 2. Seed clinical diagnosis, medication, and observation for FHIR R4 export
                    await client.post(
                        "/api/care/clinical/pat_p4_01",
                        json={
                            "record_type": "DIAGNOSIS",
                            "title": "Alzheimer's Disease",
                            "certainty_status": "TRANSCRIBED_FROM_CLINICIAN_DOCUMENT",
                        },
                    )
                    await client.post(
                        "/api/care/medications/pat_p4_01",
                        json={
                            "name": "Memantine",
                            "prescribed_dose": "10 mg",
                            "route": "Oral",
                            "frequency_text": "Twice daily",
                            "reconciliation_status": "CONTINUED",
                        },
                    )
                    await client.post(
                        "/api/care/observations/pat_p4_01",
                        json={
                            "severity": "INFO",
                            "details": {"observation_type": "SLEEP", "duration_hours": 7.5},
                        },
                    )

                    bundle_res = await client.get("/api/care/fhir/export/pat_p4_01")
                    assert bundle_res.status_code == 200
                    bundle = bundle_res.json()
                    assert bundle["resourceType"] == "Bundle"
                    types = [e["resource"]["resourceType"] for e in bundle["entry"]]
                    assert "Patient" in types
                    assert "Condition" in types
                    assert "MedicationRequest" in types
                    assert "Observation" in types

                    # 3. Technical user blocked (403)
                    current["actor"] = tech_actor
                    assert (await client.get("/api/care/trends/pat_p4_01")).status_code == 403
                    assert (await client.get("/api/care/fhir/export/pat_p4_01")).status_code == 403
            finally:
                app.dependency_overrides.clear()

    asyncio.run(_run())
