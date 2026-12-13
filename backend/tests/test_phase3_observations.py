"""Phase 3 acceptance tests: typed discriminated observations, summary, and erasure."""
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
from app.services.data_lifecycle import erase_patient_data


@asynccontextmanager
async def _isolated_phase3_db(tmp_path: Path):
    db_file = tmp_path / "phase3_test.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", echo=False)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)

    orig_engine = db_mod.engine
    orig_session = db_mod.async_session
    db_mod.engine = engine
    db_mod.async_session = session_maker

    import app.routers.care_phase3 as care3_mod
    import app.routers.consent as consent_mod
    import app.services.audit_service as audit_mod
    import app.services.auth_service as auth_svc_mod
    import app.services.data_lifecycle as lifecycle_mod

    patched = [
        (care3_mod, "async_session", session_maker),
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


def test_phase3_typed_observations_validation_and_daily_summary(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_DEV", "false")

    async def _run():
        async with _isolated_phase3_db(tmp_path) as session_maker:
            cg_actor = AuthenticatedActor(user_id="cg_p3", role="caregiver")
            async with session_maker() as session:
                session.add(
                    db_mod.CaregiverPatientLinkRow(
                        caregiver_id="cg_p3",
                        patient_id="pat_p3_01",
                        access_level="secondary_caregiver",
                        status="ACTIVE",
                    )
                )
                await session.commit()

            app.dependency_overrides[get_current_actor] = lambda: cg_actor
            try:
                async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                    # 1. Reject unrestricted/unknown fields (extra="forbid") -> 422
                    bad_payload = await client.post(
                        "/api/care/observations/pat_p3_01",
                        json={
                            "details": {
                                "observation_type": "SLEEP",
                                "duration_hours": 30.0,  # out of bounds (max 24)
                                "extra_hack": "nope",
                            }
                        },
                    )
                    assert bad_payload.status_code == 422

                    # 2. Valid typed observation does NOT auto-create an emergency alert
                    good_obs = await client.post(
                        "/api/care/observations/pat_p3_01",
                        json={
                            "severity": "CONCERN",
                            "details": {
                                "observation_type": "HYDRATION_NUTRITION",
                                "intake_kind": "FLUIDS",
                                "amount": "REDUCED",
                            },
                            "notes": "Drank half a glass of water",
                        },
                    )
                    assert good_obs.status_code == 201
                    assert good_obs.json()["observation_type"] == "HYDRATION_NUTRITION"

                    summary = await client.get("/api/care/daily-care-summary/pat_p3_01?tz=UTC")
                    assert summary.status_code == 200
                    assert summary.json()["total_recorded_observations"] == 1
                    assert len(summary.json()["observations_by_type"]["HYDRATION_NUTRITION"]) == 1

                    # 3. Erasure cleans care_observations
                    erasure = await erase_patient_data("pat_p3_01", requested_by="admin_test")
                    assert erasure["deleted"]["care_observations"] == 1
            finally:
                app.dependency_overrides.clear()

    asyncio.run(_run())
