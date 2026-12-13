"""
Batch 12A Regression Tests — URL GPS Coordinate Privacy & Companion Location Resolution.

Verifies:
1. GET /api/companion/sessions/active/{patient_id} rejects GPS coordinates in query params (422).
2. GET /api/companion/sessions/active/{patient_id} evaluates accompaniment strictly using
   server-side persisted, consent-checked telemetry (With Companion, Separated, missing/invalid,
   stale companion >60s, and revoked consent).
3. POST /api/companion/group-separation/evaluate rejects GPS coordinates in query params (422),
   accepts JSON payloads, validates coordinate bounds/finiteness, and enforces RBAC.
"""
import asyncio
import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.main import app
from app.db import (
    init_db,
    dispose_engine,
    async_session,
    AlertRecordRow,
    CaregiverPatientLinkRow,
    CompanionSessionRow,
    ConsentRecordRow,
    GroupSeparationStateRow,
    RiskScoreHistoryRow,
)
from app.services.auth_service import AuthenticatedActor, get_current_actor


_PATIENTS = ["pat_12a_a", "pat_12a_b", "pat_12a_eval"]
_CAREGIVERS = ["cg_sec_12a", "cg_pri_12a"]


@pytest.fixture(scope="session", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean_rows():
    async def _clean():
        async with async_session() as session:
            await session.execute(
                delete(ConsentRecordRow).where(ConsentRecordRow.user_id.in_(_PATIENTS))
            )
            await session.execute(
                delete(CompanionSessionRow).where(CompanionSessionRow.patient_id.in_(_PATIENTS))
            )
            await session.execute(
                delete(RiskScoreHistoryRow).where(RiskScoreHistoryRow.user_id.in_(_PATIENTS))
            )
            await session.execute(
                delete(GroupSeparationStateRow).where(GroupSeparationStateRow.patient_id.in_(_PATIENTS))
            )
            await session.execute(
                delete(AlertRecordRow).where(AlertRecordRow.user_id.in_(_PATIENTS))
            )
            await session.execute(
                delete(CaregiverPatientLinkRow).where(
                    CaregiverPatientLinkRow.caregiver_id.in_(_CAREGIVERS)
                )
            )
            await session.commit()

    asyncio.run(_clean())
    yield
    asyncio.run(_clean())
    app.dependency_overrides.clear()


@pytest.fixture
def client():
    return TestClient(app)


def _grant_consent(client: TestClient, patient_id: str, consented: bool = True) -> None:
    now = datetime.now(timezone.utc).isoformat()
    res = client.post(
        "/api/consent/record",
        json={
            "user_id": patient_id,
            "guardian_consent": {
                "granted": consented,
                "granted_at": now,
                "guardian_id": "guardian_bob",
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    )
    assert res.status_code == 200


def _create_active_session(client: TestClient, patient_id: str, comp_lat: float, comp_lng: float, comp_ts: datetime | None = None) -> tuple[str, str]:
    create_res = client.post(
        "/api/companion/sessions/create",
        json={"patient_id": patient_id, "validity_minutes": 60},
    )
    assert create_res.status_code == 200
    sid = create_res.json()["session_id"]
    token = create_res.json()["invite_token"]
    consent_res = client.post(
        "/api/companion/invite/consent",
        json={"granted": True, "companion_alias": "Trusted Companion"},
        headers={"X-Companion-Token": token},
    )
    assert consent_res.status_code == 200
    loc_res = client.post(
        f"/api/companion/sessions/{sid}/location",
        json={
            "companion_token": token,
            "lat": comp_lat,
            "lng": comp_lng,
            "accuracy_m": 5.0,
            "timestamp": (comp_ts or datetime.now(timezone.utc)).isoformat(),
        },
    )
    assert loc_res.status_code == 200
    return sid, token


def _insert_patient_history(patient_id: str, raw_json: str, ts: datetime | None = None) -> None:
    async def _ins():
        async with async_session() as session:
            session.add(
                RiskScoreHistoryRow(
                    user_id=patient_id,
                    timestamp=ts or datetime.now(timezone.utc),
                    risk_tier="LOW",
                    risk_score=10.0,
                    polling_tier=1,
                    grid_cell_id="8928308280fffff",
                    raw_output_json=raw_json,
                )
            )
            await session.commit()

    asyncio.run(_ins())


@pytest.mark.parametrize("param_name,param_val", [
    ("patient_lat", "37.7785"),
    ("patient_lng", "-122.4194"),
    ("lat", "37.7785"),
    ("lng", "-122.4194"),
])
def test_active_session_rejects_gps_query_params(client: TestClient, param_name: str, param_val: str):
    _grant_consent(client, "pat_12a_a")
    res = client.get(f"/api/companion/sessions/active/pat_12a_a?{param_name}={param_val}")
    assert res.status_code == 422
    assert "URL query parameters" in res.json()["detail"]


def test_active_session_server_side_location_states_and_consent(client: TestClient):
    pid = "pat_12a_b"
    _grant_consent(client, pid, consented=True)
    now = datetime.now(timezone.utc)
    sid, token = _create_active_session(client, pid, 37.7750, -122.4194, comp_ts=now)

    # 1. Missing patient telemetry -> Accompaniment Unverified
    res_missing = client.get(f"/api/companion/sessions/active/{pid}")
    assert res_missing.status_code == 200
    assert res_missing.json()["active_session"]["accompaniment_status"] == "Accompaniment Unverified"

    # 2. Invalid/corrupt persisted location -> Accompaniment Unverified (fail safe)
    _insert_patient_history(
        pid,
        json.dumps({"location": {"lat": 999.0, "lng": -122.4194}}),
        ts=now - timedelta(seconds=3),
    )
    res_invalid = client.get(f"/api/companion/sessions/active/{pid}")
    assert res_invalid.status_code == 200
    assert res_invalid.json()["active_session"]["accompaniment_status"] == "Accompaniment Unverified"

    # 3. Valid persisted patient telemetry within threshold -> With Companion
    _insert_patient_history(
        pid,
        json.dumps({"location": {"lat": 37.7751, "lng": -122.4194, "accuracy_m": 4.0}}),
        ts=now - timedelta(seconds=2),
    )
    res_close = client.get(f"/api/companion/sessions/active/{pid}")
    assert res_close.status_code == 200
    assert res_close.json()["active_session"]["accompaniment_status"] == "With Companion"

    # 4. Valid persisted patient telemetry beyond threshold -> Separated
    _insert_patient_history(
        pid,
        json.dumps({"location": {"lat": 37.7810, "lng": -122.4194, "accuracy_m": 4.0}}),
        ts=now - timedelta(seconds=1),
    )
    res_sep = client.get(f"/api/companion/sessions/active/{pid}")
    assert res_sep.status_code == 200
    assert res_sep.json()["active_session"]["accompaniment_status"] == "Separated"

    # 5. Stale companion timestamp (>60s) overrides valid patient telemetry -> Accompaniment Unverified
    async def _make_companion_stale():
        async with async_session() as session:
            from sqlalchemy import update
            await session.execute(
                update(CompanionSessionRow)
                .where(CompanionSessionRow.session_id == sid)
                .values(last_companion_timestamp=now - timedelta(seconds=90))
            )
            await session.commit()

    asyncio.run(_make_companion_stale())
    res_stale = client.get(f"/api/companion/sessions/active/{pid}")
    assert res_stale.status_code == 200
    assert res_stale.json()["active_session"]["accompaniment_status"] == "Accompaniment Unverified"

    # 6. Revoked patient consent returns active_session: None
    _grant_consent(client, pid, consented=False)
    res_revoked = client.get(f"/api/companion/sessions/active/{pid}")
    assert res_revoked.status_code == 200
    assert res_revoked.json()["active_session"] is None


def test_group_separation_evaluate_requires_json_body_and_rbac(client: TestClient):
    pid = "pat_12a_eval"
    _grant_consent(client, pid, consented=True)

    # 1. URL query params rejected with 422 even when JSON body is present
    res_q = client.post(
        f"/api/companion/group-separation/evaluate?patient_id={pid}&patient_lat=37.775&patient_lng=-122.4194",
        json={"patient_id": pid, "patient_lat": 37.775, "patient_lng": -122.4194},
    )
    assert res_q.status_code == 422

    # 2. Invalid/out-of-range JSON coordinates rejected
    res_bad_coords = client.post(
        "/api/companion/group-separation/evaluate",
        json={"patient_id": pid, "patient_lat": 120.0, "patient_lng": -122.4194},
    )
    assert res_bad_coords.status_code == 422

    # 3. Seed caregiver links; secondary caregiver denied (requires manage_safety)
    async def _seed_links():
        async with async_session() as session:
            session.add(
                CaregiverPatientLinkRow(
                    caregiver_id="cg_sec_12a",
                    patient_id=pid,
                    access_level="secondary_caregiver",
                    status="ACTIVE",
                )
            )
            session.add(
                CaregiverPatientLinkRow(
                    caregiver_id="cg_pri_12a",
                    patient_id=pid,
                    access_level="primary_guardian",
                    status="ACTIVE",
                )
            )
            await session.commit()

    asyncio.run(_seed_links())

    app.dependency_overrides[get_current_actor] = lambda: AuthenticatedActor(
        user_id="cg_sec_12a",
        role="caregiver",
        is_legacy_dev=False,
    )
    res_sec = client.post(
        "/api/companion/group-separation/evaluate",
        json={"patient_id": pid, "patient_lat": 37.775, "patient_lng": -122.4194},
    )
    assert res_sec.status_code == 403

    # 4. Primary caregiver succeeds via JSON body
    app.dependency_overrides[get_current_actor] = lambda: AuthenticatedActor(
        user_id="cg_pri_12a",
        role="caregiver",
        is_legacy_dev=False,
    )
    res_ok = client.post(
        "/api/companion/group-separation/evaluate",
        json={
            "patient_id": pid,
            "patient_lat": 37.775,
            "patient_lng": -122.4194,
            "patient_accuracy_m": 5.0,
            "separation_distance_m": 50.0,
            "persistence_readings": 2,
        },
    )
    assert res_ok.status_code == 200
    assert "status" in res_ok.json()
