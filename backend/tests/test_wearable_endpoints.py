"""
Unit and Integration tests for Wearable Biometrics API endpoints (/api/wearable).
"""
import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sys

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

from app.main import app
from app.db import init_db, dispose_engine, async_session, WearableReadingRow, ConsentRecordRow


@pytest.fixture(scope="module", autouse=True)
def setup_db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def clean_wearables():
    async def _clean():
        async with async_session() as session:
            await session.execute(delete(WearableReadingRow))
            await session.execute(delete(ConsentRecordRow))
            await session.commit()
    asyncio.run(_clean())


def _grant_consent(client: TestClient, user_id: str):
    payload = {
        "user_id": user_id,
        "guardian_consent": {
            "granted": True,
            "granted_at": "2026-10-23T10:00:00Z",
            "guardian_id": "guardian_hr_test",
        },
        "end_user_consent_applicable": False,
        "data_retention_ack": True,
    }
    resp = client.post("/api/consent/record", json=payload)
    assert resp.status_code == 200


def test_wearable_latest_no_data():
    client = TestClient(app)
    resp = client.get("/api/wearable/user_empty/latest")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "NO_DATA"
    assert data["user_id"] == "user_empty"
    assert data["reading"] is None


def test_telemetry_with_wearable_and_latest_endpoint():
    client = TestClient(app)
    user_id = "patient_hr_live"
    _grant_consent(client, user_id)

    # Ingest telemetry with wearable metrics
    now_iso = datetime.now(timezone.utc).isoformat()
    telemetry_payload = {
        "user_id": user_id,
        "timestamp": now_iso,
        "location": {"lat": 39.9042, "lng": 116.4074, "altitude_m": 12.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": 4.5,
            "speed_mps": 0.5,
            "heading_deg": 90.0,
            "activity_type": "WALKING",
            "battery_pct": 92,
        },
        "signal_status": {"state": "VALID"},
        "wearable_metrics": {
            "heart_rate_bpm": 78,
            "timestamp": now_iso,
            "wear_state": "ON_WRIST",
            "sensor_status": "ACCURACY_HIGH",
        },
    }

    ingest_resp = client.post("/api/telemetry/ingest", json=telemetry_payload)
    assert ingest_resp.status_code == 200
    risk_output = ingest_resp.json()
    assert risk_output["wearable_metrics"] is not None
    assert risk_output["wearable_metrics"]["heart_rate_bpm"] == 78

    # Query latest wearable reading
    latest_resp = client.get(f"/api/wearable/{user_id}/latest")
    assert latest_resp.status_code == 200
    latest_data = latest_resp.json()
    assert latest_data["status"] == "SUCCESS"
    assert latest_data["user_id"] == user_id
    assert latest_data["reading"]["heart_rate_bpm"] == 78
    assert latest_data["reading"]["wear_state"] == "ON_WRIST"
    assert latest_data["is_stale"] is False
    assert latest_data["age_seconds"] < 10.0

    # Query wearable history
    hist_resp = client.get(f"/api/wearable/{user_id}/history?limit=10")
    assert hist_resp.status_code == 200
    hist_data = hist_resp.json()
    assert len(hist_data) == 1
    assert hist_data[0]["heart_rate_bpm"] == 78
    assert hist_data[0]["wear_state"] == "ON_WRIST"


def test_wearable_latest_enforces_consent_and_reports_stale_age(monkeypatch):
    from datetime import timedelta
    from app.db import CaregiverPatientLinkRow, UserRow
    from app.services.auth_service import link_caregiver_patient, provision_user_account
    from app.services.rate_limiter import reset_rate_limiters

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", "wearable_test_prod_jwt_secret_minimum_32_bytes_key")
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_DEV", "false")
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("ENFORCE_HTTPS", "true")
    reset_rate_limiters()

    async def _clean_and_seed():
        async with async_session() as session:
            await session.execute(delete(CaregiverPatientLinkRow))
            await session.execute(delete(UserRow))
            await session.commit()
        await provision_user_account(
            user_id="cg_wear_1",
            email="cgwear@example.org",
            password="StrongPassword123!",
            role="caregiver",
        )
        await provision_user_account(
            user_id="pt_wear_1",
            email="ptwear@example.org",
            password="StrongPassword123!",
            role="patient",
        )
        await link_caregiver_patient(
            caregiver_id="cg_wear_1",
            patient_id="pt_wear_1",
            access_level="primary_guardian",
            granted_by="cg_wear_1",
        )
        async with async_session() as session:
            session.add(
                WearableReadingRow(
                    user_id="pt_wear_1",
                    timestamp=datetime.now(timezone.utc) - timedelta(minutes=15),
                    heart_rate_bpm=72,
                    wear_state="ON_WRIST",
                    sensor_status="BLE_WEARABLE_DEVICE",
                )
            )
            await session.commit()

    asyncio.run(_clean_and_seed())

    client = TestClient(app, base_url="https://testserver")
    login_res = client.post(
        "/api/auth/login",
        json={"email": "cgwear@example.org", "password": "StrongPassword123!"},
    )
    assert login_res.status_code == 200
    headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

    # Before consent: /latest and /history MUST return 403 and withhold BPM
    assert client.get("/api/wearable/pt_wear_1/latest", headers=headers).status_code == 403
    assert client.get("/api/wearable/pt_wear_1/history", headers=headers).status_code == 403

    # After consent: historical reading returns 200 with actual timestamp and is_stale=True
    consent_res = client.post(
        "/api/consent/record",
        headers=headers,
        json={
            "user_id": "pt_wear_1",
            "guardian_consent": {
                "granted": True,
                "granted_at": datetime.now(timezone.utc).isoformat(),
                "guardian_id": "cg_wear_1",
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    )
    assert consent_res.status_code == 200
    latest_res = client.get("/api/wearable/pt_wear_1/latest", headers=headers)
    assert latest_res.status_code == 200
    body = latest_res.json()
    assert body["status"] == "SUCCESS"
    assert body["reading"]["heart_rate_bpm"] == 72
    assert body["reading"]["timestamp"] is not None
    assert body["is_stale"] is True
    assert body["age_seconds"] >= 800.0
