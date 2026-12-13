"""
End-to-End Person 1 (Module A) + Person 2 (Module B) Integration Regression Test.

Verifies the complete lifecycle on an isolated test database:
  Patient GPS / trajectory ingestion -> Geofence breach -> Person 2 AlertRecordRow
  creation & duplicate suppression -> Family Hub consolidated alert visibility ->
  Caregiver acknowledgement -> Primary-to-secondary escalation -> Persisted state +
  Ordered risk history & daily movement summary.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

import app.db as app_db
from app.db import (
    AlertRecordRow,
    CaregiverPatientLinkRow,
    CellDismissalStateRow,
    CompanionSessionRow,
    ConsentRecordRow,
    FamilyInvitationRow,
    GeofenceStateRow,
    GroupSeparationStateRow,
    LoopStateRow,
    PDRStateRow,
    PatientDeviceRow,
    RefreshSessionRow,
    RiskScoreHistoryRow,
    SafeZoneRow,
    UserRow,
    WearableReadingRow,
    WsTicketRow,
    dispose_engine,
    init_db,
)
from app.main import app
from app.services.auth_service import (
    create_patient_device,
    link_caregiver_patient,
    provision_user_account,
)
from app.services.inference_service import reset_inference_engine
from app.services.rate_limiter import reset_rate_limiters
from app.state_machines.behavioral_escalation import reset_behavioral_state
from app.websocket import risk_stream

_TEST_JWT_SECRET = "p1_p2_integration_test_jwt_secret_minimum_32_bytes"


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", _TEST_JWT_SECRET)
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("WS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("ENFORCE_HTTPS", "true")
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_DEV", "false")
    monkeypatch.setenv("ENABLE_DEV_SIMULATION", "false")

    reset_rate_limiters()
    reset_inference_engine()
    reset_behavioral_state()
    risk_stream._risk_connections.clear()
    risk_stream._alert_connections.clear()
    risk_stream._ws_socket_actors.clear()

    async def _clean():
        async with app_db.async_session() as session:
            for model in (
                WsTicketRow,
                RefreshSessionRow,
                PatientDeviceRow,
                FamilyInvitationRow,
                CaregiverPatientLinkRow,
                CompanionSessionRow,
                RiskScoreHistoryRow,
                WearableReadingRow,
                AlertRecordRow,
                CellDismissalStateRow,
                GeofenceStateRow,
                GroupSeparationStateRow,
                LoopStateRow,
                PDRStateRow,
                SafeZoneRow,
                ConsentRecordRow,
                UserRow,
            ):
                await session.execute(delete(model))
            await session.commit()

    asyncio.run(_clean())
    yield


def _https_client() -> TestClient:
    return TestClient(app, base_url="https://care.example.org")


def _login(client: TestClient, email: str, password: str) -> str:
    res = client.post("/api/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return res.json()["access_token"]


def _seed_care_team():
    async def _seed():
        await provision_user_account(
            user_id="cg_primary_p12",
            email="primary_p12@example.org",
            password="PrimaryPassword123!",
            role="caregiver",
            display_name="Primary Guardian",
        )
        await provision_user_account(
            user_id="cg_secondary_p12",
            email="secondary_p12@example.org",
            password="SecondaryPassword123!",
            role="caregiver",
            display_name="Secondary Nurse",
        )
        await provision_user_account(
            user_id="pt_p12",
            email="patient_p12@example.org",
            password="PatientPassword123!",
            role="patient",
            display_name="Eleanor P12",
        )
        await link_caregiver_patient(
            caregiver_id="cg_primary_p12",
            patient_id="pt_p12",
            access_level="primary_guardian",
            relationship="mother",
        )
        await link_caregiver_patient(
            caregiver_id="cg_secondary_p12",
            patient_id="pt_p12",
            access_level="secondary_caregiver",
            relationship="nurse",
        )
        _, device_token = await create_patient_device(patient_id="pt_p12", device_name="GPS Watch")
        return device_token

    return asyncio.run(_seed())


def test_gps_geofence_to_person2_alert_ack_escalate_and_persistence():
    device_token = _seed_care_team()
    client = _https_client()

    primary_jwt = _login(client, "primary_p12@example.org", "PrimaryPassword123!")
    secondary_jwt = _login(client, "secondary_p12@example.org", "SecondaryPassword123!")

    primary_headers = {"Authorization": f"Bearer {primary_jwt}"}
    secondary_headers = {"Authorization": f"Bearer {secondary_jwt}"}
    device_headers = {"Authorization": f"Bearer {device_token}"}

    # 1. Grant consent and configure Home Safe Zone (Saved Place)
    consent_res = client.post(
        "/api/consent/record",
        json={
            "user_id": "pt_p12",
            "guardian_consent": {
                "granted": True,
                "guardian_id": "cg_primary_p12",
                "granted_at": datetime.now(timezone.utc).isoformat(),
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
        headers=primary_headers,
    )
    assert consent_res.status_code in (200, 201), consent_res.text

    # Regression: GET /api/consent/{user_id} must serialize cleanly when end_user_consent_applicable=False
    get_consent_res = client.get("/api/consent/pt_p12", headers=primary_headers)
    assert get_consent_res.status_code == 200, get_consent_res.text
    assert get_consent_res.json()["end_user_consent_applicable"] is False
    assert get_consent_res.json()["end_user_consent"] is None

    zone_res = client.post(
        "/api/safe-zones/pt_p12",
        json={
            "name": "Home",
            "zone_type": "circle",
            "center_lat": 39.9750,
            "center_lng": 116.3300,
            "radius_m": 120.0,
            "place_category": "home",
            "is_enabled": True,
        },
        headers=primary_headers,
    )
    assert zone_res.status_code in (200, 201), zone_res.text

    # 2. Stream ordered GPS trajectory: INSIDE -> 1st OUTSIDE (EXIT_PENDING) -> 2nd OUTSIDE (BREACHED) -> 3rd OUTSIDE (dedup)
    base_ts = datetime.now(timezone.utc) - timedelta(minutes=6)
    coords = [
        (39.9750, 116.3300, 0.9),   # inside Home
        (39.9785, 116.3300, 1.3),   # ~389m north (outside #1 -> EXIT_PENDING)
        (39.9792, 116.3300, 1.4),   # ~467m north (outside #2 -> BREACHED -> alert created)
        (39.9798, 116.3300, 1.2),   # ~534m north (outside #3 -> deduplicated, no duplicate alert)
    ]

    for idx, (lat, lng, speed) in enumerate(coords):
        ts = (base_ts + timedelta(seconds=idx * 30)).isoformat()
        ing = client.post(
            "/api/telemetry/ingest",
            json={
                "user_id": "pt_p12",
                "timestamp": ts,
                "location": {"lat": lat, "lng": lng, "altitude_m": 45.0},
                "sensor_metrics": {
                    "speed_mps": speed,
                    "heading_deg": 0.0,
                    "horizontal_accuracy_m": 8.0,
                    "battery_pct": 88.0,
                },
                "signal_status": {
                    "state": "VALID",
                    "reason": "GPS fix OK",
                },
                "wearable_metrics": {
                    "heart_rate_bpm": 74.0 + idx,
                    "wear_state": "ON_WRIST",
                    "timestamp": ts,
                    "sensor_status": "OK",
                },
            },
            headers=device_headers,
        )
        assert ing.status_code == 200, ing.text

    # Verify ordered trajectory history and daily movement summary
    hist_res = client.get("/api/risk-history/pt_p12", headers=primary_headers)
    assert hist_res.status_code == 200, hist_res.text
    hist_points = hist_res.json()
    assert len(hist_points) == 4
    timestamps = [datetime.fromisoformat(p["timestamp"].replace("Z", "+00:00")) for p in hist_points]
    assert timestamps == sorted(timestamps)
    assert pytest.approx(hist_points[0]["location"]["lat"], abs=1e-5) == 39.9750
    assert pytest.approx(hist_points[-1]["location"]["lat"], abs=1e-5) == 39.9798

    summary_res = client.get("/api/risk-history/pt_p12/daily-summary", headers=primary_headers)
    assert summary_res.status_code == 200, summary_res.text
    summary_body = summary_res.json()
    assert summary_body["unusual_events"]["geofence_events"] >= 1
    assert summary_body["data_coverage"]["total_points"] == 4

    # 3. Verify single deduplicated Person 2 alert appears in alerts API and Family Hub overview
    alerts_res = client.get("/api/alerts/user/pt_p12", headers=primary_headers)
    assert alerts_res.status_code == 200, alerts_res.text
    active_alerts = [a for a in alerts_res.json() if a["status"] == "PENDING"]
    assert len(active_alerts) == 1
    alert_id = active_alerts[0]["alert_id"]

    fam_res = client.get("/api/family/overview", headers=primary_headers)
    assert fam_res.status_code == 200, fam_res.text
    fam_alerts = fam_res.json()["consolidated_alerts"]
    assert any(a["alert_id"] == alert_id and a["status"] == "PENDING" for a in fam_alerts)

    # 4. Acknowledge -> Escalate to Secondary Caregiver
    ack_res = client.post(f"/api/alerts/{alert_id}/acknowledge", headers=primary_headers)
    assert ack_res.status_code == 200, ack_res.text
    assert ack_res.json()["alert_status"] == "ACKNOWLEDGED"

    esc_res = client.post(
        f"/api/alerts/{alert_id}/escalate",
        json={"reason": "No response after acknowledgement"},
        headers=primary_headers,
    )
    assert esc_res.status_code == 200, esc_res.text
    esc_body = esc_res.json()
    assert esc_body["alert_status"] == "ESCALATED"
    assert esc_body["alert"]["alert_tier"] == 3
    assert any(t["caregiver_id"] == "cg_secondary_p12" for t in esc_body["escalated_to"])

    # 5. Secondary caregiver & persisted state check
    sec_alerts = client.get("/api/alerts/user/pt_p12", headers=secondary_headers)
    assert sec_alerts.status_code == 200, sec_alerts.text
    matched = [a for a in sec_alerts.json() if a["alert_id"] == alert_id]
    assert len(matched) == 1
    assert matched[0]["status"] == "ESCALATED"
    assert matched[0]["alert_tier"] == 3
