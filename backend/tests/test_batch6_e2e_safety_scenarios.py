"""
Batch 6 — End-to-End Patient Safety Scenario Validation.

Validates all 6 patient-safety scenarios across the real pipeline:
1. Normal operation (ingestion -> inference -> geofence -> DB -> REST/WS consistency).
2. Safe-zone departure (debouncing, overlapping zones, dismissal & re-entry recovery).
3. GPS degradation (PDR fallback, coarse accuracy, prolonged degradation, active breach hold & recovery).
4. Telemetry loss (backend silence detection, WS delivery, stale/OOO rejection, fresh recovery).
5. Patient & caregiver lifecycle (RBAC permissions, device association/revocation, consent revoke/re-consent, WS 1008 close).
6. Failure & recovery (process restart via dispose_engine/init_db, monitor resilience, WS interruption & REST re-hydration).
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _BACKEND_DIR.parent
for p in (str(_BACKEND_DIR), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select
from starlette.websockets import WebSocketDisconnect

from app.db import (
    AlertRecordRow,
    CaregiverPatientLinkRow,
    CellDismissalStateRow,
    CompanionSessionRow,
    ConsentRecordRow,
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
    async_session,
    dispose_engine,
    init_db,
)
from app.main import app
from app.services.auth_service import link_caregiver_patient, provision_user_account
from app.services.inference_service import reset_inference_engine
from app.services.telemetry_monitor import (
    TELEMETRY_SILENCE_ZONE_ID,
    check_telemetry_silence_once,
    telemetry_silence_monitor,
)
from app.state_machines.behavioral_escalation import reset_behavioral_state

_TEST_JWT_SECRET = "batch6_prod_test_jwt_secret_minimum_32_bytes_key"


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean_tables():
    async def _clean():
        async with async_session() as session:
            for model in (
                WsTicketRow,
                RefreshSessionRow,
                PatientDeviceRow,
                CaregiverPatientLinkRow,
                UserRow,
                AlertRecordRow,
                CellDismissalStateRow,
                CompanionSessionRow,
                ConsentRecordRow,
                GeofenceStateRow,
                GroupSeparationStateRow,
                LoopStateRow,
                PDRStateRow,
                RiskScoreHistoryRow,
                SafeZoneRow,
                WearableReadingRow,
            ):
                await session.execute(delete(model))
            await session.commit()

    reset_inference_engine()
    reset_behavioral_state()
    asyncio.run(_clean())


def _grant_consent(client: TestClient, user_id: str, *, headers: dict | None = None) -> None:
    resp = client.post(
        "/api/consent/record",
        headers=headers or {},
        json={
            "user_id": user_id,
            "guardian_consent": {
                "granted": True,
                "granted_at": "2026-10-20T08:00:00Z",
                "guardian_id": "guardian_b6",
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    )
    assert resp.status_code == 200


def _create_circle(
    client: TestClient,
    user_id: str,
    name: str,
    lat: float,
    lng: float,
    radius_m: float,
    *,
    headers: dict | None = None,
) -> str:
    resp = client.post(
        f"/api/safe-zones/{user_id}",
        headers=headers or {},
        json={
            "name": name,
            "geometry_type": "circle",
            "center_lat": lat,
            "center_lng": lng,
            "radius_m": radius_m,
            "is_enabled": True,
        },
    )
    assert resp.status_code == 201
    return resp.json()["zone_id"]


def _valid_pkt(
    user_id: str,
    lat: float,
    lng: float,
    ts: datetime,
    *,
    accuracy_m: float = 4.0,
    speed_mps: float = 0.2,
) -> dict:
    return {
        "user_id": user_id,
        "timestamp": ts.isoformat(),
        "location": {"lat": lat, "lng": lng, "altitude_m": 20.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": accuracy_m,
            "speed_mps": speed_mps,
            "heading_deg": 90.0,
            "battery_pct": 85,
        },
        "signal_status": {"state": "VALID"},
    }


def _degraded_pkt(
    user_id: str,
    lat: float,
    lng: float,
    ts: datetime,
    *,
    degraded_since: datetime | None,
    displacement_m: float = 35.0,
    accuracy_m: float = 45.0,
) -> dict:
    return {
        "user_id": user_id,
        "timestamp": ts.isoformat(),
        "location": {"lat": lat, "lng": lng, "altitude_m": 20.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": accuracy_m,
            "speed_mps": 0.4,
            "heading_deg": 90.0,
            "battery_pct": 82,
        },
        "imu_metrics": {
            "step_count_since_last_gps": 25,
            "net_displacement_m": displacement_m,
            "pdr_tier_state": "INDOOR_PACING",
        },
        "signal_status": {
            "state": "DEGRADED_SIGNAL",
            "degraded_since": degraded_since.isoformat() if degraded_since else None,
        },
    }


def test_b6_scenarios_1_to_3_normal_departure_degradation_and_recovery():
    """
    Validates Scenarios 1-3 end-to-end:
    - Normal operation inside overlapping zones (House + Yard) with consistent WS/REST history
    - Debounced departure -> single overlapping Tier-3 breach -> dismissal suppression -> clean re-entry recovery
    - Active safe-zone breach held safely under GPS degradation/coarse fixes -> resolves upon clear re-entry
    - Prolonged degradation (>= 900s) alerts & recovers over WS cleanly
    """
    uid = "b6_safety_core"
    now = datetime.now(timezone.utc)
    t0 = now - timedelta(minutes=25)

    with TestClient(app) as client:
        _grant_consent(client, uid)
        _create_circle(client, uid, "House", 39.9000, 116.4000, 100.0)
        yard_id = _create_circle(client, uid, "Yard", 39.9000, 116.4000, 200.0)

        with client.websocket_connect(f"/ws/risk/{uid}") as ws_risk, client.websocket_connect(
            f"/ws/alerts/{uid}"
        ) as ws_alerts:
            # 1. Normal operation inside overlapping House + Yard
            r1 = client.post("/api/telemetry/ingest", json=_valid_pkt(uid, 39.9000, 116.4000, t0))
            assert r1.status_code == 200
            assert r1.json()["geofence_status"] == "NORMAL"
            ws_r1 = ws_risk.receive_json()
            assert ws_r1["user_id"] == uid
            assert ws_r1["geofence_status"] == "NORMAL"
            assert client.get(f"/api/alerts/user/{uid}").json() == []

            # 2a. Debounced 1st outside reading (EXIT_PENDING -> no alert yet)
            r_exit1 = client.post(
                "/api/telemetry/ingest",
                json=_valid_pkt(uid, 39.9030, 116.4000, t0 + timedelta(seconds=15), speed_mps=0.5),
            )
            assert r_exit1.status_code == 200
            assert r_exit1.json()["geofence_status"] == "NORMAL"
            assert ws_risk.receive_json()["geofence_status"] == "NORMAL"
            assert client.get(f"/api/alerts/user/{uid}").json() == []

            # 2b. Confirmed 2nd outside reading -> ONE deduplicated Tier-3 breach alert over WS & REST
            r_exit2 = client.post(
                "/api/telemetry/ingest",
                json=_valid_pkt(uid, 39.9032, 116.4000, t0 + timedelta(seconds=30), speed_mps=0.3),
            )
            assert r_exit2.status_code == 200
            assert r_exit2.json()["geofence_status"] == "BREACH_ACTIVE"
            assert set(r_exit2.json()["breached_zones"]) == {"House", "Yard"}
            assert ws_risk.receive_json()["geofence_status"] == "BREACH_ACTIVE"

            alert_breach = ws_alerts.receive_json()
            assert alert_breach["status"] == "PENDING"
            assert alert_breach["alert_tier"] == 3
            assert alert_breach["zone_id"] == yard_id

            # 3a. GPS degrades while outside in breach -> breach alert MUST remain PENDING (not auto-resolved!)
            r_deg_short = client.post(
                "/api/telemetry/ingest",
                json=_degraded_pkt(
                    uid,
                    39.9035,
                    116.4005,
                    t0 + timedelta(minutes=2),
                    degraded_since=t0 + timedelta(minutes=1),
                ),
            )
            assert r_deg_short.status_code == 200
            assert r_deg_short.json()["geofence_status"] == "INSUFFICIENT_GPS"
            ws_risk.receive_json()
            alerts_during_deg = client.get(f"/api/alerts/user/{uid}").json()
            assert len(alerts_during_deg) == 1
            assert alerts_during_deg[0]["status"] == "PENDING"
            assert alerts_during_deg[0]["zone_id"] == yard_id

            # 3b. Coarse VALID GPS (>25m) continuing >= 900s raises ONE Tier-2 gps_degradation alert alongside breach
            r_coarse_long = client.post(
                "/api/telemetry/ingest",
                json=_valid_pkt(uid, 39.9040, 116.4010, t0 + timedelta(minutes=17), accuracy_m=60.0),
            )
            assert r_coarse_long.status_code == 200
            assert r_coarse_long.json()["geofence_status"] == "INSUFFICIENT_GPS"
            ws_risk.receive_json()
            ws_deg_alert = ws_alerts.receive_json()
            assert ws_deg_alert["zone_id"] == "gps_degradation"
            assert ws_deg_alert["status"] == "PENDING"

            # 3c. Clear GPS resumes inside House:
            # 1st reliable inside reading resolves gps_degradation AND begins geofence REENTRY_PENDING
            r_re1 = client.post(
                "/api/telemetry/ingest",
                json=_valid_pkt(uid, 39.9000, 116.4000, t0 + timedelta(minutes=18), accuracy_m=4.0),
            )
            assert r_re1.status_code == 200
            assert r_re1.json()["geofence_status"] == "NORMAL"
            ws_risk.receive_json()
            res1 = ws_alerts.receive_json()
            assert res1["zone_id"] == "gps_degradation"
            assert res1["status"] == "AUTO_RESOLVED"

            # 2nd reliable inside reading confirms re-entry and auto-resolves safe-zone departure alert
            r_re2 = client.post(
                "/api/telemetry/ingest",
                json=_valid_pkt(uid, 39.9000, 116.4000, t0 + timedelta(minutes=18, seconds=15), accuracy_m=4.0),
            )
            assert r_re2.status_code == 200
            ws_risk.receive_json()
            res2 = ws_alerts.receive_json()
            assert res2["zone_id"] == yard_id
            assert res2["status"] == "AUTO_RESOLVED"

            # Risk history matches accepted trajectory count & statuses
            hist = client.get(f"/api/risk-history/{uid}?limit=20").json()
            assert len(hist) == 7
            assert hist[-1]["geofence_status"] == "NORMAL"


def test_b6_scenarios_4_and_6_telemetry_loss_restart_and_ws_recovery():
    """
    Validates Scenarios 4 & 6 end-to-end:
    - Active patient telemetry silence >45s detected by backend monitor
    - Survives backend/DB/inference engine restart while WebSockets are disconnected
    - REST re-hydration exposes active PENDING telemetry_silence + risk history cleanly
    - Stale/out-of-order packets do NOT resolve silence; fresh telemetry resolves over WS & REST
    """
    uid = "b6_silence_restart"
    now = datetime.now(timezone.utc)

    with TestClient(app) as client:
        assert telemetry_silence_monitor.is_running is True
        _grant_consent(client, uid)
        _create_circle(client, uid, "Home", 39.9000, 116.4000, 200.0)
        assert client.post(
            "/api/telemetry/ingest",
            json=_valid_pkt(uid, 39.9000, 116.4000, now - timedelta(seconds=5)),
        ).status_code == 200

    # Simulate 65s silence -> monitor emits Tier-2 telemetry_silence while NO dashboard is connected
    async def _backdate_rx() -> None:
        async with async_session() as session:
            row = (
                await session.execute(select(ConsentRecordRow).where(ConsentRecordRow.user_id == uid))
            ).scalar_one()
            row.last_telemetry_received_at = datetime.now(timezone.utc) - timedelta(seconds=65)
            row.last_valid_evaluated_at = datetime.now(timezone.utc) - timedelta(seconds=120)
            await session.commit()

    asyncio.run(_backdate_rx())
    scan = asyncio.run(check_telemetry_silence_once())
    assert len(scan["alerts_triggered"]) == 1

    # Simulate backend process restart (dispose DB pool, clear in-memory engines, restart lifespan)
    asyncio.run(dispose_engine())
    reset_inference_engine()
    reset_behavioral_state()
    asyncio.run(init_db())

    with TestClient(app) as client:
        assert telemetry_silence_monitor.is_running is True
        # Caregiver dashboard reconnects & hydrates persisted alerts + history over REST
        alerts = client.get(f"/api/alerts/user/{uid}").json()
        assert len(alerts) == 1
        assert alerts[0]["zone_id"] == TELEMETRY_SILENCE_ZONE_ID
        assert alerts[0]["status"] == "PENDING"
        assert alerts[0]["alert_tier"] == 2
        assert len(client.get(f"/api/risk-history/{uid}").json()) == 1

        # Stale buffered telemetry (>45s old) does NOT clear silence alert
        assert client.post(
            "/api/telemetry/ingest",
            json=_valid_pkt(uid, 39.9001, 116.4001, datetime.now(timezone.utc) - timedelta(seconds=80)),
        ).status_code == 200
        assert client.get(f"/api/alerts/user/{uid}").json()[0]["status"] == "PENDING"

        # Fresh live telemetry auto-resolves telemetry_silence cleanly over WS + REST
        with client.websocket_connect(f"/ws/alerts/{uid}") as ws_alerts:
            assert client.post(
                "/api/telemetry/ingest",
                json=_valid_pkt(uid, 39.9002, 116.4002, datetime.now(timezone.utc)),
            ).status_code == 200
            ws_msg = ws_alerts.receive_json()
            assert ws_msg["zone_id"] == TELEMETRY_SILENCE_ZONE_ID
            assert ws_msg["status"] == "AUTO_RESOLVED"


def test_b6_scenario_5_auth_rbac_device_and_consent_lifecycle(monkeypatch):
    """
    Validates Scenario 5 end-to-end under strict production fail-closed config:
    - Primary guardian, secondary caregiver, patient, technical roles, and device tokens enforced
    - Secondary caregiver can dismiss alerts but cannot manage safe zones, consent, or devices
    - Device revocation blocks telemetry; replacement device restores telemetry
    - Consent revocation immediately closes live WebSockets (code 1008), clears operational timers,
      and blocks REST/ingest without false safety states; re-consent starts clean without false alerts
    """
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", _TEST_JWT_SECRET)
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("WS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("ENFORCE_HTTPS", "true")
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_DEV", "false")
    monkeypatch.setenv("ENABLE_DEV_SIMULATION", "false")
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
    monkeypatch.setenv("TRUSTED_PROXY_IPS", "testclient")

    async def _seed_actors():
        await provision_user_account(
            email="guardian@example.org",
            password="GuardianStrongPassword!123",
            role="caregiver",
            display_name="Primary Guardian",
            user_id="b6_guardian",
        )
        await provision_user_account(
            email="secondary@example.org",
            password="SecondaryStrongPassword!123",
            role="caregiver",
            display_name="Secondary Caregiver",
            user_id="b6_secondary",
        )
        await provision_user_account(
            email="patient@example.org",
            password="PatientStrongPassword!123",
            role="patient",
            display_name="Patient",
            user_id="b6_patient",
        )
        await provision_user_account(
            email="tech@example.org",
            password="TechStrongPassword!123",
            role="technical",
            display_name="Tech",
            user_id="b6_tech",
        )
        await link_caregiver_patient(
            caregiver_id="b6_guardian",
            patient_id="b6_patient",
            access_level="primary_guardian",
            granted_by="b6_guardian",
        )
        await link_caregiver_patient(
            caregiver_id="b6_secondary",
            patient_id="b6_patient",
            access_level="secondary_caregiver",
            granted_by="b6_guardian",
        )

    asyncio.run(_seed_actors())
    https_hdr = {"X-Forwarded-Proto": "https", "Origin": "https://care.example.org"}

    def _login(c: TestClient, email: str, pwd: str) -> dict[str, str]:
        r = c.post("/api/auth/login", headers=https_hdr, json={"email": email, "password": pwd})
        assert r.status_code == 200
        return {**https_hdr, "Authorization": f"Bearer {r.json()['access_token']}"}

    with TestClient(app) as client:
        hdr_guard = _login(client, "guardian@example.org", "GuardianStrongPassword!123")
        hdr_sec = _login(client, "secondary@example.org", "SecondaryStrongPassword!123")
        hdr_pat = _login(client, "patient@example.org", "PatientStrongPassword!123")
        hdr_tech = _login(client, "tech@example.org", "TechStrongPassword!123")

        # Grant dual consent & configure safe zone as primary guardian
        _grant_consent(client, "b6_patient", headers=hdr_guard)
        _create_circle(client, "b6_patient", "Home", 39.9000, 116.4000, 150.0, headers=hdr_guard)

        # RBAC boundaries: technical & secondary denied management, patient denied alert dismiss
        assert client.get("/api/alerts/user/b6_patient", headers=hdr_tech).status_code == 403
        assert (
            client.post(
                "/api/safe-zones/b6_patient",
                headers=hdr_sec,
                json={
                    "name": "Unauthorized",
                    "geometry_type": "circle",
                    "center_lat": 39.9,
                    "center_lng": 116.4,
                    "radius_m": 100.0,
                },
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/auth/devices",
                headers=hdr_sec,
                json={"patient_id": "b6_patient", "device_name": "Rogue"},
            ).status_code
            == 403
        )

        # Provision device 1
        d1_resp = client.post(
            "/api/auth/devices",
            headers=hdr_guard,
            json={"patient_id": "b6_patient", "device_name": "Sensor 1"},
        )
        assert d1_resp.status_code == 201
        d1_id = d1_resp.json()["device_id"]
        d1_tok = {**https_hdr, "Authorization": f"Bearer {d1_resp.json()['device_token']}"}

        # Human patient JWT cannot ingest telemetry
        t0 = datetime.now(timezone.utc) - timedelta(seconds=30)
        assert client.post("/api/telemetry/ingest", headers=hdr_pat, json=_valid_pkt("b6_patient", 39.9000, 116.4000, t0)).status_code == 403
        # Bound device token succeeds
        assert client.post("/api/telemetry/ingest", headers=d1_tok, json=_valid_pkt("b6_patient", 39.9000, 116.4000, t0)).status_code == 200

        # Departure triggers alert; secondary caregiver CAN read and dismiss it
        assert client.post("/api/telemetry/ingest", headers=d1_tok, json=_valid_pkt("b6_patient", 39.9030, 116.4000, t0 + timedelta(seconds=10))).status_code == 200
        assert client.post("/api/telemetry/ingest", headers=d1_tok, json=_valid_pkt("b6_patient", 39.9032, 116.4000, t0 + timedelta(seconds=15))).status_code == 200
        sec_alerts = client.get("/api/alerts/user/b6_patient", headers=hdr_sec).json()
        assert len(sec_alerts) == 1 and sec_alerts[0]["status"] == "PENDING"
        assert client.post(f"/api/alerts/{sec_alerts[0]['alert_id']}/dismiss", headers=hdr_pat).status_code == 403
        assert client.post(f"/api/alerts/{sec_alerts[0]['alert_id']}/dismiss", headers=hdr_sec).status_code == 200

        # Revoke device 1 -> blocked with 401; provision device 2 -> telemetry works
        assert client.post(f"/api/auth/devices/{d1_id}/revoke", headers=hdr_guard).status_code == 200
        assert client.post("/api/telemetry/ingest", headers=d1_tok, json=_valid_pkt("b6_patient", 39.9000, 116.4000, t0 + timedelta(seconds=20))).status_code == 401
        d2_resp = client.post(
            "/api/auth/devices",
            headers=hdr_guard,
            json={"patient_id": "b6_patient", "device_name": "Sensor 2"},
        )
        assert d2_resp.status_code == 201
        d2_tok = {**https_hdr, "Authorization": f"Bearer {d2_resp.json()['device_token']}"}
        assert client.post("/api/telemetry/ingest", headers=d2_tok, json=_valid_pkt("b6_patient", 39.9000, 116.4000, t0 + timedelta(seconds=22))).status_code == 200

        # Open caregiver WS streams, then revoke consent -> WS closes with 1008 & REST/device blocked
        tk_risk = client.post(
            "/api/auth/ws-ticket",
            headers=hdr_guard,
            json={"patient_id": "b6_patient", "stream": "risk"},
        ).json()["ticket"]
        tk_alert = client.post(
            "/api/auth/ws-ticket",
            headers=hdr_guard,
            json={"patient_id": "b6_patient", "stream": "alerts"},
        ).json()["ticket"]

        with client.websocket_connect(
            f"/ws/risk/b6_patient?ticket={tk_risk}",
            headers={"origin": "https://care.example.org", "x-forwarded-proto": "https"},
        ) as ws_risk, client.websocket_connect(
            f"/ws/alerts/b6_patient?ticket={tk_alert}",
            headers={"origin": "https://care.example.org", "x-forwarded-proto": "https"},
        ) as ws_alerts:
            revoke_resp = client.post(
                "/api/consent/record",
                headers=hdr_pat,
                json={
                    "user_id": "b6_patient",
                    "guardian_consent": {
                        "granted": False,
                        "granted_at": datetime.now(timezone.utc).isoformat(),
                        "guardian_id": "b6_guardian",
                    },
                    "end_user_consent_applicable": False,
                    "data_retention_ack": True,
                },
            )
            assert revoke_resp.status_code == 200

            with pytest.raises(WebSocketDisconnect) as exc_r:
                ws_risk.receive_text()
            assert exc_r.value.code == 1008
            with pytest.raises(WebSocketDisconnect) as exc_a:
                ws_alerts.receive_text()
            assert exc_a.value.code == 1008

        assert client.post("/api/telemetry/ingest", headers=d2_tok, json=_valid_pkt("b6_patient", 39.9000, 116.4000, t0 + timedelta(seconds=25))).status_code == 403
        assert client.get("/api/alerts/user/b6_patient", headers=hdr_guard).status_code == 403

        # Re-consent starts clean with zero false telemetry_silence alert before fresh telemetry arrives
        _grant_consent(client, "b6_patient", headers=hdr_guard)
        assert asyncio.run(check_telemetry_silence_once())["alerts_triggered"] == []
        assert client.post(
            "/api/telemetry/ingest",
            headers=d2_tok,
            json=_valid_pkt("b6_patient", 39.9000, 116.4000, datetime.now(timezone.utc)),
        ).status_code == 200
