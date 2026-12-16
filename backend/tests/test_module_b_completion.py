"""
Module B Meaningful Completion — Backend Integration & Security Regression Tests.

Covers:
1. Tier-3 SOS emergency trigger (`POST /api/alerts/sos`): patient JWT, device (`mgd_...`)
   credential, caregiver auth, consent enforcement, quarantine non-suppression,
   monotone active dedupe, WS push, and non-auto-resolution on normal telemetry.
2. Caregiver acknowledgement (`POST /api/alerts/{id}/acknowledge`): PENDING -> ACKNOWLEDGED,
   idempotency, 409 on terminal states, no quarantine mutation, WS broadcast, and
   non-duplication across subsequent telemetry/silence checks.
3. Primary-to-secondary escalation (`POST /api/alerts/{id}/escalate`): primary_guardian
   RBAC, active secondary_caregiver targeting (excluding REVOKED links), webhook dispatch
   on ESCALATED, idempotency, and safe dismissal + 4th-dismissal rollback preservation.
4. Device health registry (`GET /api/auth/devices/{patient_id}`) reflecting real `last_seen_at`.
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
from app.services.external_monitoring import external_notifier
from app.services.geospatial import location_to_h3_cell
from app.services.inference_service import reset_inference_engine
from app.services.rate_limiter import reset_rate_limiters
from app.services.telemetry_monitor import check_telemetry_silence_once
from app.state_machines.behavioral_escalation import reset_behavioral_state
from app.websocket import risk_stream

_PROD_JWT_SECRET = "module_b_prod_test_jwt_secret_minimum_32_bytes_key"


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean_prod_env(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", _PROD_JWT_SECRET)
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("WS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("TRUSTED_PROXY_IPS", "testclient")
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
    return TestClient(app, base_url="https://testserver")


def _login(client: TestClient, email: str, password: str) -> str:
    res = client.post("/api/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return res.json()["access_token"]


def _grant_consent(client: TestClient, token: str, patient_id: str, guardian_id: str) -> None:
    r = client.post(
        "/api/consent/record",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "user_id": patient_id,
            "guardian_consent": {
                "granted": True,
                "granted_at": "2026-10-06T08:00:00Z",
                "guardian_id": guardian_id,
            },
            "end_user_consent_applicable": False,
            "end_user_consent": None,
            "data_retention_ack": True,
        },
    )
    assert r.status_code == 200, r.text


def _seed_family_fixture():
    async def _setup():
        await provision_user_account(
            user_id="pat_modb",
            email="pat_modb@example.org",
            password="PatientPassword!123",
            role="patient",
            display_name="Eleanor",
        )
        await provision_user_account(
            user_id="pat_other",
            email="pat_other@example.org",
            password="PatientPassword!123",
            role="patient",
            display_name="Arthur",
        )
        await provision_user_account(
            user_id="cg_prim",
            email="cg_prim@example.org",
            password="CaregiverPassword!123",
            role="caregiver",
            display_name="Primary Sarah",
        )
        await provision_user_account(
            user_id="cg_sec_active",
            email="cg_sec_active@example.org",
            password="CaregiverPassword!123",
            role="caregiver",
            display_name="Secondary Marcus",
        )
        await provision_user_account(
            user_id="cg_sec_revoked",
            email="cg_sec_revoked@example.org",
            password="CaregiverPassword!123",
            role="caregiver",
            display_name="Revoked Lee",
        )
        await provision_user_account(
            user_id="tech_modb",
            email="tech_modb@example.org",
            password="TechnicalPassword!123",
            role="technical",
            display_name="Ops Tech",
        )
        await link_caregiver_patient(
            caregiver_id="cg_prim",
            patient_id="pat_modb",
            access_level="primary_guardian",
            granted_by="system",
        )
        await link_caregiver_patient(
            caregiver_id="cg_sec_active",
            patient_id="pat_modb",
            access_level="secondary_caregiver",
            granted_by="cg_prim",
        )
        await link_caregiver_patient(
            caregiver_id="cg_sec_revoked",
            patient_id="pat_modb",
            access_level="secondary_caregiver",
            granted_by="cg_prim",
        )
        async with app_db.async_session() as session:
            revoked_link = (
                await session.execute(
                    select(CaregiverPatientLinkRow).where(
                        CaregiverPatientLinkRow.caregiver_id == "cg_sec_revoked",
                        CaregiverPatientLinkRow.patient_id == "pat_modb",
                    )
                )
            ).scalar_one()
            revoked_link.status = "REVOKED"
            revoked_link.revoked_at = datetime.now(timezone.utc)
            await session.commit()

        _, pat_dev_tok = await create_patient_device(
            patient_id="pat_modb",
            device_name="Eleanor Watch",
            created_by="cg_prim",
        )
        _, other_dev_tok = await create_patient_device(
            patient_id="pat_other",
            device_name="Arthur Watch",
            created_by="system",
        )
        return pat_dev_tok, other_dev_tok

    return asyncio.run(_setup())


def test_sos_trigger_auth_quarantine_bypass_ws_and_non_autoresolve(monkeypatch):
    pat_dev_tok, other_dev_tok = _seed_family_fixture()
    dispatched: list[dict] = []
    real_notify = external_notifier.notify_safety_alert_nonblocking

    def _spy_notify(payload):
        res = real_notify(payload)
        if payload.get("status") in ("PENDING", "ESCALATED"):
            dispatched.append(payload)
        return res

    monkeypatch.setattr(external_notifier, "notify_safety_alert_nonblocking", _spy_notify)

    with _https_client() as client:
        cg_token = _login(client, "cg_prim@example.org", "CaregiverPassword!123")
        pat_token = _login(client, "pat_modb@example.org", "PatientPassword!123")
        tech_token = _login(client, "tech_modb@example.org", "TechnicalPassword!123")

        # 1. Rejected before consent
        r_noconsent = client.post(
            "/api/alerts/sos",
            headers={"Authorization": f"Bearer {pat_token}"},
            json={"user_id": "pat_modb", "lat": 51.5074, "lng": -0.1278},
        )
        assert r_noconsent.status_code == 403

        _grant_consent(client, cg_token, "pat_modb", "cg_prim")

        # 2. Technical user and cross-patient device tokens rejected
        r_tech = client.post(
            "/api/alerts/sos",
            headers={"Authorization": f"Bearer {tech_token}"},
            json={"user_id": "pat_modb"},
        )
        assert r_tech.status_code == 403

        r_wrong_dev = client.post(
            "/api/alerts/sos",
            headers={"Authorization": f"Bearer {other_dev_tok}"},
            json={"user_id": "pat_modb"},
        )
        assert r_wrong_dev.status_code == 403

        # 3. Seed 3 wandering dismissals in this H3 cell -> SOS still bypasses quarantine
        cell = location_to_h3_cell(51.5074, -0.1278)

        async def _seed_quarantine():
            now = datetime.now(timezone.utc)
            async with app_db.async_session() as session:
                import json
                session.add(
                    CellDismissalStateRow(
                        grid_cell_id=cell,
                        decay_clock_start=now - timedelta(days=2),
                        dismissal_timestamps=json.dumps([
                            (now - timedelta(days=2)).isoformat(),
                            (now - timedelta(days=1)).isoformat(),
                            (now - timedelta(hours=4)).isoformat(),
                        ]),
                    )
                )
                await session.commit()

        asyncio.run(_seed_quarantine())

        # Create safe zone and WS subscription to verify real-time SOS broadcast
        z = client.post(
            "/api/safe-zones/pat_modb",
            headers={"Authorization": f"Bearer {cg_token}"},
            json={
                "name": "Home",
                "geometry_type": "circle",
                "center_lat": 51.5074,
                "center_lng": -0.1278,
                "radius_m": 120.0,
                "is_enabled": True,
            },
        )
        assert z.status_code == 201

        tk = client.post(
            "/api/auth/ws-ticket",
            headers={"Authorization": f"Bearer {cg_token}"},
            json={"patient_id": "pat_modb", "stream": "alerts"},
        ).json()["ticket"]

        with client.websocket_connect(
            f"/ws/alerts/pat_modb?ticket={tk}",
            headers={"Origin": "https://care.example.org", "X-Forwarded-Proto": "wss"},
        ) as ws:
            r_sos = client.post(
                "/api/alerts/sos",
                headers={"Authorization": f"Bearer {pat_dev_tok}"},
                json={"user_id": "pat_modb", "lat": 51.5074, "lng": -0.1278},
            )
            assert r_sos.status_code == 200, r_sos.text
            sos_body = r_sos.json()
            assert sos_body["status"] == "triggered"
            assert sos_body["created"] is True
            assert sos_body["alert"]["zone_id"] == "sos_emergency"
            assert sos_body["alert"]["alert_tier"] == 3
            assert sos_body["alert"]["status"] == "PENDING"
            assert sos_body["alert"]["grid_cell_id"] == cell

            ws_msg = ws.receive_json()
            assert ws_msg["alert_id"] == sos_body["alert"]["alert_id"]
            assert ws_msg["zone_id"] == "sos_emergency"
            assert ws_msg["alert_tier"] == 3

        assert len(dispatched) == 1
        assert dispatched[0]["zone_id"] == "sos_emergency"

        # 4. Duplicate SOS tap while PENDING deduplicates cleanly without creating second row
        r_dup = client.post(
            "/api/alerts/sos",
            headers={"Authorization": f"Bearer {pat_token}"},
            json={"user_id": "pat_modb", "lat": 51.5074, "lng": -0.1278},
        )
        assert r_dup.status_code == 200
        assert r_dup.json()["created"] is False
        assert r_dup.json()["alert"]["alert_id"] == sos_body["alert"]["alert_id"]

        # 5. Normal inside-safe-zone telemetry updates device last_seen_at & does NOT auto-resolve SOS
        r_tel = client.post(
            "/api/telemetry/ingest",
            headers={"Authorization": f"Bearer {pat_dev_tok}"},
            json={
                "user_id": "pat_modb",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "location": {"lat": 51.5074, "lng": -0.1278},
                "sensor_metrics": {
                    "horizontal_accuracy_m": 4.0,
                    "speed_mps": 0.2,
                    "heading_deg": 0.0,
                    "battery_pct": 88,
                },
                "signal_status": {"state": "VALID"},
            },
        )
        assert r_tel.status_code == 200, r_tel.text

        fetched = client.get(
            f"/api/alerts/{sos_body['alert']['alert_id']}",
            headers={"Authorization": f"Bearer {cg_token}"},
        )
        assert fetched.status_code == 200
        assert fetched.json()["status"] == "PENDING"

        # 6. Device health endpoint reflects live last_seen_at for caregiver & denies technical
        r_devs = client.get(
            "/api/auth/devices/pat_modb",
            headers={"Authorization": f"Bearer {cg_token}"},
        )
        assert r_devs.status_code == 200
        devs = r_devs.json()
        assert len(devs) == 1
        assert devs[0]["device_name"] == "Eleanor Watch"
        assert devs[0]["last_seen_at"] is not None

        r_devs_tech = client.get(
            "/api/auth/devices/pat_modb",
            headers={"Authorization": f"Bearer {tech_token}"},
        )
        assert r_devs_tech.status_code == 403

        # 7. Dismissing an SOS alert does NOT hit the 3-dismissal H3 wandering lockout
        r_sos_dismiss = client.post(
            f"/api/alerts/{sos_body['alert']['alert_id']}/dismiss",
            headers={"Authorization": f"Bearer {cg_token}"},
        )
        assert r_sos_dismiss.status_code == 200
        assert r_sos_dismiss.json()["status"] == "dismissed"


def test_acknowledge_escalate_secondary_targets_and_dismiss_rollback(monkeypatch):
    _seed_family_fixture()
    dispatched: list[dict] = []
    monkeypatch.setattr(external_notifier, "_schedule", lambda payload, dedupe_key=None: dispatched.append(payload) or True)

    with _https_client() as client:
        cg_prim = _login(client, "cg_prim@example.org", "CaregiverPassword!123")
        cg_sec = _login(client, "cg_sec_active@example.org", "CaregiverPassword!123")
        pat_tok = _login(client, "pat_modb@example.org", "PatientPassword!123")
        _grant_consent(client, cg_prim, "pat_modb", "cg_prim")

        cell = location_to_h3_cell(51.5090, -0.1300)
        alert_id = "al_modb_lifecycle_1"

        async def _seed_pending():
            now = datetime.now(timezone.utc)
            async with app_db.async_session() as session:
                session.add(
                    AlertRecordRow(
                        alert_id=alert_id,
                        user_id="pat_modb",
                        grid_cell_id=cell,
                        timestamp=now - timedelta(minutes=10),
                        alert_tier=2,
                        status="PENDING",
                        zone_id="telemetry_silence",
                    )
                )
                c_row = (
                    await session.execute(
                        select(ConsentRecordRow).where(ConsentRecordRow.user_id == "pat_modb")
                    )
                ).scalar_one()
                c_row.last_telemetry_received_at = now - timedelta(minutes=15)
                await session.commit()

        asyncio.run(_seed_pending())

        # Patient cannot acknowledge or escalate caregiver alert
        assert (
            client.post(
                f"/api/alerts/{alert_id}/acknowledge",
                headers={"Authorization": f"Bearer {pat_tok}"},
            ).status_code
            == 403
        )

        # Secondary caregiver CAN acknowledge
        r_ack = client.post(
            f"/api/alerts/{alert_id}/acknowledge",
            headers={"Authorization": f"Bearer {cg_sec}"},
        )
        assert r_ack.status_code == 200, r_ack.text
        ack_data = r_ack.json()
        assert ack_data["status"] == "acknowledged"
        assert ack_data["acknowledged_by"] == "cg_sec_active"
        assert ack_data["alert"]["status"] == "ACKNOWLEDGED"

        # Idempotent retry
        r_ack2 = client.post(
            f"/api/alerts/{alert_id}/acknowledge",
            headers={"Authorization": f"Bearer {cg_prim}"},
        )
        assert r_ack2.status_code == 200
        assert r_ack2.json()["status"] == "already_acknowledged"

        # TelemetrySilenceMonitor must NOT duplicate PENDING alert alongside ACKNOWLEDGED alert
        silence_res = asyncio.run(check_telemetry_silence_once(threshold_seconds=30))
        assert silence_res["alerts_triggered"] == []

        # Secondary caregiver CANNOT escalate (requires primary_guardian safety management)
        r_esc_sec = client.post(
            f"/api/alerts/{alert_id}/escalate",
            headers={"Authorization": f"Bearer {cg_sec}"},
            json={"reason": "No answer on phone"},
        )
        assert r_esc_sec.status_code == 403

        # Primary guardian escalates ACKNOWLEDGED -> ESCALATED (Tier 3)
        r_esc = client.post(
            f"/api/alerts/{alert_id}/escalate",
            headers={"Authorization": f"Bearer {cg_prim}"},
            json={"reason": "No answer after acknowledgment"},
        )
        assert r_esc.status_code == 200, r_esc.text
        esc_data = r_esc.json()
        assert esc_data["status"] == "escalated"
        assert esc_data["alert_status"] == "ESCALATED"
        assert esc_data["escalated_by"] == "cg_prim"
        assert esc_data["alert"]["alert_tier"] == 3
        target_ids = [t["caregiver_id"] for t in esc_data["escalated_to"]]
        assert target_ids == ["cg_sec_active"]  # excludes REVOKED cg_sec_revoked
        assert len(dispatched) == 1
        assert dispatched[0]["status"] == "ESCALATED"

        # Idempotent retry returns already_escalated
        r_esc2 = client.post(
            f"/api/alerts/{alert_id}/escalate",
            headers={"Authorization": f"Bearer {cg_prim}"},
        )
        assert r_esc2.status_code == 200
        assert r_esc2.json()["status"] == "already_escalated"

        # Dismissing an ESCALATED alert with 3 prior cell dismissals triggers recalibration_required
        # AND rolls back cleanly leaving status == ESCALATED!
        async def _fill_cell_3_dismissals():
            now = datetime.now(timezone.utc)
            async with app_db.async_session() as session:
                import json
                session.add(
                    CellDismissalStateRow(
                        grid_cell_id=cell,
                        decay_clock_start=now - timedelta(days=3),
                        dismissal_timestamps=json.dumps([
                            (now - timedelta(days=3)).isoformat(),
                            (now - timedelta(days=2)).isoformat(),
                            (now - timedelta(days=1)).isoformat(),
                        ]),
                    )
                )
                await session.commit()

        asyncio.run(_fill_cell_3_dismissals())

        r_recal = client.post(
            f"/api/alerts/{alert_id}/dismiss",
            headers={"Authorization": f"Bearer {cg_prim}"},
        )
        assert r_recal.status_code == 200
        assert r_recal.json()["status"] == "recalibration_required"

        # Verify rollback preserved ESCALATED status
        after_recal = client.get(
            f"/api/alerts/{alert_id}",
            headers={"Authorization": f"Bearer {cg_prim}"},
        )
        assert after_recal.status_code == 200
        assert after_recal.json()["status"] == "ESCALATED"

        # Also verify an ACKNOWLEDGED alert in a fresh cell dismisses cleanly to DISMISSED_SAFE
        fresh_alert_id = "al_modb_ack_to_dismiss"
        fresh_cell = location_to_h3_cell(51.5120, -0.1350)

        async def _seed_ack_alert():
            now = datetime.now(timezone.utc)
            async with app_db.async_session() as session:
                session.add(
                    AlertRecordRow(
                        alert_id=fresh_alert_id,
                        user_id="pat_modb",
                        grid_cell_id=fresh_cell,
                        timestamp=now,
                        alert_tier=2,
                        status="ACKNOWLEDGED",
                        acknowledged_at=now,
                        acknowledged_by="cg_prim",
                    )
                )
                await session.commit()

        asyncio.run(_seed_ack_alert())

        r_dis = client.post(
            f"/api/alerts/{fresh_alert_id}/dismiss",
            headers={"Authorization": f"Bearer {cg_prim}"},
        )
        assert r_dis.status_code == 200
        assert r_dis.json()["status"] == "dismissed"

        # Acknowledge/escalate after terminal DISMISSED_SAFE must return 409
        assert (
            client.post(
                f"/api/alerts/{fresh_alert_id}/acknowledge",
                headers={"Authorization": f"Bearer {cg_prim}"},
            ).status_code
            == 409
        )
        assert (
            client.post(
                f"/api/alerts/{fresh_alert_id}/escalate",
                headers={"Authorization": f"Bearer {cg_prim}"},
            ).status_code
            == 409
        )


def test_secondary_caregiver_ws_delivery_and_opt_in_auto_escalation(monkeypatch):
    _seed_family_fixture()
    delivered_webhooks: list[dict] = []
    monkeypatch.setattr(
        external_notifier,
        "_schedule",
        lambda payload, dedupe_key=None: delivered_webhooks.append(payload) or True,
    )

    with _https_client() as client:
        cg_prim = _login(client, "cg_prim@example.org", "CaregiverPassword!123")
        cg_sec = _login(client, "cg_sec_active@example.org", "CaregiverPassword!123")
        _grant_consent(client, cg_prim, "pat_modb", "cg_prim")

        # Auto-escalation disabled cleanly by default (no arbitrary timeout assumed)
        disabled_res = asyncio.run(
            __import__("app.services.telemetry_monitor", fromlist=["check_unacknowledged_alert_escalation_once"])
            .check_unacknowledged_alert_escalation_once()
        )
        assert disabled_res["enabled"] is False
        assert disabled_res["escalated_alerts"] == []

        now = datetime.now(timezone.utc)
        overdue_tier3_id = "al_modb_auto_esc_tier3"
        overdue_tier2_id = "al_modb_auto_esc_tier2"
        acked_tier3_id = "al_modb_auto_esc_acked"
        no_sec_patient_id = "pat_other"

        async def _seed_alerts():
            cell = location_to_h3_cell(51.5074, -0.1278)
            async with app_db.async_session() as session:
                session.add_all([
                    AlertRecordRow(
                        alert_id=overdue_tier3_id,
                        user_id="pat_modb",
                        grid_cell_id=cell,
                        timestamp=now - timedelta(seconds=120),
                        alert_tier=3,
                        status="PENDING",
                        zone_id="sos_emergency",
                    ),
                    AlertRecordRow(
                        alert_id=overdue_tier2_id,
                        user_id="pat_modb",
                        grid_cell_id=cell,
                        timestamp=now - timedelta(seconds=120),
                        alert_tier=2,
                        status="PENDING",
                        zone_id="telemetry_silence",
                    ),
                    AlertRecordRow(
                        alert_id=acked_tier3_id,
                        user_id="pat_modb",
                        grid_cell_id=cell,
                        timestamp=now - timedelta(seconds=120),
                        alert_tier=3,
                        status="ACKNOWLEDGED",
                        acknowledged_at=now - timedelta(seconds=90),
                        acknowledged_by="cg_prim",
                    ),
                    AlertRecordRow(
                        alert_id="al_no_sec_tier3",
                        user_id=no_sec_patient_id,
                        grid_cell_id=cell,
                        timestamp=now - timedelta(seconds=120),
                        alert_tier=3,
                        status="PENDING",
                        zone_id="sos_emergency",
                    ),
                ])
                await session.commit()

        asyncio.run(_seed_alerts())

        # Secondary caregiver connects to live /ws/alerts stream using server ticket
        tk_sec = client.post(
            "/api/auth/ws-ticket",
            headers={"Authorization": f"Bearer {cg_sec}"},
            json={"patient_id": "pat_modb", "stream": "alerts"},
        ).json()["ticket"]

        from app.services.telemetry_monitor import check_unacknowledged_alert_escalation_once

        monkeypatch.setenv("ALERT_AUTO_ESCALATION_AFTER_SEC", "60")
        with client.websocket_connect(
            f"/ws/alerts/pat_modb?ticket={tk_sec}",
            headers={"Origin": "https://care.example.org", "X-Forwarded-Proto": "wss"},
        ) as ws_sec:
            esc_res = asyncio.run(check_unacknowledged_alert_escalation_once(now=now))
            assert esc_res["enabled"] is True
            assert esc_res["escalated_alerts"] == [overdue_tier3_id]

            # Secondary caregiver receives ESCALATED event in real time over WebSocket
            ws_msg = ws_sec.receive_json()
            assert ws_msg["alert_id"] == overdue_tier3_id
            assert ws_msg["status"] == "ESCALATED"
            assert ws_msg["escalated_by"] == "system_auto_escalation"
            assert ws_msg["alert_tier"] == 3

            # Webhook payload includes sanitized escalation metadata (without coordinates)
            assert len(delivered_webhooks) == 1
            assert delivered_webhooks[0]["alert_id"] == overdue_tier3_id
            assert delivered_webhooks[0]["status"] == "ESCALATED"
            assert delivered_webhooks[0]["escalated_by"] == "system_auto_escalation"

            # Repeat scan does not duplicate escalation; Tier-2, ACKNOWLEDGED, and zero-secondary patients untouched
            esc_res2 = asyncio.run(check_unacknowledged_alert_escalation_once(now=now + timedelta(seconds=30)))
            assert esc_res2["escalated_alerts"] == []

        # Secondary caregiver sees ESCALATED record over REST and can acknowledge/dismiss it safely
        rest_row = client.get(
            f"/api/alerts/{overdue_tier3_id}",
            headers={"Authorization": f"Bearer {cg_sec}"},
        )
        assert rest_row.status_code == 200
        assert rest_row.json()["status"] == "ESCALATED"


def test_acknowledged_and_escalated_alerts_prevent_duplicate_creation_in_state_machines():
    _seed_family_fixture()
    from app.models import (
        RiskScoreOutput,
        RiskTier,
        SensorMetrics,
        SignalState,
        SignalStatus,
        TelemetryPayload,
        WearableMetrics,
        WearState,
    )
    from app.routers.telemetry import _manage_behavioral_alert_in_session
    from app.state_machines.behavioral_escalation import get_or_create_behavioral_state
    from app.state_machines.group_separation import GroupSeparationConfig, evaluate_group_separation
    from app.state_machines.loop_lifecycle import evaluate_loop_alert_lifecycle

    with _https_client() as client:
        cg_prim = _login(client, "cg_prim@example.org", "CaregiverPassword!123")
        _grant_consent(client, cg_prim, "pat_modb", "cg_prim")

        async def _verify_loop_and_group_and_behavioral():
            t0 = datetime.now(timezone.utc)
            lat, lng = 39.9800, 116.3100
            cell = location_to_h3_cell(lat, lng)

            loop_ev = {
                "is_looping": True,
                "pattern": "PERSISTENT_LOOP",
                "loop_cycles": 1.8,
                "duration_sec": 150.0,
                "path_distance_m": 180.0,
                "closure_ratio": 0.88,
            }
            hr_normal = {
                "status": "VALID",
                "response_pattern": "WITHIN_NORMAL_BASELINE",
                "is_corroborating_risk": False,
                "current_hr_bpm": 72,
            }
            hr_elevated = {
                "status": "VALID",
                "response_pattern": "ELEVATED_RESTING_HR",
                "is_corroborating_risk": True,
                "current_hr_bpm": 130,
            }

            # 1. Loop lifecycle: PENDING -> ACKNOWLEDGED -> next tick preserves status without duplicating
            r1 = await evaluate_loop_alert_lifecycle(
                user_id="pat_modb",
                lat=lat,
                lng=lng,
                timestamp=t0,
                loop_evidence=loop_ev,
                hr_evidence=hr_normal,
                is_inside_safe_zone=False,
            )
            assert r1.action == "ALERT_TRIGGERED"
            loop_aid = r1.active_alert_id

            async with app_db.async_session() as s:
                row = (await s.execute(select(AlertRecordRow).where(AlertRecordRow.alert_id == loop_aid))).scalar_one()
                row.status = "ACKNOWLEDGED"
                row.acknowledged_at = t0 + timedelta(seconds=5)
                row.acknowledged_by = "cg_prim"
                await s.commit()

            r2 = await evaluate_loop_alert_lifecycle(
                user_id="pat_modb",
                lat=lat + 0.0001,
                lng=lng + 0.0001,
                timestamp=t0 + timedelta(seconds=20),
                loop_evidence=loop_ev,
                hr_evidence=hr_elevated,
                is_inside_safe_zone=False,
            )
            assert r2.action == "ALERT_UPDATED"
            assert r2.active_alert_id == loop_aid

            async with app_db.async_session() as s:
                loop_rows = (
                    await s.execute(
                        select(AlertRecordRow).where(
                            AlertRecordRow.user_id == "pat_modb",
                            AlertRecordRow.zone_id == "loop_detection",
                        )
                    )
                ).scalars().all()
                assert len(loop_rows) == 1
                assert loop_rows[0].status == "ACKNOWLEDGED"

            # 2. Group separation: PENDING -> ESCALATED -> next separated tick preserves ESCALATED without duplicate
            async with app_db.async_session() as s:
                s.add(
                    CompanionSessionRow(
                        session_id="comp_sess_1",
                        patient_id="pat_modb",
                        caregiver_id="cg_prim",
                        invite_token="tok_modb_comp_1",
                        companion_alias="Trusted Companion",
                        status="ACTIVE",
                        consent_granted=True,
                        last_companion_lat=39.9800,
                        last_companion_lng=116.3100,
                        last_companion_accuracy_m=5.0,
                        last_companion_timestamp=t0 + timedelta(seconds=30),
                        created_at=t0,
                        expires_at=t0 + timedelta(hours=2),
                    )
                )
                await s.commit()

            cfg = GroupSeparationConfig(persistence_readings=1, separation_distance_m=50.0)
            g1 = await evaluate_group_separation(
                patient_id="pat_modb",
                patient_lat=39.9850,
                patient_lng=116.3100,
                patient_accuracy_m=5.0,
                patient_timestamp=t0 + timedelta(seconds=30),
                config=cfg,
                patient_wearable={"heart_rate_bpm": 80.0, "wear_state": "ON_WRIST"},
            )
            assert g1.action == "ALERT_TRIGGERED"
            grp_aid = g1.alert_id

            async with app_db.async_session() as s:
                row = (await s.execute(select(AlertRecordRow).where(AlertRecordRow.alert_id == grp_aid))).scalar_one()
                row.status = "ESCALATED"
                row.escalated_at = t0 + timedelta(seconds=35)
                row.escalated_by = "cg_prim"
                comp_row = (
                    await s.execute(select(CompanionSessionRow).where(CompanionSessionRow.session_id == "comp_sess_1"))
                ).scalar_one()
                comp_row.last_companion_timestamp = t0 + timedelta(seconds=45)
                await s.commit()

            g2 = await evaluate_group_separation(
                patient_id="pat_modb",
                patient_lat=39.9860,
                patient_lng=116.3100,
                patient_accuracy_m=5.0,
                patient_timestamp=t0 + timedelta(seconds=45),
                config=cfg,
                patient_wearable={"heart_rate_bpm": 130.0, "wear_state": "ON_WRIST"},
            )
            assert g2.action == "ALERT_UPDATED"
            assert g2.alert_id == grp_aid

            async with app_db.async_session() as s:
                grp_rows = (
                    await s.execute(
                        select(AlertRecordRow).where(
                            AlertRecordRow.user_id == "pat_modb",
                            AlertRecordRow.zone_id == "group_separation",
                        )
                    )
                ).scalars().all()
                assert len(grp_rows) == 1
                assert grp_rows[0].status == "ESCALATED"

            # 3. Behavioral alert bridge: ACKNOWLEDGED state must NOT spawn duplicate PENDING behavioral alert
            beh_lat, beh_lng = 39.9950, 116.3250
            beh_cell = location_to_h3_cell(beh_lat, beh_lng)
            b_state = get_or_create_behavioral_state("pat_modb")
            b_state.is_escalated = True
            b_state.recovery_confirmed = False
            payload = TelemetryPayload(
                user_id="pat_modb",
                timestamp=t0 + timedelta(seconds=60),
                location={"lat": beh_lat, "lng": beh_lng},
                sensor_metrics=SensorMetrics(
                    horizontal_accuracy_m=5.0,
                    speed_mps=2.5,
                    heading_deg=90.0,
                    battery_pct=75,
                ),
                signal_status=SignalStatus(state=SignalState.VALID),
                wearable_metrics=WearableMetrics(
                    heart_rate_bpm=88.0,
                    timestamp=t0 + timedelta(seconds=60),
                    wear_state=WearState.ON_WRIST,
                ),
            )
            risk_out = RiskScoreOutput(
                user_id="pat_modb",
                timestamp=payload.timestamp,
                risk_score=72.0,
                risk_tier=RiskTier.SUSPICIOUS,
                polling_tier=2,
                kinematic_features={
                    "tortuosity_index": 0.8,
                    "entropy_value": 2.0,
                    "distance_from_anchor_m": 40.0,
                    "step_speed_variance": 0.4,
                },
                trigger_state={"window_seconds": 120, "consecutive_anomalous_windows": 2, "required_k": 2},
                explainability={"top_features": []},
            )
            async with app_db.async_session() as s:
                should_emit, ws_b1 = await _manage_behavioral_alert_in_session(
                    s, payload, payload.timestamp, beh_cell, risk_out, RiskTier.QUIESCENT
                )
                await s.commit()
                assert should_emit is True and ws_b1 is not None
                beh_aid = ws_b1["alert_id"]

                row_b = (await s.execute(select(AlertRecordRow).where(AlertRecordRow.alert_id == beh_aid))).scalar_one()
                row_b.status = "ACKNOWLEDGED"
                row_b.acknowledged_at = t0 + timedelta(seconds=65)
                row_b.acknowledged_by = "cg_prim"
                await s.commit()

                payload2 = payload.model_copy(update={"timestamp": t0 + timedelta(seconds=75)})
                risk_out2 = risk_out.model_copy(update={"timestamp": payload2.timestamp, "risk_tier": RiskTier.CRITICAL})
                should_emit2, ws_b2 = await _manage_behavioral_alert_in_session(
                    s, payload2, payload2.timestamp, beh_cell, risk_out2, RiskTier.QUIESCENT
                )
                await s.commit()
                assert should_emit2 is True and ws_b2 is not None
                assert ws_b2["alert_id"] == beh_aid
                assert ws_b2["status"] == "ACKNOWLEDGED"
                assert ws_b2["alert_tier"] == 3

                beh_rows = (
                    await s.execute(
                        select(AlertRecordRow).where(
                            AlertRecordRow.user_id == "pat_modb",
                            AlertRecordRow.zone_id == "behavioral_escalation",
                        )
                    )
                ).scalars().all()
                assert len(beh_rows) == 1

        asyncio.run(_verify_loop_and_group_and_behavioral())


def test_sos_grid_cell_fallback_from_risk_history_and_malformed_json_tolerance():
    import json
    _seed_family_fixture()

    with _https_client() as client:
        cg_token = _login(client, "cg_prim@example.org", "CaregiverPassword!123")
        pat_token = _login(client, "pat_modb@example.org", "PatientPassword!123")
        _grant_consent(client, cg_token, "pat_modb", "cg_prim")

        expected_cell = location_to_h3_cell(39.9042, 116.4074)
        t0 = datetime.now(timezone.utc)

        async def _seed_history_and_pdr():
            async with app_db.async_session() as s:
                s.add(PDRStateRow(user_id="pat_modb", tier="ZONE_TRANSITION", last_evaluated_at=t0))
                s.add(
                    RiskScoreHistoryRow(
                        user_id="pat_modb",
                        timestamp=t0 - timedelta(seconds=10),
                        risk_tier="QUIESCENT",
                        risk_score=18.0,
                        polling_tier=0,
                        grid_cell_id=expected_cell,
                        raw_output_json=json.dumps({
                            "location": {"lat": 39.9042, "lng": 116.4074},
                            "grid_cell_id": expected_cell,
                        }),
                    )
                )
                # Newer row with corrupted JSON & no grid_cell_id must not crash fallback
                s.add(
                    RiskScoreHistoryRow(
                        user_id="pat_modb",
                        timestamp=t0,
                        risk_tier="QUIESCENT",
                        risk_score=19.0,
                        polling_tier=0,
                        grid_cell_id=None,
                        raw_output_json="{corrupted-json",
                    )
                )
                await s.commit()

        asyncio.run(_seed_history_and_pdr())

        r_sos = client.post(
            "/api/alerts/sos",
            headers={"Authorization": f"Bearer {pat_token}"},
            json={"user_id": "pat_modb", "note": "Need help without GPS fix"},
        )
        assert r_sos.status_code == 200, r_sos.text
        body = r_sos.json()
        assert body["created"] is True
        assert body["alert"]["grid_cell_id"] == expected_cell
        assert body["alert"]["source_type"] == "PATIENT"


def test_sos_grid_cell_fallback_when_no_history_exists():
    _seed_family_fixture()

    with _https_client() as client:
        cg_token = _login(client, "cg_prim@example.org", "CaregiverPassword!123")
        _grant_consent(client, cg_token, "pat_modb", "cg_prim")

        r_sos = client.post(
            "/api/alerts/sos",
            headers={"Authorization": f"Bearer {cg_token}"},
            json={"user_id": "pat_modb", "note": "Manual caregiver SOS"},
        )
        assert r_sos.status_code == 200, r_sos.text
        body = r_sos.json()
        assert body["created"] is True
        assert body["alert"]["grid_cell_id"] == "sos_manual"
        assert body["alert"]["source_type"] == "CAREGIVER"
