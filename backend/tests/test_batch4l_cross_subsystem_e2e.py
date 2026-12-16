"""
Batch 4L — Cross-Subsystem End-to-End Integrity Tests.

Exercises the integrated pipeline end-to-end across:
Telemetry ingestion -> validation/ordering -> staged ML inference & ordered recovery ->
risk evaluation -> behavioral escalation -> geofence / group separation / PDR / loop state ->
alert lifecycle -> SQLite persistence -> REST & WebSocket delivery.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from unittest.mock import patch

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

import app.db as app_db
from app.db import (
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
    dispose_engine,
    init_db,
)
from app.main import app
from app.routers import telemetry as telemetry_router
from app.services import inference_service, safe_zone_service
from app.services.inference_service import (
    get_inference_engine,
    reset_inference_engine,
)
from app.state_machines.behavioral_escalation import reset_behavioral_state
from ml.src.decision import EvaluationStatus


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    monkeypatch.setenv("ENABLE_ML_INFERENCE_ENGINE", "true")
    monkeypatch.setenv("ENABLE_BEHAVIORAL_RISK_ESCALATION", "true")
    reset_inference_engine()
    reset_behavioral_state()
    telemetry_router._loop_stream_locks.clear()

    async def _clean():
        async with app_db.async_session() as session:
            await session.execute(delete(AlertRecordRow))
            await session.execute(delete(CellDismissalStateRow))
            await session.execute(delete(CompanionSessionRow))
            await session.execute(delete(ConsentRecordRow))
            await session.execute(delete(GeofenceStateRow))
            await session.execute(delete(GroupSeparationStateRow))
            await session.execute(delete(LoopStateRow))
            await session.execute(delete(PDRStateRow))
            await session.execute(delete(RiskScoreHistoryRow))
            await session.execute(delete(SafeZoneRow))
            await session.execute(delete(WearableReadingRow))
            await session.commit()

    asyncio.run(_clean())
    yield
    reset_inference_engine()
    reset_behavioral_state()
    telemetry_router._loop_stream_locks.clear()


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _grant_consent(client: TestClient, user_id: str) -> None:
    resp = client.post(
        "/api/consent/record",
        json={
            "user_id": user_id,
            "guardian_consent": {
                "granted": True,
                "granted_at": "2026-10-20T09:00:00Z",
                "guardian_id": "cg-batch4l",
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    )
    assert resp.status_code in (200, 201), resp.text


def _create_circle_zone(
    client: TestClient,
    user_id: str,
    *,
    name: str = "Home Sanctuary",
    lat: float = 37.7749,
    lng: float = -122.4194,
    radius_m: float = 150.0,
) -> dict:
    resp = client.post(
        f"/api/safe-zones/{user_id}",
        json={
            "name": name,
            "geometry_type": "circle",
            "center_lat": lat,
            "center_lng": lng,
            "radius_m": radius_m,
            "is_enabled": True,
        },
    )
    assert resp.status_code in (200, 201), resp.text
    return resp.json()


def _make_payload(
    user_id: str,
    ts: datetime,
    *,
    lat: float = 37.7749,
    lng: float = -122.4194,
    speed_mps: float = 0.8,
    heading_deg: float = 90.0,
    accuracy_m: float = 6.0,
    battery_pct: int = 88,
    signal_state: str = "VALID",
    imu_net_displacement_m: float | None = None,
    hr_bpm: int | None = 72,
    wear_state: str = "ON_WRIST",
    hr_ts: datetime | None = None,
) -> dict:
    body: dict = {
        "user_id": user_id,
        "timestamp": ts.isoformat(),
        "location": {"lat": lat, "lng": lng, "altitude_m": 45.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": accuracy_m,
            "speed_mps": speed_mps,
            "heading_deg": heading_deg,
            "battery_pct": battery_pct,
        },
        "signal_status": {"state": signal_state},
    }
    if imu_net_displacement_m is not None:
        body["imu_metrics"] = {
            "step_count_since_last_gps": 12,
            "net_displacement_m": imu_net_displacement_m,
            "pdr_tier_state": "INDOOR_PACING",
        }
    if hr_bpm is not None:
        body["wearable_metrics"] = {
            "heart_rate_bpm": hr_bpm,
            "wear_state": wear_state,
            "timestamp": (hr_ts or ts).isoformat(),
            "sensor_status": "NOMINAL",
        }
    return body


# =====================================================================
# Scenario 1 & 2 & 3: Normal Progression, Stale/Duplicate, Out-of-Order
# =====================================================================


def test_scenario_1_2_3_normal_stale_duplicate_and_ooo_cross_subsystem(client: TestClient):
    uid = "patient-4l-s123"
    _grant_consent(client, uid)
    _create_circle_zone(client, uid, lat=37.7749, lng=-122.4194, radius_m=200.0)

    t0 = datetime.now(timezone.utc) - timedelta(seconds=20)
    t1 = t0 + timedelta(seconds=5)
    t2 = t1 + timedelta(seconds=5)

    with client.websocket_connect(f"/ws/risk/{uid}") as ws_risk:
        r0 = client.post("/api/telemetry/ingest", json=_make_payload(uid, t0, hr_bpm=71))
        r1 = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, t1, lat=37.7750, lng=-122.4193, hr_bpm=73),
        )
        r2 = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, t2, lat=37.7751, lng=-122.4192, hr_bpm=75),
        )
        assert r0.status_code == 200
        assert r1.status_code == 200
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["ml_evaluation"]["safe_area_state"] == "INSIDE_SAFE_AREA"
        assert d2["risk_tier"] in ("QUIESCENT", "NORMAL_TRANSIT")

        ws0 = ws_risk.receive_json()
        ws1 = ws_risk.receive_json()
        ws2 = ws_risk.receive_json()
        assert ws2["timestamp"] == d2["timestamp"]
        assert ws2["risk_score"] == d2["risk_score"]

        # Scenario 2: Replay exact duplicate t2 and stale older t0
        dup_resp = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, t2, speed_mps=4.5, hr_bpm=140),
        )
        stale_resp = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, t0, speed_mps=4.5, hr_bpm=145),
        )
        assert dup_resp.status_code == 200
        assert stale_resp.status_code == 200
        assert dup_resp.json()["risk_score"] == d2["risk_score"]
        assert dup_resp.json()["wearable_metrics"]["heart_rate_bpm"] == 75

        # Duplicate / stale must NOT insert extra DB rows or mutate wearable latest
        hist = client.get(f"/api/risk-history/{uid}?limit=10").json()
        assert len(hist) == 3
        assert hist[-1]["wearable_metrics"]["heart_rate_bpm"] == 75

        latest_w = client.get(f"/api/wearable/{uid}/latest").json()
        assert latest_w["status"] == "SUCCESS"
        assert latest_w["reading"]["heart_rate_bpm"] == 75

        # Scenario 3: Cross-stream DEGRADED_SIGNAL advances PDR stream without rewinding VALID stream,
        # and an older DEGRADED_SIGNAL timestamp is ignored by PDR and telemetry watermark.
        td2 = t2 + timedelta(seconds=2)
        td1_old = t1
        deg_new = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(
                uid,
                td2,
                signal_state="DEGRADED_SIGNAL",
                imu_net_displacement_m=30.0,
                hr_bpm=None,
            ),
        )
        assert deg_new.status_code == 200
        ws_deg = ws_risk.receive_json()
        assert ws_deg["pdr_tier"] == "ZONE_TRANSITION"

        deg_ooo = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(
                uid,
                td1_old,
                signal_state="DEGRADED_SIGNAL",
                imu_net_displacement_m=0.0,
                hr_bpm=None,
            ),
        )
        assert deg_ooo.status_code == 200
        hist_after_ooo = client.get(f"/api/risk-history/{uid}?limit=10").json()
        assert len(hist_after_ooo) == 4  # 3 VALID + 1 DEGRADED_SIGNAL; OOO rejected cleanly

    alerts = client.get(f"/api/alerts/user/{uid}").json()
    assert alerts == []


# =====================================================================
# Scenario 4 & 5: Behavioral Escalation/Recovery/Dismissal & Degraded ML
# =====================================================================


def test_scenario_4_5_behavioral_escalation_dismissal_recovery_and_degraded_ml(client: TestClient):
    uid = "patient-4l-s45"
    _grant_consent(client, uid)
    base_ts = datetime.now(timezone.utc) - timedelta(seconds=120)

    sequence = [
        # w1 pacing + physiological arousal -> immediate SUSPICIOUS behavioral alert
        {
            "engine_status": "ACTIVE",
            "evidence_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "window_id": "w1",
            "source_window_id": "w1",
            "behavioral_indicator": "PACING",
            "behavioral_confidence": 0.91,
            "safe_area_state": "OUTSIDE_SAFE_AREA",
            "is_carried_forward": False,
            "is_fresh_evaluation": True,
            "heart_rate_evidence": {"is_corroborating_risk": True, "current_hr_bpm": 122, "z_score": 2.9},
        },
        # intermediate CARRIED_FORWARD point should sustain escalation, NOT resolve or overcount
        {
            "engine_status": "ACTIVE",
            "evidence_status": EvaluationStatus.CARRIED_FORWARD.value,
            "evaluation_status": EvaluationStatus.CARRIED_FORWARD.value,
            "window_id": "w1",
            "behavioral_indicator": "NORMAL",
            "behavioral_confidence": 0.2,
            "safe_area_state": "OUTSIDE_SAFE_AREA",
            "is_carried_forward": True,
            "is_fresh_evaluation": False,
        },
        # w2 pacing + HR -> escalates PENDING alert tier to CRITICAL (3) across different cell
        {
            "engine_status": "ACTIVE",
            "evidence_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "window_id": "w2",
            "source_window_id": "w2",
            "behavioral_indicator": "PACING",
            "behavioral_confidence": 0.94,
            "safe_area_state": "OUTSIDE_SAFE_AREA",
            "is_carried_forward": False,
            "is_fresh_evaluation": True,
            "heart_rate_evidence": {"is_corroborating_risk": True, "current_hr_bpm": 128, "z_score": 3.3},
        },
        # w3 NORMAL recovery -> AUTO_RESOLVED
        {
            "engine_status": "ACTIVE",
            "evidence_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "window_id": "w3",
            "source_window_id": "w3",
            "behavioral_indicator": "NORMAL",
            "behavioral_confidence": 0.88,
            "safe_area_state": "OUTSIDE_SAFE_AREA",
            "is_carried_forward": False,
            "is_fresh_evaluation": True,
        },
        # w4 re-escalation -> new PENDING alert
        {
            "engine_status": "ACTIVE",
            "evidence_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "window_id": "w4",
            "source_window_id": "w4",
            "behavioral_indicator": "RANDOM_DRIFT",
            "behavioral_confidence": 0.89,
            "safe_area_state": "OUTSIDE_SAFE_AREA",
            "is_carried_forward": False,
            "is_fresh_evaluation": True,
            "heart_rate_evidence": {"is_corroborating_risk": True, "current_hr_bpm": 119, "z_score": 2.6},
        },
        # 5: sustained w5 while DISMISSED_SAFE must NOT recreate alert
        {
            "engine_status": "ACTIVE",
            "evidence_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "window_id": "w5",
            "source_window_id": "w5",
            "behavioral_indicator": "RANDOM_DRIFT",
            "behavioral_confidence": 0.92,
            "safe_area_state": "OUTSIDE_SAFE_AREA",
            "is_carried_forward": False,
            "is_fresh_evaluation": True,
            "heart_rate_evidence": {"is_corroborating_risk": True, "current_hr_bpm": 121, "z_score": 2.7},
        },
        # 6: w6 NORMAL ends episode; DISMISSED_SAFE stays DISMISSED_SAFE (terminal)
        {
            "engine_status": "ACTIVE",
            "evidence_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "window_id": "w6",
            "source_window_id": "w6",
            "behavioral_indicator": "NORMAL",
            "behavioral_confidence": 0.90,
            "safe_area_state": "OUTSIDE_SAFE_AREA",
            "is_carried_forward": False,
            "is_fresh_evaluation": True,
        },
        # 7: w7 INSUFFICIENT_EVIDENCE during idle state does not trigger escalation
        {
            "engine_status": "ACTIVE",
            "evidence_status": EvaluationStatus.INSUFFICIENT_EVIDENCE.value,
            "evaluation_status": EvaluationStatus.INSUFFICIENT_EVIDENCE.value,
            "safe_area_state": "OUTSIDE_SAFE_AREA",
        },
        # 8..11: w8 triggers Window 1 & Window 2, then 3x ERROR resets escalation safely
        {
            "engine_status": "ACTIVE",
            "evidence_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
            "window_id": "w8",
            "source_window_id": "w8",
            "behavioral_indicator": "PACING",
            "behavioral_confidence": 0.87,
            "safe_area_state": "OUTSIDE_SAFE_AREA",
            "heart_rate_evidence": {"is_corroborating_risk": True, "current_hr_bpm": 125, "z_score": 3.0},
        },
        {"engine_status": "ERROR", "evidence_status": EvaluationStatus.ERROR.value},
        {"engine_status": "ERROR", "evidence_status": EvaluationStatus.ERROR.value},
        {"engine_status": "ERROR", "evidence_status": EvaluationStatus.ERROR.value},
    ]

    idx = {"i": 0}

    async def _fake_eval(payload):
        res = dict(sequence[idx["i"]])
        idx["i"] += 1
        return res

    with patch("app.routers.telemetry.evaluate_shadow_inference", side_effect=_fake_eval), client.websocket_connect(
        f"/ws/alerts/{uid}"
    ) as ws_alerts:
        # Step 0: w1 escalation -> PENDING tier 2
        resp0 = client.post("/api/telemetry/ingest", json=_make_payload(uid, base_ts, hr_bpm=122))
        assert resp0.status_code == 200
        assert resp0.json()["risk_tier"] == "SUSPICIOUS"
        ws_a0 = ws_alerts.receive_json()
        assert ws_a0["status"] == "PENDING"
        assert ws_a0["alert_tier"] == 2
        first_alert_id = ws_a0["alert_id"]

        # Step 1: CARRIED_FORWARD -> still escalated, still single PENDING alert (timestamp refreshed)
        resp1 = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, base_ts + timedelta(seconds=5), hr_bpm=123),
        )
        assert resp1.status_code == 200
        assert resp1.json()["risk_tier"] == "SUSPICIOUS"
        ws_a1 = ws_alerts.receive_json()
        assert ws_a1["alert_id"] == first_alert_id
        assert ws_a1["status"] == "PENDING"

        # Step 2: w2 in moved cell -> updates SAME PENDING alert to tier 3
        resp2 = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, base_ts + timedelta(seconds=10), lat=37.7810, lng=-122.4110, hr_bpm=128),
        )
        assert resp2.status_code == 200
        assert resp2.json()["risk_tier"] == "CRITICAL"
        ws_a2 = ws_alerts.receive_json()
        assert ws_a2["alert_id"] == first_alert_id
        assert ws_a2["alert_tier"] == 3
        assert ws_a2["status"] == "PENDING"

        # Step 3: w3 NORMAL recovery -> AUTO_RESOLVED
        resp3 = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, base_ts + timedelta(seconds=15), lat=37.7810, lng=-122.4110, hr_bpm=74),
        )
        assert resp3.status_code == 200
        ws_a3 = ws_alerts.receive_json()
        assert ws_a3["alert_id"] == first_alert_id
        assert ws_a3["status"] == "AUTO_RESOLVED"

        # Step 4: w4 re-escalation -> second alert
        resp4 = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, base_ts + timedelta(seconds=20), hr_bpm=119),
        )
        assert resp4.status_code == 200
        ws_a4 = ws_alerts.receive_json()
        second_alert_id = ws_a4["alert_id"]
        assert second_alert_id != first_alert_id
        assert ws_a4["status"] == "PENDING"

        # Caregiver dismisses second alert -> DISMISSED_SAFE + cell quarantine
        dis_resp = client.post(f"/api/alerts/{second_alert_id}/dismiss")
        assert dis_resp.status_code == 200
        assert dis_resp.json()["status"] == "dismissed"

        # Step 5: continued escalation during dismissed episode -> no duplicate alert created
        resp5 = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, base_ts + timedelta(seconds=25), hr_bpm=121),
        )
        assert resp5.status_code == 200

        # Step 6: NORMAL recovery must keep DISMISSED_SAFE intact (never overwrite terminal dismissal)
        resp6 = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, base_ts + timedelta(seconds=30), hr_bpm=72),
        )
        assert resp6.status_code == 200

        # Step 7..11: INSUFFICIENT_EVIDENCE -> w8 -> 3x ERROR resets escalation safely
        for offset in range(35, 60, 5):
            r = client.post(
                "/api/telemetry/ingest",
                json=_make_payload(uid, base_ts + timedelta(seconds=offset), hr_bpm=80),
            )
            assert r.status_code == 200
        assert r.json()["risk_tier"] in ("QUIESCENT", "NORMAL_TRANSIT")

    all_alerts = {a["alert_id"]: a for a in client.get(f"/api/alerts/user/{uid}").json()}
    assert all_alerts[first_alert_id]["status"] == "AUTO_RESOLVED"
    assert all_alerts[second_alert_id]["status"] == "DISMISSED_SAFE"
    assert len(all_alerts) == 3  # 1st auto-resolved, 2nd dismissed, w8 third PENDING


# =====================================================================
# Scenario 6: Safe-Zone, Geofence, Companion & Group Separation Interactions
# =====================================================================


def test_scenario_6_safe_zone_geofence_companion_and_group_separation(client: TestClient):
    uid = "patient-4l-s6"
    comp_id = "companion-4l-s6"
    _grant_consent(client, uid)
    _grant_consent(client, comp_id)

    zone = _create_circle_zone(client, uid, lat=37.7749, lng=-122.4194, radius_m=80.0)
    zone_id = zone["zone_id"]

    # Create companion invite and accept
    inv = client.post("/api/companion/sessions/create", json={"patient_id": uid, "validity_minutes": 60}).json()
    sid = inv["session_id"]
    token = inv["invite_token"]
    acc = client.post(
        "/api/companion/invite/consent",
        json={"invite_token": token, "granted": True, "companion_alias": "CarePartner"},
    )
    assert acc.status_code == 200

    base_ts = datetime.now(timezone.utc) - timedelta(seconds=60)

    # Companion inside safe zone with patient -> WITH_COMPANION
    c_upd = client.post(
        f"/api/companion/sessions/{sid}/location",
        json={"companion_token": token, "lat": 37.7749, "lng": -122.4194, "accuracy_m": 5.0, "timestamp": (base_ts + timedelta(seconds=5)).isoformat()},
    )
    assert c_upd.status_code == 200

    r_in = client.post(
        "/api/telemetry/ingest",
        json=_make_payload(uid, base_ts + timedelta(seconds=6), lat=37.77491, lng=-122.41941),
    )
    assert r_in.status_code == 200
    assert r_in.json()["ml_evaluation"]["safe_area_state"] == "INSIDE_SAFE_AREA"

    # Patient & companion both move outside zone together (15m apart) -> accompanied departure!
    c_out = client.post(
        f"/api/companion/sessions/{sid}/location",
        json={"companion_token": token, "lat": 37.7775, "lng": -122.4194, "accuracy_m": 5.0, "timestamp": (base_ts + timedelta(seconds=10)).isoformat()},
    )
    assert c_out.status_code == 200

    # Patient moves outside zone across 3 readings to confirm geofence breach (persistence_readings=3)
    for step in range(3):
        ts = base_ts + timedelta(seconds=11 + step * 5)
        res = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, ts, lat=37.77755, lng=-122.4194),
        )
        assert res.status_code == 200
        assert res.json()["ml_evaluation"]["safe_area_state"] == "OUTSIDE_SAFE_AREA"

    comp_status = client.get(f"/api/companion/sessions/active/{uid}").json()["active_session"]
    assert comp_status["accompaniment_status"] == "With Companion"
    assert comp_status["safe_zone_departure_accompanied"] is True
    assert comp_status["safe_zone"]["configured"] is True

    geo_alerts = client.get(f"/api/alerts/user/{uid}?zone_id={zone_id}&status=PENDING").json()
    assert len(geo_alerts) == 1

    # Re-enter safe zone across persistence readings (reentry_readings=2) -> geofence breach AUTO_RESOLVED
    for step in range(2):
        ts = base_ts + timedelta(seconds=26 + step * 5)
        res = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, ts, lat=37.7749, lng=-122.4194),
        )
        assert res.status_code == 200

    geo_after_reentry = client.get(f"/api/alerts/user/{uid}?zone_id={zone_id}").json()
    assert geo_after_reentry[0]["status"] == "AUTO_RESOLVED"

    # Disable zone -> ML safe_area_state & companion summary must reflect unconfigured (no fallback)
    dis_z = client.delete(f"/api/safe-zones/{uid}/{zone_id}")
    assert dis_z.status_code == 200

    r_disabled = client.post(
        "/api/telemetry/ingest",
        json=_make_payload(uid, base_ts + timedelta(seconds=36), lat=37.7749, lng=-122.4194),
    )
    assert r_disabled.status_code == 200
    assert r_disabled.json()["ml_evaluation"]["safe_area_state"] == "SAFE_AREA_UNAVAILABLE"
    assert r_disabled.json()["ml_evaluation"]["safe_zone_source"] == "DB_DISABLED"

    comp_disabled = client.get(f"/api/companion/sessions/active/{uid}").json()["active_session"]
    assert comp_disabled["safe_zone"]["configured"] is False

    # DB read error on safe zones -> fail-closed SAFE_AREA_UNAVAILABLE / read_error=True
    class _FailingSessionCtx:
        async def __aenter__(self):
            raise RuntimeError("simulated sqlite error")

        async def __aexit__(self, exc_type, exc, tb):
            return False

    with patch("app.services.safe_zone_service.async_session", return_value=_FailingSessionCtx()):
        r_err = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, base_ts + timedelta(seconds=41), lat=37.7749, lng=-122.4194),
        )
        assert r_err.status_code == 200
        assert r_err.json()["ml_evaluation"]["safe_area_state"] == "SAFE_AREA_UNAVAILABLE"
        assert r_err.json()["ml_evaluation"]["safe_zone_source"] == "DB_ERROR"
        assert "simulated sqlite error" in (r_err.json()["ml_evaluation"]["safe_zone_error"] or "")

        comp_err = client.get(f"/api/companion/sessions/active/{uid}").json()["active_session"]
        assert comp_err["safe_zone"]["configured"] is False
        assert comp_err["safe_zone"]["read_error"] is True


# =====================================================================
# Scenario 7 & 8: Concurrency, Rollback, WS Failure, Ordered ML Recovery & Restart
# =====================================================================


def test_scenario_7_concurrency_and_dismissal_race(client: TestClient):
    uid = "patient-4l-s7"
    _grant_consent(client, uid)

    async def _run():
        ts_same = datetime.now(timezone.utc) - timedelta(seconds=10)
        ts_next = ts_same + timedelta(seconds=5)

        p_a = _make_payload(uid, ts_same, speed_mps=4.5, hr_bpm=88)
        p_b = _make_payload(uid, ts_same, speed_mps=0.5, hr_bpm=68)
        p_c = _make_payload(uid, ts_next, speed_mps=0.6, hr_bpm=72)

        from app.models import TelemetryPayload

        # Concurrent same-timestamp + newer-timestamp ingestion must serialize/CAS cleanly
        res_a, res_b, res_c = await asyncio.gather(
            telemetry_router.ingest_telemetry(TelemetryPayload(**p_a)),
            telemetry_router.ingest_telemetry(TelemetryPayload(**p_b)),
            telemetry_router.ingest_telemetry(TelemetryPayload(**p_c)),
        )
        assert res_a.risk_score == res_b.risk_score
        assert res_c.timestamp >= res_a.timestamp

        async with app_db.async_session() as session:
            hist_rows = (
                await session.execute(
                    select(RiskScoreHistoryRow).where(RiskScoreHistoryRow.user_id == uid)
                )
            ).scalars().all()
            wear_rows = (
                await session.execute(
                    select(WearableReadingRow).where(WearableReadingRow.user_id == uid)
                )
            ).scalars().all()
        # No duplicate ts_same rows despite concurrent storm
        assert len(hist_rows) == 2
        assert len(wear_rows) == 2

    asyncio.run(_run())


def test_scenario_8_rollback_ws_failure_ml_ordered_recovery_and_restart(client: TestClient):
    uid = "patient-4l-s8"
    _grant_consent(client, uid)
    base_ts = datetime.now(timezone.utc) - timedelta(seconds=45)

    # 8a. Forced DB tx failure rolls back DB writes + behavioral RAM state and prevents ML commit/WS push
    p_fail = _make_payload(uid, base_ts, speed_mps=4.0, hr_bpm=118)
    with patch("app.routers.telemetry.save_risk_history", side_effect=RuntimeError("db failure")), patch(
        "app.routers.telemetry.push_risk_update"
    ) as mock_ws:
        with pytest.raises(RuntimeError, match="db failure"):
            client.post("/api/telemetry/ingest", json=p_fail)
        mock_ws.assert_not_called()

    assert client.get(f"/api/risk-history/{uid}").json() == []
    assert client.get(f"/api/alerts/user/{uid}").json() == []
    assert client.get(f"/api/wearable/{uid}/latest").json()["status"] == "NO_DATA"
    assert uid not in get_inference_engine().point_buffers or len(get_inference_engine().point_buffers[uid]) == 0

    # Retry succeeds and recovers cleanly
    r_ok = client.post("/api/telemetry/ingest", json=p_fail)
    assert r_ok.status_code == 200
    assert len(client.get(f"/api/risk-history/{uid}").json()) == 1

    # 8b. Failed WS delivery does NOT break committed DB/ML ingestion or fail HTTP 200
    t_ws = base_ts + timedelta(seconds=5)
    with patch("app.routers.telemetry.push_risk_update", side_effect=RuntimeError("ws down")), patch(
        "app.routers.telemetry.push_alert_update", side_effect=RuntimeError("ws alert down")
    ):
        r_ws_fail = client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid, t_ws, speed_mps=4.2, hr_bpm=120),
        )
        assert r_ws_fail.status_code == 200
    assert len(client.get(f"/api/risk-history/{uid}").json()) == 2

    # 8c. Post-commit ML publication fails on t1, succeeds on t2, then process restart + retry of t1
    # must replay BOTH t1 and t2 in chronological order into fresh ML engine without regression.
    t1 = base_ts + timedelta(seconds=10)
    t2 = base_ts + timedelta(seconds=15)
    t3 = base_ts + timedelta(seconds=20)
    p1 = _make_payload(uid, t1, lat=37.7755, lng=-122.4190, hr_bpm=82)
    p2 = _make_payload(uid, t2, lat=37.7758, lng=-122.4188, hr_bpm=84)
    p3 = _make_payload(uid, t3, lat=37.7760, lng=-122.4186, hr_bpm=86)

    with patch("app.routers.telemetry.commit_staged_ml_update", side_effect=RuntimeError("ml pub crash")):
        with pytest.raises(RuntimeError, match="ml pub crash"):
            client.post("/api/telemetry/ingest", json=p1)

    r2 = client.post("/api/telemetry/ingest", json=p2)
    assert r2.status_code == 200

    # Simulate process restart: clear in-memory ML engine & behavioral escalation RAM
    reset_inference_engine()
    reset_behavioral_state()

    # Retrying t1 (duplicate in DB) + advancing with t3 triggers ordered replay of full valid backlog
    r1_retry = client.post("/api/telemetry/ingest", json=p1)
    assert r1_retry.status_code == 200
    r3 = client.post("/api/telemetry/ingest", json=p3)
    assert r3.status_code == 200

    engine = get_inference_engine()
    pts = list(engine.point_buffers[uid])
    ts_list = [pt.timestamp if hasattr(pt, "timestamp") else pt["timestamp"] for pt in pts]
    assert ts_list == sorted(ts_list)
    assert len(ts_list) == 5  # base_ts, t_ws, t1, t2, t3 all recovered in chronological order

    # 8d. Post-restart behavioral alert recovery: persisted PENDING behavioral alert auto-resolves
    # when confirmed recovery arrives after RAM state was wiped by restart.
    async def _seed_pending_beh_alert():
        async with app_db.async_session() as session:
            session.add(
                AlertRecordRow(
                    alert_id="beh-restart-persist-1",
                    user_id=uid,
                    grid_cell_id="test_cell",
                    timestamp=t3,
                    alert_tier=2,
                    status="PENDING",
                    zone_id="behavioral_escalation",
                )
            )
            await session.commit()

    asyncio.run(_seed_pending_beh_alert())
    reset_behavioral_state()  # simulate restart wiping RAM state

    _create_circle_zone(client, uid, lat=37.7749, lng=-122.4194, radius_m=100.0)
    r_recover = client.post(
        "/api/telemetry/ingest",
        json=_make_payload(uid, t3 + timedelta(seconds=5), lat=37.7749, lng=-122.4194, speed_mps=0.4, hr_bpm=70),
    )
    assert r_recover.status_code == 200
    persisted_after = {
        a["alert_id"]: a for a in client.get(f"/api/alerts/user/{uid}").json()
    }
    assert persisted_after["beh-restart-persist-1"]["status"] == "AUTO_RESOLVED"


# =====================================================================
# Scenario 9: Dashboard API Convergence, Tie-Breakers & Group Separation E2E
# =====================================================================


def test_scenario_9_dashboard_convergence_tiebreaker_and_group_separation_lifecycle(client: TestClient):
    uid_a = "patient-4l-s9-a"
    uid_b = "patient-4l-s9-b"
    comp_id = "companion-4l-s9"
    _grant_consent(client, uid_a)
    _grant_consent(client, uid_b)
    _grant_consent(client, comp_id)

    now = datetime.now(timezone.utc)
    t_shared = now - timedelta(seconds=10)

    # Create active companion session linked to companion_user_id (tracks companion RiskScoreHistoryRow)
    inv = client.post(
        "/api/companion/sessions/create",
        json={
            "patient_id": uid_a,
            "validity_minutes": 60,
            "companion_id": comp_id,
            "companion_alias": "WalkBuddy",
        },
    ).json()
    sid = inv["session_id"]
    token = inv["invite_token"]

    # Companion emits VALID + DEGRADED_SIGNAL at the same timestamp (cross-stream tie-breaker check):
    # companion.py and group_separation.py must deterministically pick latest inserted row (by desc(id)).
    assert client.post(
        "/api/telemetry/ingest",
        json=_make_payload(comp_id, t_shared, lat=37.7749, lng=-122.4194, hr_bpm=70),
    ).status_code == 200
    assert client.post(
        "/api/telemetry/ingest",
        json=_make_payload(
            comp_id,
            t_shared,
            lat=37.7790,
            lng=-122.4194,
            signal_state="DEGRADED_SIGNAL",
            imu_net_displacement_m=15.0,
            hr_bpm=None,
        ),
    ).status_code == 200

    # Patient A is ~455m south -> triggers SEPARATION_PENDING then SEPARATED alert across 2 readings
    r_p1 = client.post(
        "/api/telemetry/ingest",
        json=_make_payload(uid_a, t_shared + timedelta(seconds=1), lat=37.7749, lng=-122.4194, hr_bpm=80),
    )
    r_p2 = client.post(
        "/api/telemetry/ingest",
        json=_make_payload(uid_a, t_shared + timedelta(seconds=6), lat=37.7749, lng=-122.4194, hr_bpm=82),
    )
    assert r_p1.status_code == 200
    assert r_p2.status_code == 200

    sep_alerts = client.get(f"/api/alerts/user/{uid_a}?zone_id=group_separation&status=PENDING").json()
    assert len(sep_alerts) == 1

    # Companion updates explicit fresh location near patient A for reunite confirmation (2 readings)
    assert client.post(
        f"/api/companion/sessions/{sid}/location",
        json={
            "companion_token": token,
            "lat": 37.77491,
            "lng": -122.41941,
            "accuracy_m": 4.0,
            "timestamp": (t_shared + timedelta(seconds=7)).isoformat(),
        },
    ).status_code == 200

    for step in range(2):
        assert client.post(
            "/api/telemetry/ingest",
            json=_make_payload(uid_a, t_shared + timedelta(seconds=8 + step * 5), lat=37.7749, lng=-122.4194, hr_bpm=74),
        ).status_code == 200

    sep_after = client.get(f"/api/alerts/user/{uid_a}?zone_id=group_separation").json()
    assert sep_after[0]["status"] == "AUTO_RESOLVED"

    # Multi-user isolation & REST dashboard convergence for Patient B
    r_b = client.post(
        "/api/telemetry/ingest",
        json=_make_payload(uid_b, t_shared + timedelta(seconds=4), speed_mps=0.5, hr_bpm=68),
    )
    assert r_b.status_code == 200
    hist_b = client.get(f"/api/risk-history/{uid_b}").json()
    assert len(hist_b) == 1
    assert client.get(f"/api/alerts/user/{uid_b}").json() == []
    w_b = client.get(f"/api/wearable/{uid_b}/latest").json()
    assert w_b["status"] == "SUCCESS"
    assert w_b["freshness_timeout_sec"] == 60.0
    assert w_b["reading"]["heart_rate_bpm"] == 68
    comp_a = client.get(f"/api/companion/sessions/active/{uid_a}").json()["active_session"]
    assert comp_a["accompaniment_status"] == "With Companion"
    assert client.get(f"/api/companion/sessions/active/{uid_b}").json()["active_session"] is None
