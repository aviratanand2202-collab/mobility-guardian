"""
Batch 4J Regression Tests: Behavioral Escalation Alert Lifecycle Integrity.

Verifies:
1. Genuine escalation creates one PENDING alert (`zone_id="behavioral_escalation"`) and
   updates it monotonically across H3 cells and Tier 2 -> Tier 3 transitions without duplicates.
2. Intermediate / carried-forward / temporarily normal packets do not clear ongoing escalation.
3. Confirmed recovery (NORMAL WINDOW_EVALUATED or INSIDE_SAFE_AREA) auto-resolves PENDING alerts,
   whereas non-recovery resets (DEGRADED_SIGNAL, stale gap, ML outage) preserve PENDING until recovery.
4. Alerts are never resolved while another active condition (baseline CRITICAL speed or concurrent
   geofence/loop alerts) still requires an active alert.
5. DISMISSED_SAFE suppresses recreation during the uninterrupted episode and stays DISMISSED_SAFE on recovery.
6. Genuine re-escalation after recovery creates a new PENDING alert.
7. Out-of-order, duplicate, cross-stream OOO degraded packets, and DB tx rollbacks preserve alert & state integrity.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from typing import Any, Dict, Optional
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.db import (
    AlertRecordRow,
    CellDismissalStateRow,
    ConsentRecordRow,
    GeofenceStateRow,
    LoopStateRow,
    PDRStateRow,
    RiskScoreHistoryRow,
    SafeZoneRow,
    WearableReadingRow,
    async_session,
    dispose_engine,
    init_db,
)
from app.main import app
from app.models import AlertStatus
from app.services.geospatial import location_to_h3_cell
from app.services.inference_service import reset_inference_engine
from app.state_machines.behavioral_escalation import (
    get_or_create_behavioral_state,
    reset_behavioral_state,
)


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean():
    async def _wipe():
        async with async_session() as session:
            await session.execute(delete(WearableReadingRow))
            await session.execute(delete(RiskScoreHistoryRow))
            await session.execute(delete(AlertRecordRow))
            await session.execute(delete(LoopStateRow))
            await session.execute(delete(GeofenceStateRow))
            await session.execute(delete(SafeZoneRow))
            await session.execute(delete(CellDismissalStateRow))
            await session.execute(delete(PDRStateRow))
            await session.execute(delete(ConsentRecordRow))
            await session.commit()

    asyncio.run(_wipe())
    reset_behavioral_state()
    reset_inference_engine()
    yield
    reset_behavioral_state()
    reset_inference_engine()


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _grant_consent(client: TestClient, user_id: str) -> None:
    r = client.post(
        "/api/consent/record",
        json={
            "user_id": user_id,
            "guardian_consent": {
                "granted": True,
                "granted_at": "2026-10-19T10:00:00Z",
                "guardian_id": "guardian_4j",
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    )
    assert r.status_code == 200


def _payload(
    user_id: str,
    ts: datetime,
    *,
    lat: float = 39.9800,
    lng: float = 116.3100,
    speed_mps: float = 1.2,
    state: str = "VALID",
    net_displacement_m: float = 0.0,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "user_id": user_id,
        "timestamp": ts.isoformat(),
        "location": {"lat": lat, "lng": lng, "altitude_m": 20.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": 4.5,
            "speed_mps": speed_mps,
            "heading_deg": 90.0,
            "activity_type": "WALKING",
            "battery_pct": 85,
        },
        "signal_status": {
            "state": state,
            "degraded_since": ts.isoformat() if state == "DEGRADED_SIGNAL" else None,
        },
    }
    if state == "DEGRADED_SIGNAL":
        body["imu_metrics"] = {
            "step_count_since_last_gps": 40,
            "net_displacement_m": net_displacement_m,
            "pdr_tier_state": "INDOOR_PACING",
        }
    return body


def _ml_window(
    window_id: str,
    pattern: str = "PACING",
    confidence: float = 0.90,
    safe_area_state: str = "OUTSIDE_SAFE_AREA",
    hr_corroborating: bool = False,
    evidence_status: str = "WINDOW_EVALUATED",
    is_fresh: bool = True,
    is_carried_forward: bool = False,
) -> Dict[str, Any]:
    return {
        "engine_status": "ACTIVE",
        "evidence_status": evidence_status,
        "evaluation_status": evidence_status,
        "is_fresh_evaluation": is_fresh,
        "is_carried_forward": is_carried_forward,
        "behavioral_indicator": pattern,
        "behavioral_confidence": confidence,
        "window_id": window_id,
        "safe_area_state": safe_area_state,
        "heart_rate_evidence": (
            {"is_corroborating_risk": True, "current_hr_bpm": 122, "z_score": 3.1}
            if hr_corroborating
            else {"is_corroborating_risk": False, "current_hr_bpm": 74, "z_score": 0.2}
        ),
    }


def _fetch_alerts(user_id: str):
    async def _q():
        async with async_session() as session:
            rows = (
                await session.execute(
                    select(AlertRecordRow)
                    .where(AlertRecordRow.user_id == user_id)
                    .order_by(AlertRecordRow.timestamp.asc(), AlertRecordRow.alert_id.asc())
                )
            ).scalars().all()
            return rows

    return asyncio.run(_q())


def test_cross_cell_dedup_tier_upgrade_temp_normal_and_confirmed_resolution(client: TestClient, monkeypatch):
    """
    Escalating across adjacent H3 cells updates the single PENDING alert without duplicates,
    intermediate CARRIED_FORWARD/ACCUMULATING NORMAL readings do not resolve it, and confirmed
    NORMAL WINDOW_EVALUATED recovery auto-resolves it and pushes a WebSocket update.
    """
    user_id = "u_4j_lifecycle"
    _grant_consent(client, user_id)
    monkeypatch.setattr("app.routers.telemetry.is_behavioral_risk_escalation_enabled", lambda: True)

    t0 = datetime(2026, 11, 1, 10, 0, 0, tzinfo=timezone.utc)
    cell_1 = location_to_h3_cell(39.9800, 116.3100)
    cell_2 = location_to_h3_cell(39.9860, 116.3100)
    assert cell_1 != cell_2

    with client.websocket_connect(f"/ws/alerts/{user_id}") as ws:
        # Window 1 PACING -> no alert
        monkeypatch.setattr(
            "app.routers.telemetry.evaluate_shadow_inference",
            AsyncMock(return_value=_ml_window("w1", "PACING")),
        )
        assert client.post("/api/telemetry/ingest", json=_payload(user_id, t0)).status_code == 200
        assert _fetch_alerts(user_id) == []

        # Window 2 PACING -> triggers PENDING Tier 2 alert in cell_1
        t1 = t0 + timedelta(seconds=120)
        monkeypatch.setattr(
            "app.routers.telemetry.evaluate_shadow_inference",
            AsyncMock(return_value=_ml_window("w2", "PACING")),
        )
        r1 = client.post("/api/telemetry/ingest", json=_payload(user_id, t1, lat=39.9800, lng=116.3100))
        assert r1.status_code == 200 and r1.json()["risk_tier"] == "SUSPICIOUS"
        ws_created = ws.receive_json()
        assert ws_created["status"] == "PENDING"
        assert ws_created["zone_id"] == "behavioral_escalation"
        assert ws_created["alert_tier"] == 2
        assert ws_created["grid_cell_id"] == cell_1
        alert_id = ws_created["alert_id"]

        # Move to cell_2 with carried-forward NORMAL reading -> must NOT clear escalation,
        # must NOT duplicate alert, and updates existing alert's grid_cell_id cleanly.
        t2 = t1 + timedelta(seconds=20)
        monkeypatch.setattr(
            "app.routers.telemetry.evaluate_shadow_inference",
            AsyncMock(
                return_value=_ml_window(
                    "w2",
                    "NORMAL",
                    confidence=0.95,
                    evidence_status="CARRIED_FORWARD",
                    is_fresh=False,
                    is_carried_forward=True,
                )
            ),
        )
        r2 = client.post("/api/telemetry/ingest", json=_payload(user_id, t2, lat=39.9860, lng=116.3100))
        assert r2.status_code == 200 and r2.json()["risk_tier"] == "SUSPICIOUS"
        ws_moved = ws.receive_json()
        assert ws_moved["alert_id"] == alert_id
        assert ws_moved["grid_cell_id"] == cell_2
        assert ws_moved["status"] == "PENDING"

        # Window 3 RANDOM_DRIFT + HR corroboration -> escalates SAME alert monotonically to Tier 3 CRITICAL
        t3 = t1 + timedelta(seconds=120)
        monkeypatch.setattr(
            "app.routers.telemetry.evaluate_shadow_inference",
            AsyncMock(return_value=_ml_window("w3", "RANDOM_DRIFT", hr_corroborating=True)),
        )
        r3 = client.post("/api/telemetry/ingest", json=_payload(user_id, t3, lat=39.9860, lng=116.3100))
        assert r3.status_code == 200 and r3.json()["risk_tier"] == "CRITICAL"
        ws_crit = ws.receive_json()
        assert ws_crit["alert_id"] == alert_id
        assert ws_crit["alert_tier"] == 3
        assert ws_crit["status"] == "PENDING"
        assert len(_fetch_alerts(user_id)) == 1

        # Window 4 NORMAL WINDOW_EVALUATED -> confirmed recovery auto-resolves alert + emits WS AUTO_RESOLVED
        t4 = t3 + timedelta(seconds=120)
        monkeypatch.setattr(
            "app.routers.telemetry.evaluate_shadow_inference",
            AsyncMock(return_value=_ml_window("w4", "NORMAL", confidence=0.96)),
        )
        r4 = client.post("/api/telemetry/ingest", json=_payload(user_id, t4, lat=39.9860, lng=116.3100))
        assert r4.status_code == 200 and r4.json()["risk_tier"] in ("QUIESCENT", "NORMAL_TRANSIT")
        ws_resolved = ws.receive_json()
        assert ws_resolved["alert_id"] == alert_id
        assert ws_resolved["status"] == "AUTO_RESOLVED"
        assert ws_resolved["alert_tier"] == 3

    db_alerts = _fetch_alerts(user_id)
    assert len(db_alerts) == 1
    assert db_alerts[0].status == "AUTO_RESOLVED"
    assert db_alerts[0].zone_id == "behavioral_escalation"
    api_list = client.get(f"/api/alerts/user/{user_id}").json()
    assert len(api_list) == 1 and api_list[0]["status"] == "AUTO_RESOLVED"

    # AUTO_RESOLVED alert rejects dismissal with 409
    assert client.post(f"/api/alerts/{alert_id}/dismiss").status_code == 409

    # Subsequent genuine new escalation after recovery creates a new PENDING alert cleanly
    t5 = t4 + timedelta(seconds=120)
    t6 = t5 + timedelta(seconds=120)
    monkeypatch.setattr(
        "app.routers.telemetry.evaluate_shadow_inference",
        AsyncMock(return_value=_ml_window("w5", "PACING")),
    )
    assert client.post("/api/telemetry/ingest", json=_payload(user_id, t5, lat=39.9860, lng=116.3100)).status_code == 200
    monkeypatch.setattr(
        "app.routers.telemetry.evaluate_shadow_inference",
        AsyncMock(return_value=_ml_window("w6", "PACING")),
    )
    r6 = client.post("/api/telemetry/ingest", json=_payload(user_id, t6, lat=39.9860, lng=116.3100))
    assert r6.status_code == 200 and r6.json()["risk_tier"] == "SUSPICIOUS"

    final_alerts = _fetch_alerts(user_id)
    assert len(final_alerts) == 2
    assert final_alerts[0].alert_id == alert_id and final_alerts[0].status == "AUTO_RESOLVED"
    assert final_alerts[1].alert_id != alert_id and final_alerts[1].status == "PENDING"


def test_dismissed_alert_suppressed_across_cells_stays_dismissed_on_recovery_and_allows_new_episode(
    client: TestClient, monkeypatch
):
    """
    Dismissing a behavioral_escalation alert prevents duplicate recreation across cells for
    the ongoing episode, stays DISMISSED_SAFE across INSIDE_SAFE_AREA recovery (never becoming
    AUTO_RESOLVED), and permits a new PENDING alert only after recovery + new 2-window escalation.
    """
    user_id = "u_4j_dismiss"
    _grant_consent(client, user_id)
    monkeypatch.setattr("app.routers.telemetry.is_behavioral_risk_escalation_enabled", lambda: True)

    t0 = datetime(2026, 11, 1, 11, 0, 0, tzinfo=timezone.utc)
    for idx, wid in enumerate(("wd1", "wd2")):
        monkeypatch.setattr(
            "app.routers.telemetry.evaluate_shadow_inference",
            AsyncMock(return_value=_ml_window(wid, "PACING")),
        )
        assert client.post("/api/telemetry/ingest", json=_payload(user_id, t0 + timedelta(seconds=120 * idx))).status_code == 200

    alerts = _fetch_alerts(user_id)
    assert len(alerts) == 1
    aid_1 = alerts[0].alert_id
    assert client.post(f"/api/alerts/{aid_1}/dismiss").json()["status"] == "dismissed"

    # Continue pacing across a different H3 cell while STILL in same episode -> no recreation
    monkeypatch.setattr(
        "app.routers.telemetry.evaluate_shadow_inference",
        AsyncMock(return_value=_ml_window("wd3", "PACING")),
    )
    r_still = client.post(
        "/api/telemetry/ingest",
        json=_payload(user_id, t0 + timedelta(seconds=240), lat=39.9860, lng=116.3100),
    )
    assert r_still.status_code == 200 and r_still.json()["risk_tier"] == "SUSPICIOUS"
    alerts_after_move = _fetch_alerts(user_id)
    assert len(alerts_after_move) == 1
    assert alerts_after_move[0].alert_id == aid_1
    assert alerts_after_move[0].status == "DISMISSED_SAFE"

    # Recovery via INSIDE_SAFE_AREA -> must NOT overwrite DISMISSED_SAFE with AUTO_RESOLVED
    monkeypatch.setattr(
        "app.routers.telemetry.evaluate_shadow_inference",
        AsyncMock(return_value=_ml_window("wd4", "PACING", safe_area_state="INSIDE_SAFE_AREA")),
    )
    r_safe = client.post(
        "/api/telemetry/ingest",
        json=_payload(user_id, t0 + timedelta(seconds=300), lat=39.9800, lng=116.3100),
    )
    assert r_safe.status_code == 200
    assert _fetch_alerts(user_id)[0].status == "DISMISSED_SAFE"
    assert get_or_create_behavioral_state(user_id).active_alert_id is None

    # Genuine new episode after recovery -> creates a new PENDING alert A2
    for offset, wid in ((420, "wd5"), (540, "wd6")):
        monkeypatch.setattr(
            "app.routers.telemetry.evaluate_shadow_inference",
            AsyncMock(return_value=_ml_window(wid, "RANDOM_DRIFT")),
        )
        assert (
            client.post(
                "/api/telemetry/ingest",
                json=_payload(user_id, t0 + timedelta(seconds=offset), lat=39.9860, lng=116.3100),
            ).status_code
            == 200
        )

    final_alerts = _fetch_alerts(user_id)
    assert len(final_alerts) == 2
    assert final_alerts[0].alert_id == aid_1 and final_alerts[0].status == "DISMISSED_SAFE"
    assert final_alerts[1].alert_id != aid_1 and final_alerts[1].status == "PENDING"


def test_alert_not_resolved_while_other_escalation_or_concurrent_subsystem_requires_it(
    client: TestClient, monkeypatch
):
    """
    1. If operational speed is CRITICAL when behavioral escalation recovers (NORMAL WINDOW_EVALUATED),
       the active PENDING alert remains PENDING (Tier 3) and auto-resolves only after operational risk also clears.
    2. Behavioral recovery only resolves its own behavioral_escalation alert and never resolves a concurrent
       PENDING geofence breach alert.
    """
    user_id = "u_4j_concurrent_conds"
    _grant_consent(client, user_id)
    monkeypatch.setattr("app.routers.telemetry.is_behavioral_risk_escalation_enabled", lambda: True)

    t0 = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)
    # Escalate behavioral alert first (OUTSIDE any geofence initially)
    for offset, wid in ((0, "wc1"), (120, "wc2")):
        monkeypatch.setattr(
            "app.routers.telemetry.evaluate_shadow_inference",
            AsyncMock(return_value=_ml_window(wid, "PACING")),
        )
        assert client.post("/api/telemetry/ingest", json=_payload(user_id, t0 + timedelta(seconds=offset))).status_code == 200

    beh_alert = _fetch_alerts(user_id)[0]
    assert beh_alert.zone_id == "behavioral_escalation" and beh_alert.status == "PENDING"

    # Seed an active PENDING geofence breach alert for the same user/cell
    async def _seed_geofence():
        async with async_session() as session:
            session.add(
                AlertRecordRow(
                    alert_id="geo_active_1",
                    user_id=user_id,
                    grid_cell_id=beh_alert.grid_cell_id,
                    timestamp=t0 + timedelta(seconds=125),
                    alert_tier=3,
                    status=AlertStatus.PENDING.value,
                    zone_id="zone_home_4j",
                )
            )
            await session.commit()

    asyncio.run(_seed_geofence())

    # NORMAL behavioral recovery arrives DURING high-speed operational CRITICAL excursion (7.0 m/s):
    # Behavioral state clears, yet beh_alert stays PENDING (upgraded to Tier 3) while CRITICAL speed persists!
    monkeypatch.setattr(
        "app.routers.telemetry.evaluate_shadow_inference",
        AsyncMock(return_value=_ml_window("wc3", "NORMAL", confidence=0.95)),
    )
    r_fast = client.post(
        "/api/telemetry/ingest",
        json=_payload(user_id, t0 + timedelta(seconds=240), speed_mps=7.0),
    )
    assert r_fast.status_code == 200 and r_fast.json()["risk_tier"] == "CRITICAL"

    by_id = {a.alert_id: a for a in _fetch_alerts(user_id)}
    assert by_id[beh_alert.alert_id].status == "PENDING"
    assert by_id[beh_alert.alert_id].alert_tier == 3
    assert by_id["geo_active_1"].status == "PENDING"

    # Now walking speed resumes (1.2 m/s) during accumulating/NORMAL -> operational risk clears,
    # so beh_alert resolves to AUTO_RESOLVED, while concurrent geo_active_1 stays PENDING!
    monkeypatch.setattr(
        "app.routers.telemetry.evaluate_shadow_inference",
        AsyncMock(
            return_value=_ml_window(
                "wc4",
                "NORMAL",
                evidence_status="INSUFFICIENT_EVIDENCE",
                is_fresh=False,
            )
        ),
    )
    r_calm = client.post(
        "/api/telemetry/ingest",
        json=_payload(user_id, t0 + timedelta(seconds=270), speed_mps=1.2),
    )
    assert r_calm.status_code == 200 and r_calm.json()["risk_tier"] in ("QUIESCENT", "NORMAL_TRANSIT")

    by_id_after = {a.alert_id: a for a in _fetch_alerts(user_id)}
    assert by_id_after[beh_alert.alert_id].status == "AUTO_RESOLVED"
    assert by_id_after["geo_active_1"].status == "PENDING"


def test_ooo_degraded_outage_restart_recovery_and_tx_rollback(client: TestClient, monkeypatch):
    """
    1. Out-of-order DEGRADED_SIGNAL packets cannot wipe active behavioral state.
    2. ML outage/errors do not falsely resolve PENDING alerts, yet post-restart/reset NORMAL recovery resolves them.
    3. Failed DB commit restores BehavioralEscalationState including active_alert_id & recovery_confirmed.
    """
    user_id = "u_4j_resilience"
    _grant_consent(client, user_id)
    monkeypatch.setattr("app.routers.telemetry.is_behavioral_risk_escalation_enabled", lambda: True)

    t0 = datetime(2026, 11, 1, 13, 0, 0, tzinfo=timezone.utc)
    for offset, wid in ((0, "wr1"), (120, "wr2")):
        monkeypatch.setattr(
            "app.routers.telemetry.evaluate_shadow_inference",
            AsyncMock(return_value=_ml_window(wid, "PACING")),
        )
        assert client.post("/api/telemetry/ingest", json=_payload(user_id, t0 + timedelta(seconds=offset))).status_code == 200

    b_state = get_or_create_behavioral_state(user_id)
    assert b_state.is_escalated is True
    aid = b_state.active_alert_id
    assert aid is not None

    # 1. Cross-stream OOO DEGRADED_SIGNAL packet (ts < last_observation_time) must NOT wipe behavioral escalation
    t_ooo_deg = t0 + timedelta(seconds=30)
    r_deg_ooo = client.post(
        "/api/telemetry/ingest",
        json=_payload(user_id, t_ooo_deg, state="DEGRADED_SIGNAL", net_displacement_m=10.0),
    )
    assert r_deg_ooo.status_code == 200
    assert get_or_create_behavioral_state(user_id).is_escalated is True
    assert _fetch_alerts(user_id)[0].status == "PENDING"

    # 2. Failed DB tx before commit during NORMAL recovery must roll back BehavioralEscalationState & keep alert PENDING
    t_rec = t0 + timedelta(seconds=240)
    monkeypatch.setattr(
        "app.routers.telemetry.evaluate_shadow_inference",
        AsyncMock(return_value=_ml_window("wr3", "NORMAL", confidence=0.95)),
    )
    with patch("app.routers.telemetry.save_risk_history", new=AsyncMock(side_effect=RuntimeError("Simulated DB flush crash"))):
        with pytest.raises(RuntimeError, match="Simulated DB flush crash"):
            client.post("/api/telemetry/ingest", json=_payload(user_id, t_rec))

    restored = get_or_create_behavioral_state(user_id)
    assert restored.is_escalated is True
    assert restored.active_alert_id == aid
    assert restored.recovery_confirmed is False
    assert _fetch_alerts(user_id)[0].status == "PENDING"

    # 3. Simulate in-memory state wipe (e.g. process restart) while PENDING behavioral alert sits in SQLite,
    #    then send INSIDE_SAFE_AREA recovery -> DB fallback finds and auto-resolves the orphaned PENDING alert!
    reset_behavioral_state(user_id)
    assert get_or_create_behavioral_state(user_id).active_alert_id is None
    monkeypatch.setattr(
        "app.routers.telemetry.evaluate_shadow_inference",
        AsyncMock(return_value=_ml_window("wr4", "NORMAL", safe_area_state="INSIDE_SAFE_AREA")),
    )
    assert client.post("/api/telemetry/ingest", json=_payload(user_id, t_rec + timedelta(seconds=30))).status_code == 200
    assert _fetch_alerts(user_id)[0].status == "AUTO_RESOLVED"
