"""
Batch 4K Regression Tests: Telemetry-to-Dashboard Data Consistency.

Verifies:
1. /api/risk-history/{user_id} matches the latest accepted backend telemetry output
   (score, tier, sensor_metrics, wearable_metrics, location, polling_instruction,
   explainability, and CARRIED_FORWARD provenance), and rejects duplicate/OOO pollution.
2. /api/wearable/{user_id}/latest reports exact freshness (`is_stale` / `age_seconds`),
   deterministic tie-breaking, and strict user scoping without leaking across users.
3. Dead/broken WebSocket clients in _risk_connections / _alert_connections are pruned safely
   and never block live updates to active caregiver tabs or fail telemetry ingest.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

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
    PDRStateRow,
    RiskScoreHistoryRow,
    WearableReadingRow,
    async_session,
    dispose_engine,
    init_db,
)
from app.main import app
from app.websocket import risk_stream as ws_mod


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
            await session.execute(delete(CellDismissalStateRow))
            await session.execute(delete(PDRStateRow))
            await session.execute(delete(ConsentRecordRow))
            await session.commit()

    asyncio.run(_wipe())
    ws_mod._risk_connections.clear()
    ws_mod._alert_connections.clear()
    yield
    ws_mod._risk_connections.clear()
    ws_mod._alert_connections.clear()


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
                "guardian_id": "guardian_4k",
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    )
    assert r.status_code == 200


def _telemetry(
    user_id: str,
    ts: datetime,
    *,
    lat: float = 39.9800,
    lng: float = 116.3100,
    speed_mps: float = 1.2,
    battery_pct: int = 84,
    hr_bpm: int | None = 74,
) -> dict:
    body = {
        "user_id": user_id,
        "timestamp": ts.isoformat(),
        "location": {"lat": lat, "lng": lng, "altitude_m": 20.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": 4.5,
            "speed_mps": speed_mps,
            "heading_deg": 90.0,
            "activity_type": "WALKING",
            "battery_pct": battery_pct,
        },
        "signal_status": {"state": "VALID", "degraded_since": None},
    }
    if hr_bpm is not None:
        body["wearable_metrics"] = {
            "heart_rate_bpm": hr_bpm,
            "timestamp": ts.isoformat(),
            "wear_state": "ON_WRIST",
            "sensor_status": "BLE_WEARABLE_DEVICE",
        }
    return body


def test_risk_history_wearable_and_stale_ooo_consistency(client: TestClient, monkeypatch):
    """
    Dashboard REST history (/api/risk-history) and wearable (/api/wearable/latest) stay consistent
    with the latest accepted ingest output, preserve CARRIED_FORWARD provenance, flag >60s old
    wearables as stale, and ignore duplicate / OOO telemetry.
    """
    user_id = "u_4k_consistency"
    other_user = "u_4k_other"
    _grant_consent(client, user_id)
    _grant_consent(client, other_user)

    now = datetime.now(timezone.utc)
    t_old_accepted = now - timedelta(seconds=120)
    t_latest = now - timedelta(seconds=5)
    t_stale_ooo = now - timedelta(seconds=60)

    # 1. Accepted older reading (carried-forward ML eval, old wearable > 60s)
    monkeypatch.setattr(
        "app.routers.telemetry.evaluate_shadow_inference",
        AsyncMock(
            return_value={
                "engine_status": "ACTIVE",
                "evidence_status": "CARRIED_FORWARD",
                "evaluation_status": "CARRIED_FORWARD",
                "is_fresh_evaluation": False,
                "is_carried_forward": True,
                "calibrated_probability": 0.62,
                "source_window_id": "win_4k_0",
            }
        ),
    )
    r1 = client.post(
        "/api/telemetry/ingest",
        json=_telemetry(user_id, t_old_accepted, speed_mps=1.1, battery_pct=88, hr_bpm=71),
    )
    assert r1.status_code == 200

    # When only t_old_accepted (120s old) exists, /api/wearable/{user_id}/latest reports is_stale=True
    w_stale = client.get(f"/api/wearable/{user_id}/latest").json()
    assert w_stale["status"] == "SUCCESS"
    assert w_stale["is_stale"] is True
    assert w_stale["age_seconds"] >= 115.0

    # Other user must have NO_DATA (no cross-user leak)
    assert client.get(f"/api/wearable/{other_user}/latest").json()["status"] == "NO_DATA"

    # 2. Accepted latest reading (fresh WINDOW_EVALUATED + high speed CRITICAL + HR 96)
    monkeypatch.setattr(
        "app.routers.telemetry.evaluate_shadow_inference",
        AsyncMock(
            return_value={
                "engine_status": "ACTIVE",
                "evidence_status": "WINDOW_EVALUATED",
                "evaluation_status": "WINDOW_EVALUATED",
                "is_fresh_evaluation": True,
                "is_carried_forward": False,
                "calibrated_probability": 0.25,
                "source_window_id": "win_4k_1",
            }
        ),
    )
    r2 = client.post(
        "/api/telemetry/ingest",
        json=_telemetry(user_id, t_latest, lat=39.9825, lng=116.3125, speed_mps=7.0, battery_pct=80, hr_bpm=96),
    )
    assert r2.status_code == 200
    d2 = r2.json()

    # 3. Duplicate and out-of-order packets must NOT overwrite latest history or wearable
    assert (
        client.post(
            "/api/telemetry/ingest",
            json=_telemetry(user_id, t_latest, lat=39.9899, lng=116.3199, speed_mps=0.5, battery_pct=10, hr_bpm=55),
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/telemetry/ingest",
            json=_telemetry(user_id, t_stale_ooo, lat=39.9899, lng=116.3199, speed_mps=0.5, battery_pct=10, hr_bpm=52),
        ).status_code
        == 200
    )

    hist = client.get(f"/api/risk-history/{user_id}").json()
    assert len(hist) == 2
    assert hist[0]["ml_evaluation"]["is_carried_forward"] is True
    assert hist[0]["ml_evaluation"]["is_fresh_evaluation"] is False

    latest_hist = hist[-1]
    assert latest_hist["risk_score"] == d2["risk_score"]
    assert latest_hist["risk_tier"] == d2["risk_tier"]
    assert latest_hist["location"]["lat"] == pytest.approx(39.9825)
    assert latest_hist["sensor_metrics"]["battery_pct"] == 80
    assert latest_hist["wearable_metrics"]["heart_rate_bpm"] == 96
    assert latest_hist["polling_instruction"]["mode"] == d2["polling_instruction"]["mode"]
    assert latest_hist["ml_evaluation"]["is_fresh_evaluation"] is True

    w_latest = client.get(f"/api/wearable/{user_id}/latest").json()
    assert w_latest["status"] == "SUCCESS"
    assert w_latest["is_stale"] is False
    assert w_latest["reading"]["heart_rate_bpm"] == 96


def test_dead_websocket_client_does_not_block_live_dashboard_fanout(client: TestClient):
    """
    A dead/broken WebSocket client registered for user_id must be pruned cleanly during
    push_risk_update / push_alert_update without dropping broadcasts to healthy clients
    or raising HTTP 500 during telemetry ingest.
    """
    user_id = "u_4k_ws_resilience"
    _grant_consent(client, user_id)

    class _DeadWs:
        async def send_json(self, _payload):
            raise RuntimeError("broken pipe")

    dead_risk = _DeadWs()
    dead_alert = _DeadWs()
    ws_mod._risk_connections.setdefault(user_id, []).append(dead_risk)
    ws_mod._alert_connections.setdefault(user_id, []).append(dead_alert)

    with client.websocket_connect(f"/ws/risk/{user_id}") as risk_ws, client.websocket_connect(
        f"/ws/alerts/{user_id}"
    ) as alert_ws:
        # Ingest CRITICAL speed telemetry -> triggers both /ws/risk and /ws/alerts fanout
        r = client.post(
            "/api/telemetry/ingest",
            json=_telemetry(user_id, datetime.now(timezone.utc), speed_mps=7.2, hr_bpm=88),
        )
        assert r.status_code == 200
        risk_msg = risk_ws.receive_json()
        alert_msg = alert_ws.receive_json()
        assert risk_msg["user_id"] == user_id
        assert risk_msg["risk_tier"] == "CRITICAL"
        assert alert_msg["user_id"] == user_id
        assert alert_msg["status"] == "PENDING"

    assert dead_risk not in ws_mod._risk_connections.get(user_id, [])
    assert dead_alert not in ws_mod._alert_connections.get(user_id, [])
