"""
Batch 5 Regression Tests — Geofencing & Patient-Safety Reliability.

Verifies:
1. Initial outside telemetry & newly created zones while outside trigger debounced exit -> breach (not stuck OUTSIDE).
2. Multi-zone separation & deletion: exiting Company doesn't double-alert Home; deleting active zone promotes remaining OUTSIDE zone on next breach.
3. Overlapping safe zones: exiting inner zone while still inside outer zone clears inner cleanly without spurious EXIT_PENDING/alerts.
4. Safe-zone CRUD cleanup: soft-disable, permanent delete, and geometry edits resolve stuck PENDING alerts & clear/reset GeofenceStateRow while preserving DISMISSED_SAFE and rename continuity.
5. Dismissed breach persistence across H3 cell movement, preservation on re-entry/resolution, and fresh alert on a new departure episode.
6. Non-finite/negative/degraded GPS safety and WebSocket delivery failure isolation.
7. Polygon edge containment symmetry between ML geospatial boundary and backend state machine.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
from unittest.mock import AsyncMock, patch

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _BACKEND_DIR.parent
for p in (str(_BACKEND_DIR), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

from app.db import (
    AlertRecordRow,
    CellDismissalStateRow,
    ConsentRecordRow,
    GeofenceStateRow,
    PDRStateRow,
    RiskScoreHistoryRow,
    SafeZoneRow,
    WearableReadingRow,
    async_session,
    dispose_engine,
    init_db,
)
from app.main import app
from app.models import AlertStatus, BoundaryState, GeofenceEvaluationStatus
from app.state_machines.geofence_boundary import (
    calculate_signed_distance_to_zone,
    evaluate_patient_geofence_boundaries,
)
from ml.src.geofence import PolygonSafeArea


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
                AlertRecordRow,
                CellDismissalStateRow,
                ConsentRecordRow,
                GeofenceStateRow,
                PDRStateRow,
                RiskScoreHistoryRow,
                SafeZoneRow,
                WearableReadingRow,
            ):
                await session.execute(delete(model))
            await session.commit()

    asyncio.run(_clean())


def _grant_consent(client: TestClient, user_id: str) -> None:
    resp = client.post(
        "/api/consent/record",
        json={
            "user_id": user_id,
            "guardian_consent": {
                "granted": True,
                "granted_at": "2026-10-20T08:00:00Z",
                "guardian_id": "guardian_b5",
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    )
    assert resp.status_code == 200


def _create_circle(
    client: TestClient, user_id: str, name: str, lat: float, lng: float, radius_m: float
) -> str:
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
    assert resp.status_code == 201
    return resp.json()["zone_id"]


def _telemetry(
    user_id: str,
    lat: float,
    lng: float,
    ts: datetime,
    *,
    accuracy_m: float = 5.0,
) -> dict:
    return {
        "user_id": user_id,
        "timestamp": ts.isoformat(),
        "location": {"lat": lat, "lng": lng, "altitude_m": 25.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": accuracy_m,
            "speed_mps": 1.1,
            "heading_deg": 45.0,
            "battery_pct": 88,
        },
        "signal_status": {"state": "VALID"},
    }


def test_initial_outside_and_edge_jitter_behavior():
    with TestClient(app) as client:
        uid = "b5_init_out"
        _grant_consent(client, uid)
        zid = _create_circle(client, uid, "Home", 39.9000, 116.4000, 200.0)

        t0 = datetime(2026, 11, 1, 10, 0, 0, tzinfo=timezone.utc)
        # Reading 1: Starts 350m outside Home -> EXIT_PENDING (consec_outside == 1, no breach yet)
        r1 = asyncio.run(evaluate_patient_geofence_boundaries(uid, 39.9032, 116.4000, 5.0, t0))
        assert r1.zone_states[0]["state"] == BoundaryState.EXIT_PENDING.value
        assert r1.zone_states[0]["consecutive_outside"] == 1
        assert len(r1.alerts_triggered) == 0

        # Reading 2: Still outside (>15m buffer) -> BREACHED with 1 PENDING alert
        r2 = asyncio.run(
            evaluate_patient_geofence_boundaries(
                uid, 39.9035, 116.4000, 5.0, t0 + timedelta(seconds=15)
            )
        )
        assert r2.status == GeofenceEvaluationStatus.BREACH_ACTIVE
        assert r2.zone_states[0]["state"] == BoundaryState.BREACHED.value
        assert r2.zone_states[0]["zone_id"] == zid
        assert len(r2.alerts_triggered) == 1

    # Fresh user: initial jitter only ~5m past edge (<= 15m hysteresis) never false-breaches
    with TestClient(app) as client:
        uid2 = "b5_init_jitter"
        _grant_consent(client, uid2)
        _create_circle(client, uid2, "Home", 39.9000, 116.4000, 200.0)
        t0 = datetime(2026, 11, 1, 10, 5, 0, tzinfo=timezone.utc)
        # ~205m north -> 5m beyond 200m radius (< 15m hysteresis)
        j1 = asyncio.run(evaluate_patient_geofence_boundaries(uid2, 39.90185, 116.4000, 5.0, t0))
        j2 = asyncio.run(
            evaluate_patient_geofence_boundaries(
                uid2, 39.90186, 116.4000, 5.0, t0 + timedelta(seconds=10)
            )
        )
        assert j1.zone_states[0]["state"] == BoundaryState.EXIT_PENDING.value
        assert j2.zone_states[0]["state"] == BoundaryState.EXIT_PENDING.value
        assert len(j2.alerts_triggered) == 0


def test_multizone_exits_and_deletion_fallback_without_duplicate_alerts():
    with TestClient(app) as client:
        uid = "b5_multi_del"
        _grant_consent(client, uid)
        home_id = _create_circle(client, uid, "Home", 39.9000, 116.4000, 200.0)
        company_id = _create_circle(client, uid, "Company", 39.9500, 116.4500, 200.0)

        t0 = datetime(2026, 11, 2, 9, 0, 0, tzinfo=timezone.utc)
        # Start safely at Company (Home is OUTSIDE)
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9500, 116.4500, t0)).status_code == 200
        # Exit Company (2 consecutive readings outside both zones) -> ONLY Company should alert
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9550, 116.4500, t0 + timedelta(seconds=15))).status_code == 200
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9560, 116.4500, t0 + timedelta(seconds=30))).status_code == 200

        alerts = client.get(f"/api/alerts/user/{uid}").json()
        pending = [a for a in alerts if a["status"] == "PENDING"]
        assert len(pending) == 1
        assert pending[0]["zone_id"] == company_id

        # Delete Company permanently while patient is still away from Home -> Company alert resolves
        del_res = client.delete(f"/api/safe-zones/{uid}/{company_id}?permanent=true")
        assert del_res.status_code == 200
        after_del = client.get(f"/api/alerts/user/{uid}").json()
        assert all(a["status"] == "AUTO_RESOLVED" for a in after_del)

        # Next 2 outside telemetry readings now evaluate against remaining Home zone -> breach Home!
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9570, 116.4500, t0 + timedelta(seconds=45))).status_code == 200
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9580, 116.4500, t0 + timedelta(seconds=60))).status_code == 200

        alerts2 = client.get(f"/api/alerts/user/{uid}").json()
        pending2 = [a for a in alerts2 if a["status"] == "PENDING"]
        assert len(pending2) == 1
        assert pending2[0]["zone_id"] == home_id


def test_overlapping_zones_clean_outer_protection():
    with TestClient(app) as client:
        uid = "b5_overlap"
        _grant_consent(client, uid)
        inner_id = _create_circle(client, uid, "House", 39.9000, 116.4000, 100.0)
        outer_id = _create_circle(client, uid, "Yard", 39.9000, 116.4000, 300.0)

        t0 = datetime(2026, 11, 3, 10, 0, 0, tzinfo=timezone.utc)
        # Inside both zones
        r1 = asyncio.run(evaluate_patient_geofence_boundaries(uid, 39.9000, 116.4000, 5.0, t0))
        assert all(z["state"] == BoundaryState.INSIDE.value for z in r1.zone_states)

        # Move to ~180m north: outside House (100m), still inside Yard (300m)
        r2 = asyncio.run(
            evaluate_patient_geofence_boundaries(
                uid, 39.9016, 116.4000, 5.0, t0 + timedelta(seconds=15)
            )
        )
        by_id = {z["zone_id"]: z for z in r2.zone_states}
        assert by_id[inner_id]["state"] == BoundaryState.OUTSIDE.value
        assert by_id[outer_id]["state"] == BoundaryState.INSIDE.value
        assert len(r2.alerts_triggered) == 0

        # Exit Yard too (~400m north, 2 readings) -> Yard alerts
        asyncio.run(evaluate_patient_geofence_boundaries(uid, 39.9036, 116.4000, 5.0, t0 + timedelta(seconds=30)))
        r4 = asyncio.run(evaluate_patient_geofence_boundaries(uid, 39.9038, 116.4000, 5.0, t0 + timedelta(seconds=45)))
        assert r4.status == GeofenceEvaluationStatus.BREACH_ACTIVE
        assert len(r4.alerts_triggered) == 1
        assert r4.alerts_triggered[0].zone_id == outer_id


def test_crud_update_disable_preserves_rename_and_resolves_geometry_or_disable():
    with TestClient(app) as client:
        uid = "b5_crud_clean"
        _grant_consent(client, uid)
        zid = _create_circle(client, uid, "Home", 39.9000, 116.4000, 200.0)
        t0 = datetime(2026, 11, 4, 10, 0, 0, tzinfo=timezone.utc)

        # Breach Home
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9000, 116.4000, t0)).status_code == 200
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9040, 116.4000, t0 + timedelta(seconds=15))).status_code == 200
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9045, 116.4000, t0 + timedelta(seconds=30))).status_code == 200

        # Renaming safe zone preserves ongoing PENDING alert
        ren = client.put(f"/api/safe-zones/{uid}/{zid}", json={"name": "Primary Residence"})
        assert ren.status_code == 200
        assert len([a for a in client.get(f"/api/alerts/user/{uid}").json() if a["status"] == "PENDING"]) == 1

        # Expanding radius to cover patient resolves PENDING breach & resets stale counters
        with patch("app.routers.safe_zones._push_pending_ws_alerts_safe", new_callable=AsyncMock) as mock_ws:
            exp = client.put(f"/api/safe-zones/{uid}/{zid}", json={"radius_m": 1000.0})
            assert exp.status_code == 200
            assert mock_ws.called
        alerts_after_expand = client.get(f"/api/alerts/user/{uid}").json()
        assert len(alerts_after_expand) == 1
        assert alerts_after_expand[0]["status"] == "AUTO_RESOLVED"

        # Telemetry inside expanded zone is cleanly INSIDE
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9045, 116.4000, t0 + timedelta(seconds=45))).status_code == 200

        # Breach again outside 1000m, then soft-disable -> resolves PENDING alert cleanly
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9200, 116.4000, t0 + timedelta(seconds=60))).status_code == 200
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9210, 116.4000, t0 + timedelta(seconds=75))).status_code == 200
        assert len([a for a in client.get(f"/api/alerts/user/{uid}").json() if a["status"] == "PENDING"]) == 1

        dis = client.delete(f"/api/safe-zones/{uid}/{zid}")
        assert dis.status_code == 200
        assert len([a for a in client.get(f"/api/alerts/user/{uid}").json() if a["status"] == "PENDING"]) == 0


def test_dismissed_breach_suppression_reentry_and_new_exit():
    with TestClient(app) as client:
        uid = "b5_dismiss_reentry"
        _grant_consent(client, uid)
        _create_circle(client, uid, "Home", 39.9000, 116.4000, 200.0)
        t0 = datetime(2026, 11, 5, 10, 0, 0, tzinfo=timezone.utc)

        # Trigger breach #1
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9000, 116.4000, t0)).status_code == 200
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9050, 116.4000, t0 + timedelta(seconds=15))).status_code == 200
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9060, 116.4000, t0 + timedelta(seconds=30))).status_code == 200

        alerts1 = client.get(f"/api/alerts/user/{uid}").json()
        assert len(alerts1) == 1
        a1_id = alerts1[0]["alert_id"]
        assert client.post(f"/api/alerts/{a1_id}/dismiss").status_code == 200

        # Continue moving across distant cells -> DISMISSED_SAFE preserved, ZERO duplicate alerts
        for i, offset in enumerate((0.012, 0.018, 0.025), start=1):
            assert client.post(
                "/api/telemetry/ingest",
                json=_telemetry(uid, 39.9000 + offset, 116.4000, t0 + timedelta(seconds=30 + 15 * i)),
            ).status_code == 200
        alerts2 = client.get(f"/api/alerts/user/{uid}").json()
        assert len(alerts2) == 1
        assert alerts2[0]["alert_id"] == a1_id
        assert alerts2[0]["status"] == "DISMISSED_SAFE"

        # Confirmed re-entry (2 readings inside) preserves DISMISSED_SAFE audit and resets state
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9000, 116.4000, t0 + timedelta(seconds=100))).status_code == 200
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9001, 116.4000, t0 + timedelta(seconds=115))).status_code == 200
        alerts3 = client.get(f"/api/alerts/user/{uid}").json()
        assert len(alerts3) == 1
        assert alerts3[0]["status"] == "DISMISSED_SAFE"

        # Second departure creates a fresh PENDING alert
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9060, 116.4000, t0 + timedelta(seconds=130))).status_code == 200
        assert client.post("/api/telemetry/ingest", json=_telemetry(uid, 39.9070, 116.4000, t0 + timedelta(seconds=145))).status_code == 200
        alerts4 = client.get(f"/api/alerts/user/{uid}").json()
        pending4 = [a for a in alerts4 if a["status"] == "PENDING"]
        assert len(pending4) == 1
        assert pending4[0]["alert_id"] != a1_id


def test_nan_gps_and_ws_failure_do_not_corrupt_persisted_state():
    with TestClient(app) as client:
        uid = "b5_nan_ws"
        _grant_consent(client, uid)
        _create_circle(client, uid, "Home", 39.9000, 116.4000, 200.0)
        t0 = datetime(2026, 11, 6, 10, 0, 0, tzinfo=timezone.utc)

        # NaN / negative accuracy must fail closed as INSUFFICIENT_GPS
        nan_res = asyncio.run(evaluate_patient_geofence_boundaries(uid, 39.95, 116.45, float("nan"), t0))
        neg_res = asyncio.run(evaluate_patient_geofence_boundaries(uid, 39.95, 116.45, -1.0, t0))
        oob_res = asyncio.run(evaluate_patient_geofence_boundaries(uid, 95.0, 116.45, 5.0, t0))
        assert nan_res.status == GeofenceEvaluationStatus.INSUFFICIENT_GPS
        assert neg_res.status == GeofenceEvaluationStatus.INSUFFICIENT_GPS
        assert oob_res.status == GeofenceEvaluationStatus.INSUFFICIENT_GPS

        # WebSocket push exception must not rollback or crash committed geofence state
        asyncio.run(evaluate_patient_geofence_boundaries(uid, 39.9000, 116.4000, 5.0, t0))
        asyncio.run(evaluate_patient_geofence_boundaries(uid, 39.9050, 116.4000, 5.0, t0 + timedelta(seconds=10)))
        with patch("app.state_machines.geofence_boundary.push_alert_update", side_effect=RuntimeError("ws down")):
            breach_res = asyncio.run(
                evaluate_patient_geofence_boundaries(uid, 39.9060, 116.4000, 5.0, t0 + timedelta(seconds=20))
            )
        assert breach_res.status == GeofenceEvaluationStatus.BREACH_ACTIVE
        assert len(breach_res.alerts_triggered) == 1
        assert len(client.get(f"/api/alerts/user/{uid}").json()) == 1


def test_polygon_edge_symmetry_with_state_machine():
    poly = PolygonSafeArea(
        name="Square Zone",
        vertices=[
            (39.890, 116.390),
            (39.910, 116.390),
            (39.910, 116.410),
            (39.890, 116.410),
        ],
    )
    # Bottom edge point matches signed_dist <= 0 and contains() == True
    assert poly.contains(39.890, 116.400) is True
    assert calculate_signed_distance_to_zone(poly, 39.890, 116.400) <= 0.0
    # Top edge point
    assert poly.contains(39.910, 116.400) is True
    # NaN coordinate safely returns False
    assert poly.contains(float("nan"), 116.400) is False
