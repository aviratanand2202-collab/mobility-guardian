"""
Batch 4I Regression Tests — Stale / Duplicate / Out-of-Order Telemetry Side-Effect Integrity.

Covers all 15 end-to-end invariants:
1. First accepted event.
2. Newer accepted event.
3. Exact duplicate request repeated multiple times (UTC and offset equivalents).
4. Older out-of-order event after a newer accepted event.
5. Same timestamp with different payload under strict monotonic timestamp identity.
6. Concurrent duplicate ingestion (single persisted wearable/history/alert and single WS push).
7. WearableReadingRow counts, deduplication, and 422 pre-persistence guard.
8. RiskScoreHistoryRow counts and /api/risk-history integrity.
9. HR baseline (/latest, /history, load_user_baseline_from_db) integrity + wall-clock freshness.
10. WebSocket /ws/risk and /ws/alerts message counts and payloads.
11. Behavioral, geofence, group-separation, loop, and PDR state preservation.
12. Accepted accumulating and carried-forward inference history + /ws/risk notifications.
13. Partial failure during final persistence rolling back cleanly and retrying once.
14. Independent users and independent VALID vs DEGRADED_SIGNAL stream ordering.
15. Legitimate historical wearable timestamps accepted once on new telemetry + ConsentRecord migration.
"""
import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from unittest.mock import AsyncMock, patch

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))
_REPO_ROOT = _BACKEND_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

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
from app.models import TelemetryPayload
from app.routers import telemetry as telemetry_router
from app.state_machines.behavioral_escalation import (
    get_or_create_behavioral_state,
    reset_behavioral_state,
)
from ml.src.heart_rate import compute_baseline_from_observations, load_user_baseline_from_db


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean_tables():
    reset_behavioral_state()

    async def _clean():
        async with app_db.async_session() as session:
            await session.execute(delete(WearableReadingRow))
            await session.execute(delete(RiskScoreHistoryRow))
            await session.execute(delete(AlertRecordRow))
            await session.execute(delete(CellDismissalStateRow))
            await session.execute(delete(PDRStateRow))
            await session.execute(delete(GeofenceStateRow))
            await session.execute(delete(LoopStateRow))
            await session.execute(delete(GroupSeparationStateRow))
            await session.execute(delete(CompanionSessionRow))
            await session.execute(delete(SafeZoneRow))
            await session.execute(delete(ConsentRecordRow))
            await session.commit()

    asyncio.run(_clean())
    yield
    reset_behavioral_state()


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
                "guardian_id": "guardian_4i",
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    )
    assert resp.status_code == 200


def _valid_payload(
    user_id: str,
    ts: datetime | str,
    *,
    lat: float = 39.9800,
    lng: float = 116.3100,
    speed_mps: float = 1.0,
    hr_bpm: int | None = None,
    wear_ts: datetime | str | None = None,
    wear_state: str = "ON_WRIST",
) -> dict:
    ts_str = ts.isoformat() if isinstance(ts, datetime) else ts
    payload = {
        "user_id": user_id,
        "timestamp": ts_str,
        "location": {"lat": lat, "lng": lng, "altitude_m": 20.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": 4.5,
            "speed_mps": speed_mps,
            "heading_deg": 90.0,
            "activity_type": "WALKING",
            "battery_pct": 85,
        },
        "signal_status": {"state": "VALID"},
    }
    if hr_bpm is not None:
        w_ts = wear_ts.isoformat() if isinstance(wear_ts, datetime) else (wear_ts or ts_str)
        payload["wearable_metrics"] = {
            "heart_rate_bpm": hr_bpm,
            "timestamp": w_ts,
            "wear_state": wear_state,
            "sensor_status": "ACCURACY_HIGH",
        }
    return payload


def _degraded_payload(
    user_id: str,
    ts: datetime | str,
    *,
    net_displacement_m: float = 30.0,
    include_imu: bool = True,
    hr_bpm: int | None = None,
) -> dict:
    ts_str = ts.isoformat() if isinstance(ts, datetime) else ts
    payload = {
        "user_id": user_id,
        "timestamp": ts_str,
        "location": {"lat": 39.9800, "lng": 116.3100, "altitude_m": 20.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": 28.0,
            "speed_mps": 0.3,
            "heading_deg": 90.0,
            "activity_type": "WALKING",
            "battery_pct": 80,
        },
        "signal_status": {
            "state": "DEGRADED_SIGNAL",
            "degraded_since": ts_str,
        },
    }
    if include_imu:
        payload["imu_metrics"] = {
            "step_count_since_last_gps": 40,
            "net_displacement_m": net_displacement_m,
            "pdr_tier_state": "INDOOR_PACING",
        }
    if hr_bpm is not None:
        payload["wearable_metrics"] = {
            "heart_rate_bpm": hr_bpm,
            "timestamp": ts_str,
            "wear_state": "ON_WRIST",
            "sensor_status": "ACCURACY_HIGH",
        }
    return payload


async def _fetch_rows(user_id: str) -> dict:
    async with app_db.async_session() as session:
        wearables = (
            await session.execute(
                select(WearableReadingRow)
                .where(WearableReadingRow.user_id == user_id)
                .order_by(WearableReadingRow.timestamp.asc(), WearableReadingRow.id.asc())
            )
        ).scalars().all()
        history = (
            await session.execute(
                select(RiskScoreHistoryRow)
                .where(RiskScoreHistoryRow.user_id == user_id)
                .order_by(RiskScoreHistoryRow.timestamp.asc(), RiskScoreHistoryRow.id.asc())
            )
        ).scalars().all()
        alerts = (
            await session.execute(
                select(AlertRecordRow)
                .where(AlertRecordRow.user_id == user_id)
                .order_by(AlertRecordRow.timestamp.asc())
            )
        ).scalars().all()
        consent = (
            await session.execute(
                select(ConsentRecordRow).where(ConsentRecordRow.user_id == user_id)
            )
        ).scalar_one_or_none()
    return {
        "wearables": wearables,
        "history": history,
        "alerts": alerts,
        "consent": consent,
    }


def test_first_newer_duplicate_out_of_order_and_conflicting_same_ts(client: TestClient):
    """
    Covers requirements 1–5, 7, 8, 10:
    - First event creates 1 wearable, 1 history, 1 alert (when CRITICAL), 1 /ws/risk, 1 /ws/alerts.
    - Exact duplicate repeated 3x (including +05:30 offset equivalent) adds ZERO rows & ZERO WS frames,
      returning bit-for-bit identical RiskScoreOutput.
    - Same timestamp with different payload keeps strict monotonic timestamp identity without mutating DB/WS.
    - Older out-of-order event creates ZERO wearable, history, alert rows and ZERO WS frames.
    - Strictly newer event advances watermark, adds 1 wearable, 1 history, and 1 /ws/risk frame.
    """
    user_id = "user_4i_lifecycle"
    _grant_consent(client, user_id)

    t1 = datetime(2026, 10, 20, 12, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 20, 12, 1, 0, tzinfo=timezone.utc)
    t0_old = datetime(2026, 10, 20, 11, 59, 0, tzinfo=timezone.utc)

    p1 = _valid_payload(user_id, t1, speed_mps=7.0, hr_bpm=82)

    with client.websocket_connect(f"/ws/risk/{user_id}") as ws_risk, client.websocket_connect(
        f"/ws/alerts/{user_id}"
    ) as ws_alerts:
        # 1. First accepted event (CRITICAL + wearable)
        r1 = client.post("/api/telemetry/ingest", json=p1)
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["risk_tier"] == "CRITICAL"

        ws_r1 = ws_risk.receive_json()
        ws_a1 = ws_alerts.receive_json()
        assert ws_r1["risk_tier"] == "CRITICAL"
        assert ws_a1["status"] == "PENDING"

        # 2. Exact duplicate x2 + timezone-offset equivalent (+05:30 for same UTC instant t1)
        t1_ist = t1.astimezone(timezone(timedelta(hours=5, minutes=30)))
        p1_ist = _valid_payload(user_id, t1_ist, speed_mps=7.0, hr_bpm=82)
        for dup_payload in (p1, p1, p1_ist):
            r_dup = client.post("/api/telemetry/ingest", json=dup_payload)
            assert r_dup.status_code == 200
            d_dup = r_dup.json()
            assert d_dup["risk_tier"] == d1["risk_tier"]
            assert d_dup["risk_score"] == d1["risk_score"]
            assert d_dup["polling_tier"] == d1["polling_tier"]
            assert d_dup["wearable_metrics"]["heart_rate_bpm"] == 82

        # 3. Same timestamp t1 with different payload (different speed + extreme HR) -> ignored cleanly
        p1_conflicting = _valid_payload(user_id, t1, speed_mps=0.5, hr_bpm=195)
        r_conflict = client.post("/api/telemetry/ingest", json=p1_conflicting)
        assert r_conflict.status_code == 200
        # Preserves authoritative accepted result for t1 rather than mutating history/wearable
        assert r_conflict.json()["risk_tier"] == "CRITICAL"

        # 4. Out-of-order older packet (t0_old < t1) in a DIFFERENT H3 cell with high speed + HR
        #    MUST NOT create a new alert, wearable, history row, or WS push!
        p_old = _valid_payload(
            user_id, t0_old, lat=39.9950, lng=116.3300, speed_mps=7.5, hr_bpm=190
        )
        r_old = client.post("/api/telemetry/ingest", json=p_old)
        assert r_old.status_code == 200
        assert r_old.json()["risk_tier"] == "CRITICAL"

        mid = asyncio.run(_fetch_rows(user_id))
        assert len(mid["wearables"]) == 1
        assert mid["wearables"][0].heart_rate_bpm == 82
        assert len(mid["history"]) == 1
        assert len(mid["alerts"]) == 1

        # 5. Strictly newer event (t2 > t1) IS accepted -> 2nd risk WS frame + 2nd history + 2nd wearable
        p2 = _valid_payload(user_id, t2, speed_mps=0.8, hr_bpm=76)
        r2 = client.post("/api/telemetry/ingest", json=p2)
        assert r2.status_code == 200
        assert r2.json()["risk_tier"] == "QUIESCENT"

        ws_r2 = ws_risk.receive_json()
        assert ws_r2["risk_tier"] == "QUIESCENT"
        assert datetime.fromisoformat(ws_r2["timestamp"].replace("Z", "+00:00")) == t2

    # Ensure only the 2 valid risk messages and 1 alert message were ever sent
    final = asyncio.run(_fetch_rows(user_id))
    assert len(final["wearables"]) == 2
    assert [w.heart_rate_bpm for w in final["wearables"]] == [82, 76]
    assert len(final["history"]) == 2
    assert len(final["alerts"]) == 1
    assert final["consent"].last_valid_evaluated_at.replace(tzinfo=timezone.utc) == t2


def test_concurrent_duplicate_ingestion_single_side_effect_and_ws_broadcast(client: TestClient):
    """Requirement 6: Concurrent duplicate POST/ingest calls create exactly 1 wearable, 1 history, 1 alert, 1 WS push."""
    user_id = "user_4i_concurrent_dup"
    _grant_consent(client, user_id)

    t1 = datetime(2026, 10, 20, 12, 10, 0, tzinfo=timezone.utc)
    payload_model = TelemetryPayload(
        **_valid_payload(user_id, t1, speed_mps=7.0, hr_bpm=88)
    )

    risk_ws_calls = []
    alert_ws_calls = []

    async def _cap_risk(uid, data):
        risk_ws_calls.append((uid, data))

    async def _cap_alert(uid, data):
        alert_ws_calls.append((uid, data))

    async def _run_concurrent():
        with (
            patch.object(telemetry_router, "push_risk_update", side_effect=_cap_risk),
            patch.object(telemetry_router, "push_alert_update", side_effect=_cap_alert),
        ):
            return await asyncio.gather(
                *[telemetry_router.ingest_telemetry(payload_model) for _ in range(5)]
            )

    outputs = asyncio.run(_run_concurrent())
    assert len(outputs) == 5
    serialized = [o.model_dump(mode="json") for o in outputs]
    assert all(s == serialized[0] for s in serialized)

    assert len(risk_ws_calls) == 1
    assert len(alert_ws_calls) == 1

    rows = asyncio.run(_fetch_rows(user_id))
    assert len(rows["wearables"]) == 1
    assert len(rows["history"]) == 1
    assert len(rows["alerts"]) == 1


def test_wearable_422_precheck_cached_dedup_hr_baseline_and_wall_clock_freshness(
    client: TestClient,
    tmp_path: Path,
    monkeypatch,
):
    """
    Covers requirements 7, 9, 15:
    - DEGRADED_SIGNAL missing imu_metrics (422) does not persist wearable_metrics.
    - Rejected duplicate / out-of-order telemetry does not contaminate /latest, /history, or HR baseline.
    - Cached identical wearable_metrics.timestamp resent inside newer GPS packets cannot inflate baseline >= 10.
    - Distinct historical wearable timestamps accepted with new telemetry preserve wall-clock is_stale & /latest order.
    """
    user_id = "user_4i_wearable_baseline"
    _grant_consent(client, user_id)

    # 1. Invalid 422 DEGRADED_SIGNAL carrying wearable_metrics must NOT persist a WearableReadingRow
    t_bad = datetime(2026, 10, 20, 13, 0, 0, tzinfo=timezone.utc)
    bad_deg = _degraded_payload(user_id, t_bad, include_imu=False, hr_bpm=140)
    r_bad = client.post("/api/telemetry/ingest", json=bad_deg)
    assert r_bad.status_code == 422
    assert len(asyncio.run(_fetch_rows(user_id))["wearables"]) == 0

    # 2. Send 12 accepted VALID packets that ALL carry a frozen cached wearable timestamp (hr=155 at t_cached)
    t_cached = datetime.now(timezone.utc) - timedelta(seconds=10)
    base_gps = t_cached
    for idx in range(12):
        r_ok = client.post(
            "/api/telemetry/ingest",
            json=_valid_payload(
                user_id,
                base_gps + timedelta(seconds=idx + 1),
                hr_bpm=155,
                wear_ts=t_cached,
            ),
        )
        assert r_ok.status_code == 200

    # Cached wearable timestamp must appear ONCE, so baseline threshold (>= 10 samples) is NOT falsely satisfied
    rows_after_cached = asyncio.run(_fetch_rows(user_id))
    assert len(rows_after_cached["wearables"]) == 1
    assert len(rows_after_cached["history"]) == 12

    baseline_res = compute_baseline_from_observations(
        [
            {"heart_rate_bpm": r.heart_rate_bpm, "wear_state": r.wear_state}
            for r in rows_after_cached["wearables"]
        ]
    )
    assert baseline_res is None

    # 3. Now send 9 distinct newer wearable samples + 1 legitimate missed historical backfill timestamp
    t_backfill = t_cached - timedelta(minutes=15)
    gps_next = base_gps + timedelta(seconds=20)
    r_bf = client.post(
        "/api/telemetry/ingest",
        json=_valid_payload(user_id, gps_next, hr_bpm=68, wear_ts=t_backfill),
    )
    assert r_bf.status_code == 200

    for idx in range(9):
        wt = t_cached + timedelta(seconds=idx + 1)
        gt = gps_next + timedelta(seconds=idx + 1)
        assert (
            client.post(
                "/api/telemetry/ingest",
                json=_valid_payload(user_id, gt, hr_bpm=70 + idx, wear_ts=wt),
            ).status_code
            == 200
        )

    # 11 distinct valid wearable samples -> /latest keeps newest timestamp, /history has 11, stale baseline intact
    latest_resp = client.get(f"/api/wearable/{user_id}/latest")
    assert latest_resp.status_code == 200
    latest_json = latest_resp.json()
    assert latest_json["status"] == "SUCCESS"
    assert latest_json["reading"]["heart_rate_bpm"] == 78  # 70 + 8 (newest wear_ts), NOT t_backfill!
    assert latest_json["is_stale"] is False

    hist_resp = client.get(f"/api/wearable/{user_id}/history?limit=50")
    assert hist_resp.status_code == 200
    assert len(hist_resp.json()) == 11

    # Sync load_user_baseline_from_db test via current DATABASE_PATH env/module DB
    baseline_db = load_user_baseline_from_db(user_id, db_path=str(app_db._DB_PATH))
    assert baseline_db is not None
    assert baseline_db[2] == 11

    # 4. Wall-clock freshness preserved for historical timestamps (> 60s old -> is_stale=True)
    stale_user = "user_4i_wall_clock_stale"
    _grant_consent(client, stale_user)
    old_wall_ts = datetime.now(timezone.utc) - timedelta(minutes=10)
    assert (
        client.post(
            "/api/telemetry/ingest",
            json=_valid_payload(stale_user, old_wall_ts, hr_bpm=72),
        ).status_code
        == 200
    )
    stale_latest = client.get(f"/api/wearable/{stale_user}/latest").json()
    assert stale_latest["status"] == "SUCCESS"
    assert stale_latest["is_stale"] is True
    assert stale_latest["age_seconds"] >= 590.0


def test_state_machines_geofence_loop_group_and_pdr_preserved_on_duplicate_and_ooo(
    client: TestClient,
    monkeypatch,
):
    """
    Requirement 11 & 14:
    Pipeline-level duplicate/out-of-order rejection preserves geofence, loop, group-separation,
    behavioral, and independent DEGRADED_SIGNAL vs VALID stream state without partial mutations.
    """
    user_id = "user_4i_sm_preserve"
    _grant_consent(client, user_id)

    # Create enabled Home safe zone and active companion session
    z_resp = client.post(
        f"/api/safe-zones/{user_id}",
        json={
            "name": "Home",
            "geometry_type": "circle",
            "center_lat": 39.9800,
            "center_lng": 116.3100,
            "radius_m": 100.0,
            "is_enabled": True,
        },
    )
    assert z_resp.status_code == 201
    zone_id = z_resp.json()["zone_id"]

    now = datetime.now(timezone.utc)
    asyncio.run(
        _seed_companion_session(
            user_id,
            comp_lat=39.9800,
            comp_lng=116.3100,
            comp_ts=now,
        )
    )

    monkeypatch.setattr("app.routers.telemetry.is_behavioral_risk_escalation_enabled", lambda: True)
    monkeypatch.setattr(
        "app.routers.telemetry.evaluate_shadow_inference",
        AsyncMock(
            return_value={
                "engine_status": "ACTIVE",
                "evidence_status": "WINDOW_EVALUATED",
                "behavioral_indicator": "NORMAL",
                "behavioral_confidence": 0.9,
                "window_id": "win_4i_norm",
                "safe_area_state": "INSIDE_SAFE_AREA",
                "loop_evidence": {"is_looping": False, "pattern": "NONE"},
                "heart_rate_evidence": {"is_corroborating_risk": False},
            }
        ),
    )

    t1 = now - timedelta(seconds=10)
    t2 = now - timedelta(seconds=5)

    # 1. Establish INSIDE / WITH_COMPANION at t1, then first EXIT_PENDING / SEPARATION_PENDING at t2
    assert (
        client.post("/api/telemetry/ingest", json=_valid_payload(user_id, t1, lat=39.9800, lng=116.3100)).status_code
        == 200
    )
    assert (
        client.post("/api/telemetry/ingest", json=_valid_payload(user_id, t2, lat=39.9830, lng=116.3100)).status_code
        == 200
    )

    # 2. Repeat duplicate t2 (outside) AND out-of-order t1 (outside) -> must NOT trip 2-of-2 breach/separation!
    assert (
        client.post("/api/telemetry/ingest", json=_valid_payload(user_id, t2, lat=39.9830, lng=116.3100)).status_code
        == 200
    )
    assert (
        client.post(
            "/api/telemetry/ingest",
            json=_valid_payload(user_id, t1 - timedelta(seconds=2), lat=39.9830, lng=116.3100),
        ).status_code
        == 200
    )

    async def _check_states():
        async with app_db.async_session() as session:
            geo = (
                await session.execute(
                    select(GeofenceStateRow).where(
                        GeofenceStateRow.user_id == user_id,
                        GeofenceStateRow.zone_id == zone_id,
                    )
                )
            ).scalar_one()
            grp = (
                await session.execute(
                    select(GroupSeparationStateRow).where(
                        GroupSeparationStateRow.patient_id == user_id
                    )
                )
            ).scalar_one()
            loop = (
                await session.execute(
                    select(LoopStateRow).where(LoopStateRow.user_id == user_id)
                )
            ).scalar_one()
            return geo, grp, loop

    geo, grp, loop = asyncio.run(_check_states())
    assert geo.state == "EXIT_PENDING"
    assert geo.consecutive_outside == 1
    assert grp.status == "SEPARATION_PENDING"
    assert grp.consecutive_separated == 1
    assert loop.is_looping is False
    assert len(asyncio.run(_fetch_rows(user_id))["alerts"]) == 0
    assert len(asyncio.run(_fetch_rows(user_id))["history"]) == 2

    # 3. Independent DEGRADED_SIGNAL stream at timestamp between t1 and t2 STILL works for PDR
    t_deg = t1 + timedelta(seconds=2)
    r_deg = client.post(
        "/api/telemetry/ingest",
        json=_degraded_payload(user_id, t_deg, net_displacement_m=30.0),
    )
    assert r_deg.status_code == 200
    assert r_deg.json()["pdr_tier"] == "ZONE_TRANSITION"
    assert r_deg.json()["risk_tier"] == "NORMAL_TRANSIT"

    # Duplicate of t_deg does NOT add history
    r_deg_dup = client.post(
        "/api/telemetry/ingest",
        json=_degraded_payload(user_id, t_deg, net_displacement_m=60.0),
    )
    assert r_deg_dup.status_code == 200
    assert r_deg_dup.json()["pdr_tier"] == "ZONE_TRANSITION"
    assert len(asyncio.run(_fetch_rows(user_id))["history"]) == 3


async def _seed_companion_session(
    patient_id: str,
    *,
    comp_lat: float,
    comp_lng: float,
    comp_ts: datetime,
) -> None:
    async with app_db.async_session() as session:
        session.add(
            CompanionSessionRow(
                session_id=f"sess_{patient_id}",
                patient_id=patient_id,
                caregiver_id="caregiver_4i",
                invite_token=f"tok_{patient_id}",
                status="ACTIVE",
                created_at=comp_ts - timedelta(minutes=5),
                expires_at=comp_ts + timedelta(minutes=60),
                consent_granted=True,
                consent_granted_at=comp_ts - timedelta(minutes=5),
                companion_alias="Companion 4I",
                last_companion_lat=comp_lat,
                last_companion_lng=comp_lng,
                last_companion_accuracy_m=5.0,
                last_companion_timestamp=comp_ts,
            )
        )
        await session.commit()


def test_partial_failure_rolls_back_atomically_and_retry_succeeds(client: TestClient):
    """
    Requirement 13: Failure during final DB persistence rolls back WearableReadingRow,
    operational AlertRecordRow, and ConsentRecordRow watermark, emits zero WS broadcasts,
    and allows a subsequent retry of the exact same timestamp to succeed cleanly once.
    """
    user_id = "user_4i_failure_retry"
    _grant_consent(client, user_id)

    t1 = datetime(2026, 10, 20, 14, 0, 0, tzinfo=timezone.utc)
    p1 = TelemetryPayload(**_valid_payload(user_id, t1, speed_mps=7.0, hr_bpm=92))

    risk_ws_calls = []
    alert_ws_calls = []

    async def _cap_risk(uid, data):
        risk_ws_calls.append(data)

    async def _cap_alert(uid, data):
        alert_ws_calls.append(data)

    async def _boom(**kwargs):
        raise RuntimeError("Simulated DB failure on risk history write")

    async def _run_fail():
        with (
            patch.object(telemetry_router, "save_risk_history", side_effect=_boom),
            patch.object(telemetry_router, "push_risk_update", side_effect=_cap_risk),
            patch.object(telemetry_router, "push_alert_update", side_effect=_cap_alert),
        ):
            with pytest.raises(RuntimeError, match="Simulated DB failure"):
                await telemetry_router.ingest_telemetry(p1)

    asyncio.run(_run_fail())

    # Rolled back completely: 0 wearables, 0 history, 0 alerts, 0 WS, watermark still None
    after_fail = asyncio.run(_fetch_rows(user_id))
    assert len(after_fail["wearables"]) == 0
    assert len(after_fail["history"]) == 0
    assert len(after_fail["alerts"]) == 0
    assert after_fail["consent"].last_valid_evaluated_at is None
    assert len(risk_ws_calls) == 0
    assert len(alert_ws_calls) == 0

    # Retry succeeds once cleanly
    async def _run_retry():
        with (
            patch.object(telemetry_router, "push_risk_update", side_effect=_cap_risk),
            patch.object(telemetry_router, "push_alert_update", side_effect=_cap_alert),
        ):
            return await telemetry_router.ingest_telemetry(p1)

    retry_out = asyncio.run(_run_retry())
    assert retry_out.risk_tier.value == "CRITICAL"

    after_retry = asyncio.run(_fetch_rows(user_id))
    assert len(after_retry["wearables"]) == 1
    assert len(after_retry["history"]) == 1
    assert len(after_retry["alerts"]) == 1
    assert after_retry["consent"].last_valid_evaluated_at.replace(tzinfo=timezone.utc) == t1
    assert len(risk_ws_calls) == 1
    assert len(alert_ws_calls) == 1


def test_accepted_accumulating_and_carried_forward_preserve_history_and_ws(
    client: TestClient,
    monkeypatch,
):
    """Requirement 12: Accepted ACCUMULATING_WINDOW and CARRIED_FORWARD updates persist history and push /ws/risk; retries do not."""
    user_id = "user_4i_accum_cf"
    _grant_consent(client, user_id)
    monkeypatch.setattr("app.routers.telemetry.is_behavioral_risk_escalation_enabled", lambda: True)

    t1 = datetime(2026, 10, 20, 15, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 20, 15, 0, 10, tzinfo=timezone.utc)

    ml_seq = [
        {
            "engine_status": "ACTIVE",
            "evidence_status": "INSUFFICIENT_EVIDENCE",
            "evaluation_status": "ACCUMULATING_WINDOW",
            "is_fresh_evaluation": False,
            "is_carried_forward": False,
        },
        {
            "engine_status": "ACTIVE",
            "evidence_status": "CARRIED_FORWARD",
            "evaluation_status": "CARRIED_FORWARD",
            "is_fresh_evaluation": False,
            "is_carried_forward": True,
            "calibrated_probability": 0.42,
            "ml_risk_score": 42.0,
            "ml_risk_tier": "NORMAL_TRANSIT",
            "source_window_id": "win_cf_1",
        },
    ]

    with client.websocket_connect(f"/ws/risk/{user_id}") as ws_risk:
        monkeypatch.setattr("app.routers.telemetry.evaluate_shadow_inference", AsyncMock(return_value=ml_seq[0]))
        r1 = client.post("/api/telemetry/ingest", json=_valid_payload(user_id, t1))
        assert r1.status_code == 200
        ws1 = ws_risk.receive_json()
        assert ws1["ml_evaluation"]["evaluation_status"] == "ACCUMULATING_WINDOW"

        monkeypatch.setattr("app.routers.telemetry.evaluate_shadow_inference", AsyncMock(return_value=ml_seq[1]))
        r2 = client.post("/api/telemetry/ingest", json=_valid_payload(user_id, t2))
        assert r2.status_code == 200
        ws2 = ws_risk.receive_json()
        assert ws2["ml_evaluation"]["evaluation_status"] == "CARRIED_FORWARD"
        assert ws2["ml_evaluation"]["is_carried_forward"] is True

        # Exact duplicate of t2 carried-forward must NOT persist a 3rd history row
        r2_dup = client.post("/api/telemetry/ingest", json=_valid_payload(user_id, t2))
        assert r2_dup.status_code == 200
        assert r2_dup.json()["ml_evaluation"]["evaluation_status"] == "CARRIED_FORWARD"

    hist_resp = client.get(f"/api/risk-history/{user_id}").json()
    assert len(hist_resp) == 2
    assert hist_resp[0]["ml_evaluation"]["evaluation_status"] == "ACCUMULATING_WINDOW"
    assert hist_resp[1]["ml_evaluation"]["evaluation_status"] == "CARRIED_FORWARD"


def test_independent_users_and_consent_migration_preserve_watermarks(
    client: TestClient,
    tmp_path: Path,
    monkeypatch,
):
    """
    Requirement 14 & DB Migration:
    - Separate user_ids have independent watermarks.
    - Re-posting /api/consent/record preserves existing telemetry watermarks.
    - Legacy pre-Batch-4I consent_records SQLite table upgrades safely via init_db().
    """
    u_a = "user_4i_alpha"
    u_b = "user_4i_beta"
    _grant_consent(client, u_a)
    _grant_consent(client, u_b)

    t_late = datetime(2026, 10, 20, 16, 10, 0, tzinfo=timezone.utc)
    t_early = datetime(2026, 10, 20, 16, 5, 0, tzinfo=timezone.utc)

    assert client.post("/api/telemetry/ingest", json=_valid_payload(u_a, t_late, hr_bpm=80)).status_code == 200
    assert client.post("/api/telemetry/ingest", json=_valid_payload(u_b, t_early, hr_bpm=75)).status_code == 200

    assert len(asyncio.run(_fetch_rows(u_a))["history"]) == 1
    assert len(asyncio.run(_fetch_rows(u_b))["history"]) == 1

    # Re-posting consent for u_a must preserve last_valid_evaluated_at == t_late
    _grant_consent(client, u_a)
    assert client.post("/api/telemetry/ingest", json=_valid_payload(u_a, t_early, hr_bpm=99)).status_code == 200
    rows_a = asyncio.run(_fetch_rows(u_a))
    assert len(rows_a["history"]) == 1
    assert len(rows_a["wearables"]) == 1

    # Legacy SQLite upgrade check for consent_records Batch 4I columns
    legacy_db = tmp_path / "legacy_4i.db"
    with sqlite3.connect(legacy_db) as raw_conn:
        raw_conn.execute(
            """
            CREATE TABLE consent_records (
                user_id VARCHAR PRIMARY KEY,
                guardian_granted BOOLEAN NOT NULL,
                guardian_granted_at DATETIME NOT NULL,
                guardian_id VARCHAR NOT NULL,
                end_user_consent_applicable BOOLEAN NOT NULL,
                end_user_granted BOOLEAN,
                end_user_granted_at DATETIME,
                data_retention_ack BOOLEAN NOT NULL DEFAULT 0,
                safe_zones_managed BOOLEAN NOT NULL DEFAULT 0
            )
            """
        )
        raw_conn.execute(
            """
            INSERT INTO consent_records
            (user_id, guardian_granted, guardian_granted_at, guardian_id, end_user_consent_applicable, data_retention_ack, safe_zones_managed)
            VALUES ('u_legacy', 1, '2026-10-20 09:00:00', 'g1', 0, 1, 1)
            """
        )
        raw_conn.commit()

    mig_engine = create_async_engine(f"sqlite+aiosqlite:///{legacy_db}", echo=False)

    async def _check_mig():
        monkeypatch.setattr(app_db, "engine", mig_engine)
        await app_db.init_db()
        await app_db.init_db()
        async with mig_engine.connect() as conn:
            cols = {r[1] for r in (await conn.execute(text("PRAGMA table_info(consent_records)"))).fetchall()}
            assert {
                "safe_zones_managed",
                "last_valid_evaluated_at",
                "last_valid_output_json",
                "last_degraded_evaluated_at",
                "last_degraded_output_json",
            }.issubset(cols)
        await mig_engine.dispose()

    asyncio.run(_check_mig())


def test_concurrent_different_timestamps_newer_wins_before_older_mutates_any_state(
    client: TestClient,
    monkeypatch,
):
    """
    Part 2A: Start older (t1) and newer (t2) on the same VALID stream concurrently.
    Pause t1 AFTER initial classification & evaluate_shadow_inference so BOTH passed
    initial classification; let t2 commit first, then resume t1.
    Verify t1 loses ConsentRecordRow CAS before mutating ANY state machine (geofence,
    loop, group), wearable, alert, history, or WebSocket broadcast.
    """
    user_id = "user_4i_conc_newer_wins"
    _grant_consent(client, user_id)

    z_resp = client.post(
        f"/api/safe-zones/{user_id}",
        json={
            "name": "Home",
            "geometry_type": "circle",
            "center_lat": 39.9800,
            "center_lng": 116.3100,
            "radius_m": 100.0,
            "is_enabled": True,
        },
    )
    assert z_resp.status_code == 201
    zone_id = z_resp.json()["zone_id"]

    t0 = datetime.now(timezone.utc) - timedelta(seconds=20)
    t1 = t0 + timedelta(seconds=5)
    t2 = t0 + timedelta(seconds=10)
    asyncio.run(
        _seed_companion_session(user_id, comp_lat=39.9800, comp_lng=116.3100, comp_ts=t2)
    )

    # Seed baseline at t0 (INSIDE / WITH_COMPANION)
    assert (
        client.post(
            "/api/telemetry/ingest",
            json=_valid_payload(user_id, t0, lat=39.9800, lng=116.3100, hr_bpm=70),
        ).status_code
        == 200
    )

    risk_ws_calls = []
    alert_ws_calls = []

    async def _cap_risk(uid, data):
        risk_ws_calls.append(data)

    async def _cap_alert(uid, data):
        alert_ws_calls.append(data)

    async def _run():
        older_classified = asyncio.Event()
        newer_done = asyncio.Event()

        async def _coordinated_shadow(p: TelemetryPayload):
            ts = p.timestamp if p.timestamp.tzinfo else p.timestamp.replace(tzinfo=timezone.utc)
            if ts == t1:
                older_classified.set()
                await newer_done.wait()
            return {
                "engine_status": "ACTIVE",
                "evidence_status": "WINDOW_EVALUATED",
                "behavioral_indicator": "NORMAL",
                "behavioral_confidence": 0.9,
                "window_id": f"win_{int(ts.timestamp())}",
                "safe_area_state": "OUTSIDE_SAFE_AREA",
                "loop_evidence": {"is_looping": False, "pattern": "NONE"},
                "heart_rate_evidence": {"is_corroborating_risk": False},
            }

        p1 = TelemetryPayload(**_valid_payload(user_id, t1, lat=39.9850, lng=116.3100, speed_mps=7.0, hr_bpm=185))
        p2 = TelemetryPayload(**_valid_payload(user_id, t2, lat=39.9850, lng=116.3100, speed_mps=1.0, hr_bpm=74))

        with (
            patch.object(telemetry_router, "evaluate_shadow_inference", side_effect=_coordinated_shadow),
            patch.object(telemetry_router, "push_risk_update", side_effect=_cap_risk),
            patch.object(telemetry_router, "push_alert_update", side_effect=_cap_alert),
        ):
            async def _run_older():
                return await telemetry_router.ingest_telemetry(p1)

            async def _run_newer():
                await older_classified.wait()
                try:
                    return await telemetry_router.ingest_telemetry(p2)
                finally:
                    newer_done.set()

            return await asyncio.gather(_run_older(), _run_newer())

    out_older, out_newer = asyncio.run(_run())
    assert out_newer.risk_tier.value == "QUIESCENT"
    # Losing older request did NOT broadcast risk or trigger t1's CRITICAL alert
    assert len(risk_ws_calls) == 1
    assert datetime.fromisoformat(risk_ws_calls[0]["timestamp"].replace("Z", "+00:00")) == t2
    assert len(alert_ws_calls) == 0

    rows = asyncio.run(_fetch_rows(user_id))
    assert rows["consent"].last_valid_evaluated_at.replace(tzinfo=timezone.utc) == t2
    assert [w.heart_rate_bpm for w in rows["wearables"]] == [70, 74]  # NO 185 bpm from losing t1!
    assert len(rows["history"]) == 2  # t0 and t2 ONLY
    assert len(rows["alerts"]) == 0

    async def _check_sm():
        async with app_db.async_session() as session:
            geo = (
                await session.execute(
                    select(GeofenceStateRow).where(
                        GeofenceStateRow.user_id == user_id,
                        GeofenceStateRow.zone_id == zone_id,
                    )
                )
            ).scalar_one()
            grp = (
                await session.execute(
                    select(GroupSeparationStateRow).where(GroupSeparationStateRow.patient_id == user_id)
                )
            ).scalar_one()
            loop = (
                await session.execute(
                    select(LoopStateRow).where(LoopStateRow.user_id == user_id)
                )
            ).scalar_one()
            return geo, grp, loop

    geo, grp, loop = asyncio.run(_check_sm())
    assert geo.last_evaluated_at.replace(tzinfo=timezone.utc) == t2
    assert geo.consecutive_outside == 1
    assert geo.state == "EXIT_PENDING"
    assert grp.last_evaluated_at.replace(tzinfo=timezone.utc) == t2
    assert grp.consecutive_separated == 1
    assert loop.last_evaluated_at.replace(tzinfo=timezone.utc) == t2


def test_concurrent_reverse_execution_order_chains_monotonically_without_lost_update(
    client: TestClient,
):
    """
    Part 2B: Start newer (t2) FIRST and delay its completion while older (t1) completes first,
    then resume t2. Both OUTSIDE -> t1 moves Geofence INSIDE -> EXIT_PENDING (1),
    and t2 sees t1's committed state inside the serialized SQLite transaction to transition
    EXIT_PENDING (1) -> BREACHED (2) without lost updates or out-of-order corruption.
    """
    user_id = "user_4i_conc_reverse"
    _grant_consent(client, user_id)

    z_resp = client.post(
        f"/api/safe-zones/{user_id}",
        json={
            "name": "Home",
            "geometry_type": "circle",
            "center_lat": 39.9800,
            "center_lng": 116.3100,
            "radius_m": 100.0,
            "is_enabled": True,
        },
    )
    assert z_resp.status_code == 201
    zone_id = z_resp.json()["zone_id"]

    t0 = datetime(2026, 10, 20, 17, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=10)
    t2 = t0 + timedelta(seconds=20)
    assert (
        client.post(
            "/api/telemetry/ingest",
            json=_valid_payload(user_id, t0, lat=39.9800, lng=116.3100, hr_bpm=70),
        ).status_code
        == 200
    )

    risk_ws_calls = []
    alert_ws_calls = []

    async def _cap_risk(uid, data):
        risk_ws_calls.append(data)

    async def _cap_alert(uid, data):
        alert_ws_calls.append(data)

    async def _run():
        newer_started = asyncio.Event()
        older_done = asyncio.Event()

        async def _shadow(p: TelemetryPayload):
            ts = p.timestamp if p.timestamp.tzinfo else p.timestamp.replace(tzinfo=timezone.utc)
            if ts == t2:
                newer_started.set()
                await older_done.wait()
            return None

        p1 = TelemetryPayload(**_valid_payload(user_id, t1, lat=39.9850, lng=116.3100, hr_bpm=72))
        p2 = TelemetryPayload(**_valid_payload(user_id, t2, lat=39.9860, lng=116.3100, hr_bpm=75))

        with (
            patch.object(telemetry_router, "evaluate_shadow_inference", side_effect=_shadow),
            patch.object(telemetry_router, "push_risk_update", side_effect=_cap_risk),
            patch.object(telemetry_router, "push_alert_update", side_effect=_cap_alert),
        ):
            async def _run_newer():
                return await telemetry_router.ingest_telemetry(p2)

            async def _run_older():
                await newer_started.wait()
                try:
                    return await telemetry_router.ingest_telemetry(p1)
                finally:
                    older_done.set()

            return await asyncio.gather(_run_newer(), _run_older())

    asyncio.run(_run())
    assert len(risk_ws_calls) == 2
    assert len(alert_ws_calls) == 1
    assert alert_ws_calls[0]["status"] == "PENDING"
    assert alert_ws_calls[0]["zone_id"] == zone_id

    rows = asyncio.run(_fetch_rows(user_id))
    assert rows["consent"].last_valid_evaluated_at.replace(tzinfo=timezone.utc) == t2
    assert len(rows["history"]) == 3  # t0, t1, t2
    assert [w.heart_rate_bpm for w in rows["wearables"]] == [70, 72, 75]
    assert len(rows["alerts"]) == 1
    assert rows["alerts"][0].zone_id == zone_id
    assert rows["alerts"][0].status == "PENDING"


def test_cross_process_different_timestamps_sqlite_coordination(tmp_path: Path):
    """
    Part 2C: Spawn two independent OS Python processes (zero shared RAM / asyncio locks)
    talking to the same SQLite database file concurrently with t1 (older) and t2 (newer).
    Process A (t1) pauses until Process B (t2) commits; SQLite CAS rejects Process A's
    commit attempt without mutating wearables, history, alerts, or state machines.
    """
    db_file = tmp_path / "cross_worker.db"
    flag_a_ready = tmp_path / "a_ready.flag"
    flag_b_done = tmp_path / "b_done.flag"

    env = os.environ.copy()
    env["DATABASE_PATH"] = str(db_file)
    env["DATABASE_URL"] = f"sqlite+aiosqlite:///{db_file.as_posix()}"
    env["ENABLE_ML_INFERENCE_ENGINE"] = "false"

    user_id = "user_4i_cross_proc"
    t1 = "2026-10-20T18:01:00+00:00"
    t2 = "2026-10-20T18:02:00+00:00"

    # Initialize isolated temp DB & grant consent using a short bootstrap subprocess
    boot_code = f"""
import asyncio, sys
sys.path.insert(0, {str(_BACKEND_DIR)!r})
sys.path.insert(0, {str(_REPO_ROOT)!r})
from datetime import datetime, timezone
from app.db import init_db, dispose_engine
from app.models import ConsentRecord, GuardianConsent
from app.routers.consent import record_consent

async def main():
    await init_db()
    await record_consent(ConsentRecord(
        user_id={user_id!r},
        guardian_consent=GuardianConsent(granted=True, granted_at=datetime.now(timezone.utc), guardian_id='g_proc'),
        end_user_consent_applicable=False,
        data_retention_ack=True,
    ))
    await dispose_engine()

asyncio.run(main())
"""
    subprocess.run([sys.executable, "-c", boot_code], env=env, check=True)

    worker_a_code = f"""
import asyncio, sys, time
from pathlib import Path
sys.path.insert(0, {str(_BACKEND_DIR)!r})
sys.path.insert(0, {str(_REPO_ROOT)!r})
from app.db import dispose_engine
from app.models import TelemetryPayload
from app.routers import telemetry as tr

async def main():
    orig = tr.evaluate_shadow_inference
    async def paused_ml(p):
        Path({str(flag_a_ready)!r}).write_text('ready')
        deadline = time.monotonic() + 15.0
        while not Path({str(flag_b_done)!r}).exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        return await orig(p)
    tr.evaluate_shadow_inference = paused_ml
    p1 = TelemetryPayload(**{json.dumps(_valid_payload(user_id, t1, speed_mps=7.0, hr_bpm=188))})
    await tr.ingest_telemetry(p1)
    await dispose_engine()

asyncio.run(main())
"""
    worker_b_code = f"""
import asyncio, sys
from pathlib import Path
sys.path.insert(0, {str(_BACKEND_DIR)!r})
sys.path.insert(0, {str(_REPO_ROOT)!r})
from app.db import dispose_engine
from app.models import TelemetryPayload
from app.routers import telemetry as tr

async def main():
    p2 = TelemetryPayload(**{json.dumps(_valid_payload(user_id, t2, speed_mps=0.8, hr_bpm=74))})
    await tr.ingest_telemetry(p2)
    await dispose_engine()
    Path({str(flag_b_done)!r}).write_text('done')

asyncio.run(main())
"""

    proc_a = subprocess.Popen([sys.executable, "-c", worker_a_code], env=env)
    deadline = time.monotonic() + 15.0
    while not flag_a_ready.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert flag_a_ready.exists(), "Worker A did not reach coordination barrier in time"

    proc_b = subprocess.run([sys.executable, "-c", worker_b_code], env=env, timeout=20)
    assert proc_b.returncode == 0
    assert proc_a.wait(timeout=20) == 0

    with sqlite3.connect(db_file) as conn:
        wear_rows = conn.execute(
            "SELECT heart_rate_bpm, timestamp FROM wearable_readings WHERE user_id = ?", (user_id,)
        ).fetchall()
        hist_rows = conn.execute(
            "SELECT risk_tier, timestamp FROM risk_score_history WHERE user_id = ?", (user_id,)
        ).fetchall()
        alert_rows = conn.execute(
            "SELECT alert_id FROM alert_records WHERE user_id = ?", (user_id,)
        ).fetchall()
        watermark = conn.execute(
            "SELECT last_valid_evaluated_at FROM consent_records WHERE user_id = ?", (user_id,)
        ).fetchone()[0]

    assert len(wear_rows) == 1
    assert wear_rows[0][0] == 74
    assert len(hist_rows) == 1
    assert hist_rows[0][0] == "QUIESCENT"
    assert len(alert_rows) == 0
    assert "18:02:00" in watermark


def test_mid_pipeline_state_machine_failure_rolls_back_all_state_and_allows_retry(
    client: TestClient,
    monkeypatch,
):
    """
    Part 2D: Force an exception AFTER ConsentRecordRow CAS, behavioral escalation,
    and GeofenceStateRow mutation inside the atomic session (by failing in
    evaluate_loop_alert_lifecycle).
    Verify ALL DB and RAM mutations roll back cleanly and a retry succeeds once.
    """
    user_id = "user_4i_mid_tx_rollback"
    _grant_consent(client, user_id)

    z_resp = client.post(
        f"/api/safe-zones/{user_id}",
        json={
            "name": "Home",
            "geometry_type": "circle",
            "center_lat": 39.9800,
            "center_lng": 116.3100,
            "radius_m": 100.0,
            "is_enabled": True,
        },
    )
    assert z_resp.status_code == 201
    zone_id = z_resp.json()["zone_id"]

    t0 = datetime(2026, 10, 20, 19, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=15)

    monkeypatch.setattr("app.routers.telemetry.is_behavioral_risk_escalation_enabled", lambda: True)
    ml_norm = {
        "engine_status": "ACTIVE",
        "evidence_status": "WINDOW_EVALUATED",
        "behavioral_indicator": "NORMAL",
        "behavioral_confidence": 0.9,
        "window_id": "win_mid_0",
        "safe_area_state": "INSIDE_SAFE_AREA",
        "loop_evidence": {"is_looping": False, "pattern": "NONE"},
    }
    monkeypatch.setattr("app.routers.telemetry.evaluate_shadow_inference", AsyncMock(return_value=ml_norm))
    assert (
        client.post(
            "/api/telemetry/ingest",
            json=_valid_payload(user_id, t0, lat=39.9800, lng=116.3100, hr_bpm=70),
        ).status_code
        == 200
    )

    risk_ws_calls = []
    alert_ws_calls = []

    async def _cap_risk(uid, data):
        risk_ws_calls.append(data)

    async def _cap_alert(uid, data):
        alert_ws_calls.append(data)

    # Next packet t1 (OUTSIDE, pacing window 1 + HR) triggers geofence EXIT_PENDING & behavioral window 1,
    # then fails inside evaluate_loop_alert_lifecycle mid-transaction!
    ml_pace_1 = {
        "engine_status": "ACTIVE",
        "evidence_status": "WINDOW_EVALUATED",
        "behavioral_indicator": "PACING",
        "behavioral_confidence": 0.92,
        "window_id": "win_mid_1",
        "safe_area_state": "OUTSIDE_SAFE_AREA",
        "loop_evidence": {"is_looping": False, "pattern": "NONE"},
    }
    p1 = TelemetryPayload(**_valid_payload(user_id, t1, lat=39.9850, lng=116.3100, hr_bpm=84))

    async def _fail_once():
        with (
            patch.object(telemetry_router, "evaluate_shadow_inference", AsyncMock(return_value=ml_pace_1)),
            patch.object(
                telemetry_router,
                "evaluate_loop_alert_lifecycle",
                AsyncMock(side_effect=RuntimeError("Simulated mid-pipeline loop failure")),
            ),
            patch.object(telemetry_router, "push_risk_update", side_effect=_cap_risk),
            patch.object(telemetry_router, "push_alert_update", side_effect=_cap_alert),
        ):
            with pytest.raises(RuntimeError, match="Simulated mid-pipeline loop failure"):
                await telemetry_router.ingest_telemetry(p1)

    asyncio.run(_fail_once())

    # Every single DB table and behavioral RAM state MUST reflect only t0!
    after_fail = asyncio.run(_fetch_rows(user_id))
    assert after_fail["consent"].last_valid_evaluated_at.replace(tzinfo=timezone.utc) == t0
    assert len(after_fail["wearables"]) == 1
    assert len(after_fail["history"]) == 1
    assert len(after_fail["alerts"]) == 0
    assert len(risk_ws_calls) == 0
    assert len(alert_ws_calls) == 0

    b_state = get_or_create_behavioral_state(user_id)
    assert b_state.consecutive_anomalous_windows == 0
    assert b_state.last_observation_time == t0

    async def _get_geo():
        async with app_db.async_session() as session:
            return (
                await session.execute(
                    select(GeofenceStateRow).where(
                        GeofenceStateRow.user_id == user_id,
                        GeofenceStateRow.zone_id == zone_id,
                    )
                )
            ).scalar_one()

    geo_after_fail = asyncio.run(_get_geo())
    assert geo_after_fail.state == "INSIDE"
    assert geo_after_fail.consecutive_outside == 0
    assert geo_after_fail.last_evaluated_at.replace(tzinfo=timezone.utc) == t0

    # Now retry exact p1 cleanly -> completes ONCE!
    async def _retry():
        with (
            patch.object(telemetry_router, "evaluate_shadow_inference", AsyncMock(return_value=ml_pace_1)),
            patch.object(telemetry_router, "push_risk_update", side_effect=_cap_risk),
            patch.object(telemetry_router, "push_alert_update", side_effect=_cap_alert),
        ):
            return await telemetry_router.ingest_telemetry(p1)

    asyncio.run(_retry())

    after_retry = asyncio.run(_fetch_rows(user_id))
    assert after_retry["consent"].last_valid_evaluated_at.replace(tzinfo=timezone.utc) == t1
    assert len(after_retry["wearables"]) == 2
    assert len(after_retry["history"]) == 2
    assert len(risk_ws_calls) == 1
    geo_after_retry = asyncio.run(_get_geo())
    assert geo_after_retry.state == "EXIT_PENDING"
    assert geo_after_retry.consecutive_outside == 1
    assert geo_after_retry.last_evaluated_at.replace(tzinfo=timezone.utc) == t1
    assert b_state.consecutive_anomalous_windows == 1
    assert b_state.last_observation_time == t1


def test_real_ml_failure_after_inference_preserves_ml_buffers_and_retries_identically(
    client: TestClient,
    monkeypatch,
):
    """
    Part 4 (1, 2, 3, 6):
    Run the REAL RiskInferenceEngine (ENABLE_ML_INFERENCE_ENGINE=true).
    Accumulate a full 120s window bucket, then fail DB persistence on the window-closing
    telemetry point AFTER evaluate_shadow_inference_staged runs.
    Verify ML in-memory buffers (last_valid_timestamps, point_buffers, trajectory_history_buffers,
    window_histories, prediction_histories, last_risk_outputs) are completely unchanged,
    retrying produces WINDOW_EVALUATED (NEVER IGNORED_DUPLICATE_TIMESTAMP), and subsequent
    duplicates/out-of-order packets leave ML buffers intact.
    """
    from app.services.inference_service import get_inference_engine, reset_inference_engine

    monkeypatch.setenv("ENABLE_ML_INFERENCE_ENGINE", "true")
    reset_inference_engine()
    try:
        engine = get_inference_engine()
        user_id = "user_4i_real_ml_retry"
        _grant_consent(client, user_id)

        t0 = datetime(2026, 10, 20, 20, 0, 0, tzinfo=timezone.utc)
        # Feed min_points_per_window+ GPS points across [t0, t0+105s] inside first 120s bucket
        n_pts = max(6, int(engine.config.min_points_per_window) + 1)
        for i in range(n_pts):
            ts = t0 + timedelta(seconds=i * 15)
            r = client.post(
                "/api/telemetry/ingest",
                json=_valid_payload(
                    user_id,
                    ts,
                    lat=39.9800 + (i * 0.0002),
                    lng=116.3100,
                    speed_mps=1.2,
                    hr_bpm=72,
                ),
            )
            assert r.status_code == 200
            assert r.json()["ml_evaluation"]["evaluation_status"] == "ACCUMULATING_WINDOW"

        pre_fail_ts = engine.last_valid_timestamps[user_id]
        pre_fail_pt_buf = list(engine.point_buffers[user_id])
        pre_fail_traj_len = len(engine.trajectory_history_buffers[user_id])
        pre_fail_win_hist_len = len(engine.window_histories.get(user_id, []))
        pre_fail_pred_hist_len = len(engine.prediction_histories.get(user_id, []))
        assert pre_fail_win_hist_len == 0
        assert user_id not in engine.last_risk_outputs

        # Window-closing point at t0 + 130s (> 120s closes first bucket -> WINDOW_EVALUATED)
        t_close = t0 + timedelta(seconds=130)
        p_close = TelemetryPayload(
            **_valid_payload(
                user_id,
                t_close,
                lat=39.9800 + ((n_pts + 1) * 0.0002),
                lng=116.3100,
                speed_mps=1.2,
                hr_bpm=76,
            )
        )

        # Simulate DB failure on save_risk_history AFTER real staged ML ran
        async def _fail_db(**kwargs):
            raise RuntimeError("Simulated DB failure after real ML inference")

        risk_ws_calls = []

        async def _cap_risk(uid, data):
            risk_ws_calls.append(data)

        async def _run_fail():
            with (
                patch.object(telemetry_router, "save_risk_history", side_effect=_fail_db),
                patch.object(telemetry_router, "push_risk_update", side_effect=_cap_risk),
            ):
                with pytest.raises(RuntimeError, match="Simulated DB failure"):
                    await telemetry_router.ingest_telemetry(p_close)

        asyncio.run(_run_fail())

        # Verify ZERO ML mutations leaked from failed transaction!
        assert engine.last_valid_timestamps[user_id] == pre_fail_ts
        assert len(engine.point_buffers[user_id]) == len(pre_fail_pt_buf)
        assert [p["timestamp"] for p in engine.point_buffers[user_id]] == [
            p["timestamp"] for p in pre_fail_pt_buf
        ]
        assert len(engine.trajectory_history_buffers[user_id]) == pre_fail_traj_len
        assert len(engine.window_histories.get(user_id, [])) == 0
        assert len(engine.prediction_histories.get(user_id, [])) == pre_fail_pred_hist_len
        assert user_id not in engine.last_risk_outputs
        assert len(risk_ws_calls) == 0

        after_fail_db = asyncio.run(_fetch_rows(user_id))
        assert len(after_fail_db["history"]) == n_pts
        assert len(after_fail_db["wearables"]) == n_pts

        # Retry exact same p_close cleanly -> MUST evaluate fresh window (NOT IGNORED_DUPLICATE_TIMESTAMP)
        async def _run_retry():
            with patch.object(telemetry_router, "push_risk_update", side_effect=_cap_risk):
                return await telemetry_router.ingest_telemetry(p_close)

        retry_out = asyncio.run(_run_retry())
        ml_eval = retry_out.ml_evaluation
        assert ml_eval is not None
        assert ml_eval["evaluation_status"] == "WINDOW_EVALUATED"
        assert ml_eval["is_fresh_evaluation"] is True
        assert (ml_eval.get("trigger_state") or {}).get("status") != "IGNORED_DUPLICATE_TIMESTAMP"

        # Now ML buffers and DB commit are published & consistent!
        assert engine.last_valid_timestamps[user_id].to_pydatetime() == t_close
        assert len(engine.window_histories[user_id]) == 1
        assert len(engine.prediction_histories[user_id]) == 1
        assert user_id in engine.last_risk_outputs
        assert len(engine.trajectory_history_buffers[user_id]) == pre_fail_traj_len + 1
        assert len(risk_ws_calls) == 1

        after_retry_db = asyncio.run(_fetch_rows(user_id))
        assert len(after_retry_db["history"]) == n_pts + 1
        assert len(after_retry_db["wearables"]) == n_pts + 1

        # Exact duplicate & out-of-order after commit leave ML buffers unchanged
        r_dup = client.post("/api/telemetry/ingest", json=_valid_payload(user_id, t_close, hr_bpm=76))
        assert r_dup.status_code == 200
        assert r_dup.json()["ml_evaluation"]["evaluation_status"] == "WINDOW_EVALUATED"
        r_old = client.post(
            "/api/telemetry/ingest",
            json=_valid_payload(user_id, t0 + timedelta(seconds=5), hr_bpm=180),
        )
        assert r_old.status_code == 200
        assert engine.last_valid_timestamps[user_id].to_pydatetime() == t_close
        assert len(engine.window_histories[user_id]) == 1
        assert len(engine.trajectory_history_buffers[user_id]) == pre_fail_traj_len + 1
    finally:
        reset_inference_engine()


def test_concurrent_real_ml_different_timestamps_and_cross_user_isolation(
    client: TestClient,
    monkeypatch,
):
    """
    Part 4 (4, 5, 7):
    With REAL RiskInferenceEngine enabled:
    - Concurrent older (t1) and newer (t2) VALID packets on user A: t1 stages and pauses,
      t2 commits DB + ML first, then t1 loses DB CAS and cannot overwrite/corrupt t2 in ML buffers.
    - Independent user B (with later commit/rollback) and independent DEGRADED_SIGNAL stream
      between t1 and t3 remain completely isolated.
    """
    from app.services.inference_service import (
        evaluate_shadow_inference_staged,
        get_inference_engine,
        reset_inference_engine,
    )

    monkeypatch.setenv("ENABLE_ML_INFERENCE_ENGINE", "true")
    reset_inference_engine()
    try:
        engine = get_inference_engine()
        u_a = "user_4i_ml_conc_a"
        u_b = "user_4i_ml_conc_b"
        _grant_consent(client, u_a)
        _grant_consent(client, u_b)

        t0 = datetime(2026, 10, 20, 21, 0, 0, tzinfo=timezone.utc)
        t1 = t0 + timedelta(seconds=10)
        t2 = t0 + timedelta(seconds=20)
        t3 = t0 + timedelta(seconds=30)

        assert client.post("/api/telemetry/ingest", json=_valid_payload(u_a, t0, lat=39.9800, lng=116.3100)).status_code == 200
        assert client.post("/api/telemetry/ingest", json=_valid_payload(u_b, t1, lat=39.9900, lng=116.3200)).status_code == 200

        async def _run_concurrent_ml():
            a_older_staged = asyncio.Event()
            a_newer_done = asyncio.Event()
            orig_staged = telemetry_router.evaluate_shadow_inference_staged

            async def _coord_staged(p: TelemetryPayload, timeout_sec: float = 1.0):
                res = await orig_staged(p, timeout_sec=timeout_sec)
                p_ts = p.timestamp if p.timestamp.tzinfo else p.timestamp.replace(tzinfo=timezone.utc)
                if p.user_id == u_a and p_ts == t1:
                    a_older_staged.set()
                    await a_newer_done.wait()
                return res

            p_a1 = TelemetryPayload(**_valid_payload(u_a, t1, lat=39.9850, lng=116.3150, hr_bpm=188))
            p_a2 = TelemetryPayload(**_valid_payload(u_a, t2, lat=39.9810, lng=116.3110, hr_bpm=73))
            p_b2 = TelemetryPayload(**_valid_payload(u_b, t2, lat=39.9910, lng=116.3210, hr_bpm=75))

            with patch.object(telemetry_router, "evaluate_shadow_inference_staged", side_effect=_coord_staged):
                async def _task_a1():
                    return await telemetry_router.ingest_telemetry(p_a1)

                async def _task_a2():
                    await a_older_staged.wait()
                    try:
                        return await telemetry_router.ingest_telemetry(p_a2)
                    finally:
                        a_newer_done.set()

                return await asyncio.gather(
                    _task_a1(),
                    _task_a2(),
                    telemetry_router.ingest_telemetry(p_b2),
                )

        asyncio.run(_run_concurrent_ml())

        # User A's ML buffers MUST contain only [t0, t2] — losing t1 never polluted ML buffers!
        assert engine.last_valid_timestamps[u_a].to_pydatetime() == t2
        a_traj_ts = [p["timestamp"].to_pydatetime() for p in engine.trajectory_history_buffers[u_a]]
        assert a_traj_ts == [t0, t2]
        assert len(engine.point_buffers[u_a]) == 2

        # User B remained completely isolated with [t1, t2]
        assert engine.last_valid_timestamps[u_b].to_pydatetime() == t2
        b_traj_ts = [p["timestamp"].to_pydatetime() for p in engine.trajectory_history_buffers[u_b]]
        assert b_traj_ts == [t1, t2]

        # Independent DEGRADED_SIGNAL stream on User A after VALID t3 works without regressing VALID ML timestamp
        assert client.post("/api/telemetry/ingest", json=_valid_payload(u_a, t3, lat=39.9820, lng=116.3120)).status_code == 200
        t_deg = t2 + timedelta(seconds=5)
        r_deg = client.post("/api/telemetry/ingest", json=_degraded_payload(u_a, t_deg, net_displacement_m=30.0))
        assert r_deg.status_code == 200
        assert r_deg.json()["pdr_tier"] == "ZONE_TRANSITION"
        assert engine.last_valid_timestamps[u_a].to_pydatetime() == t3
    finally:
        reset_inference_engine()


def test_post_commit_ml_publication_failure_recovery_and_partial_state_idempotency(
    client: TestClient,
    monkeypatch,
):
    """
    Targeted Batch 4I follow-up regression:
    1. Publication failure immediately after DB commit, followed by retry -> repairs missing
       ML state idempotently without duplicating DB rows.
    2. Partial ML publication (e.g. failing mid-publication OR torn point buffer without
       last_valid_timestamps advance) -> atomic rollback & recovery with zero duplicate points.
    3. Recovery when a newer event (t_newer) has already been accepted/published ->
       older staged/retry recovery never regresses last_valid_timestamps or overwrites newer state.
    """
    from app.services import inference_service as inf_svc
    from app.services.inference_service import (
        commit_staged_ml_update,
        ensure_ml_published_if_needed,
        evaluate_shadow_inference_staged,
        get_inference_engine,
        reset_inference_engine,
    )

    monkeypatch.setenv("ENABLE_ML_INFERENCE_ENGINE", "true")
    reset_inference_engine()
    try:
        engine = get_inference_engine()
        user_id = "user_4i_post_commit_ml_rec"
        _grant_consent(client, user_id)

        t0 = datetime(2026, 10, 20, 22, 0, 0, tzinfo=timezone.utc)
        t1 = t0 + timedelta(seconds=15)
        t2 = t0 + timedelta(seconds=30)

        # Baseline committed t0
        assert (
            client.post(
                "/api/telemetry/ingest",
                json=_valid_payload(user_id, t0, lat=39.9800, lng=116.3100, hr_bpm=72),
            ).status_code
            == 200
        )
        assert engine.last_valid_timestamps[user_id].to_pydatetime() == t0
        assert len(engine.point_buffers[user_id]) == 1

        # 1. Fail commit_staged_ml_update right AFTER DB commit of t1
        p1 = TelemetryPayload(**_valid_payload(user_id, t1, lat=39.9805, lng=116.3100, hr_bpm=74))

        async def _fail_pub(staged):
            raise RuntimeError("Simulated crash right after DB commit before ML publish")

        async def _run_post_commit_fail():
            with patch.object(telemetry_router, "commit_staged_ml_update", side_effect=_fail_pub):
                with pytest.raises(RuntimeError, match="Simulated crash right after DB commit"):
                    await telemetry_router.ingest_telemetry(p1)

        asyncio.run(_run_post_commit_fail())

        # DB committed t1, but ML buffer still only has t0
        db_after_fail = asyncio.run(_fetch_rows(user_id))
        assert db_after_fail["consent"].last_valid_evaluated_at.replace(tzinfo=timezone.utc) == t1
        assert len(db_after_fail["history"]) == 2
        assert engine.last_valid_timestamps[user_id].to_pydatetime() == t0
        assert len(engine.point_buffers[user_id]) == 1

        # Inject a torn partial ML buffer entry for t1 (simulating interrupted mid-publication)
        # while last_valid_timestamps is still t0
        engine.point_buffers[user_id].append(
            {"latitude": 39.9805, "longitude": 116.3100, "timestamp": t1}
        )
        engine.trajectory_history_buffers[user_id].append(
            {"latitude": 39.9805, "longitude": 116.3100, "timestamp": t1}
        )

        # Retry p1 -> hits gate_status=="DUPLICATE", repairs missing ML state once without duplicating!
        r_retry_1 = client.post(
            "/api/telemetry/ingest",
            json=_valid_payload(user_id, t1, lat=39.9805, lng=116.3100, hr_bpm=74),
        )
        assert r_retry_1.status_code == 200
        assert engine.last_valid_timestamps[user_id].to_pydatetime() == t1
        assert len(engine.point_buffers[user_id]) == 2
        assert [p["timestamp"].to_pydatetime() for p in engine.point_buffers[user_id]] == [t0, t1]
        assert [p["timestamp"].to_pydatetime() for p in engine.trajectory_history_buffers[user_id]] == [t0, t1]

        # Second duplicate retry -> strictly idempotent (no duplicate point!)
        r_retry_2 = client.post(
            "/api/telemetry/ingest",
            json=_valid_payload(user_id, t1, lat=39.9805, lng=116.3100, hr_bpm=74),
        )
        assert r_retry_2.status_code == 200
        assert len(engine.point_buffers[user_id]) == 2
        assert len(engine.trajectory_history_buffers[user_id]) == 2
        assert len(asyncio.run(_fetch_rows(user_id))["history"]) == 2
        assert len(asyncio.run(_fetch_rows(user_id))["wearables"]) == 2

        # 2. Simulate exception halfway inside _restore_user_ml_state during commit_staged_ml_update(t2)
        p2 = TelemetryPayload(**_valid_payload(user_id, t2, lat=39.9810, lng=116.3100, hr_bpm=76))
        orig_restore = inf_svc._restore_user_ml_state
        calls = {"n": 0}

        def _partial_boom(eng, uid, snap):
            calls["n"] += 1
            if calls["n"] == 1:
                # Corrupt point_buffers midway then raise during commit publication
                eng.point_buffers[uid].append({"latitude": 39.9810, "longitude": 116.3100, "timestamp": t2})
                raise RuntimeError("Simulated mid-publication failure")
            return orig_restore(eng, uid, snap)

        async def _run_partial_pub_fail():
            _, staged_t2 = await evaluate_shadow_inference_staged(p2)
            assert staged_t2 is not None
            with patch.object(inf_svc, "_restore_user_ml_state", side_effect=_partial_boom):
                with pytest.raises(RuntimeError, match="Simulated mid-publication failure"):
                    await commit_staged_ml_update(staged_t2)

        asyncio.run(_run_partial_pub_fail())
        assert engine.last_valid_timestamps[user_id].to_pydatetime() == t1
        assert [p["timestamp"].to_pydatetime() for p in engine.point_buffers[user_id]] == [t0, t1]

        # 3. Accept & publish t2 normally, then attempt late/older recovery for p1 -> MUST NOT regress t2
        assert (
            client.post(
                "/api/telemetry/ingest",
                json=_valid_payload(user_id, t2, lat=39.9810, lng=116.3100, hr_bpm=76),
            ).status_code
            == 200
        )
        assert engine.last_valid_timestamps[user_id].to_pydatetime() == t2
        assert len(engine.point_buffers[user_id]) == 3

        asyncio.run(ensure_ml_published_if_needed(p1))
        assert engine.last_valid_timestamps[user_id].to_pydatetime() == t2
        assert [p["timestamp"].to_pydatetime() for p in engine.point_buffers[user_id]] == [t0, t1, t2]
    finally:
        reset_inference_engine()


def test_ordered_ml_recovery_when_t1_pub_fails_then_t2_publishes_then_t1_retries(client, monkeypatch):
    """
    If t1 commits to DB with ML pub failure and newer t2 publishes while t1 is omitted,
    retrying t1 (or sequential t2 ingestion) must chronologically recover [t0, t1, t2]
    without regressing last_valid_timestamps, duplicating points, or mutating on genuine
    unaccepted out-of-order events.
    """
    from unittest.mock import AsyncMock, patch
    import app.routers.telemetry as telemetry_router
    from app.models import TelemetryPayload
    from app.services.inference_service import (
        ensure_ml_published_if_needed,
        get_inference_engine,
        reset_inference_engine,
    )

    monkeypatch.setenv("ENABLE_ML_INFERENCE_ENGINE", "true")
    reset_inference_engine()

    try:
        user_id = "test_user_ordered_ml_recovery"
        _grant_consent(client, user_id)

        t0 = datetime(2026, 4, 21, 9, 0, 0, tzinfo=timezone.utc)
        t_unaccepted = datetime(2026, 4, 21, 9, 0, 5, tzinfo=timezone.utc)
        t1 = datetime(2026, 4, 21, 9, 0, 10, tzinfo=timezone.utc)
        t2 = datetime(2026, 4, 21, 9, 0, 20, tzinfo=timezone.utc)

        # Seed t0 -> DB [t0], ML [t0]
        assert (
            client.post(
                "/api/telemetry/ingest",
                json=_valid_payload(user_id, t0, lat=39.9800, lng=116.3100, hr_bpm=70),
            ).status_code
            == 200
        )

        # 1. t1 commits to SQLite, but commit_staged_ml_update raises -> DB [t0, t1], ML [t0]
        with patch.object(
            telemetry_router,
            "commit_staged_ml_update",
            new=AsyncMock(side_effect=RuntimeError("Simulated t1 pub outage")),
        ):
            with pytest.raises(RuntimeError, match="Simulated t1 pub outage"):
                client.post(
                    "/api/telemetry/ingest",
                    json=_valid_payload(user_id, t1, lat=39.9805, lng=116.3100, hr_bpm=74),
                )

        engine = get_inference_engine()
        assert engine.last_valid_timestamps[user_id].to_pydatetime() == t0
        assert [p["timestamp"].to_pydatetime() for p in engine.point_buffers[user_id]] == [t0]

        # 2. Newer t2 commits & publishes while t1 is still omitted -> DB [t0, t1, t2], ML [t0, t2]
        with patch.object(
            telemetry_router,
            "sync_valid_ml_backlog_if_needed",
            new=AsyncMock(return_value=None),
        ):
            r_t2 = client.post(
                "/api/telemetry/ingest",
                json=_valid_payload(user_id, t2, lat=39.9810, lng=116.3100, hr_bpm=76),
            )
        assert r_t2.status_code == 200
        assert engine.last_valid_timestamps[user_id].to_pydatetime() == t2
        assert [p["timestamp"].to_pydatetime() for p in engine.point_buffers[user_id]] == [t0, t2]

        # 3. Retry t1 (OUT_OF_ORDER gate vs DB watermark t2): must rebuild chronologically [t0, t1, t2]
        r_retry_t1 = client.post(
            "/api/telemetry/ingest",
            json=_valid_payload(user_id, t1, lat=39.9805, lng=116.3100, hr_bpm=74),
        )
        assert r_retry_t1.status_code == 200
        assert "risk_score" in r_retry_t1.json()
        assert engine.last_valid_timestamps[user_id].to_pydatetime() == t2
        assert [p["timestamp"].to_pydatetime() for p in engine.point_buffers[user_id]] == [t0, t1, t2]
        assert [p["timestamp"].to_pydatetime() for p in engine.trajectory_history_buffers[user_id]] == [t0, t1, t2]

        rows = asyncio.run(_fetch_rows(user_id))
        assert len(rows["history"]) == 3
        assert len(rows["wearables"]) == 3

        # 4. Subsequent retries of t1 + genuine unaccepted t_unaccepted must be idempotent no-ops
        p1 = TelemetryPayload(**_valid_payload(user_id, t1, lat=39.9805, lng=116.3100, hr_bpm=74))
        with patch.object(
            engine, "predict_telemetry_reading", wraps=engine.predict_telemetry_reading
        ) as spy_predict:
            r_retry_t1_again = client.post(
                "/api/telemetry/ingest",
                json=_valid_payload(user_id, t1, lat=39.9805, lng=116.3100, hr_bpm=74),
            )
            assert r_retry_t1_again.status_code == 200
            asyncio.run(ensure_ml_published_if_needed(p1))
            r_unaccepted = client.post(
                "/api/telemetry/ingest",
                json=_valid_payload(user_id, t_unaccepted, lat=39.9802, lng=116.3100, hr_bpm=72),
            )
            assert r_unaccepted.status_code == 200
            assert "risk_score" in r_unaccepted.json()
            assert spy_predict.call_count == 0

        assert engine.last_valid_timestamps[user_id].to_pydatetime() == t2
        assert [p["timestamp"].to_pydatetime() for p in engine.point_buffers[user_id]] == [t0, t1, t2]
        assert len(asyncio.run(_fetch_rows(user_id))["history"]) == 3

        # 5. Sequential backlog path: without patching sync_valid_ml_backlog_if_needed,
        # arriving t2 repairs missing committed t1 BEFORE staging t2 -> immediate [t0, t1, t2].
        user_seq = "test_user_ordered_ml_seq"
        _grant_consent(client, user_seq)
        assert (
            client.post(
                "/api/telemetry/ingest",
                json=_valid_payload(user_seq, t0, lat=39.9800, lng=116.3100, hr_bpm=70),
            ).status_code
            == 200
        )
        with patch.object(
            telemetry_router,
            "commit_staged_ml_update",
            new=AsyncMock(side_effect=RuntimeError("Simulated seq t1 pub outage")),
        ):
            with pytest.raises(RuntimeError, match="Simulated seq t1 pub outage"):
                client.post(
                    "/api/telemetry/ingest",
                    json=_valid_payload(user_seq, t1, lat=39.9805, lng=116.3100, hr_bpm=74),
                )
        assert [p["timestamp"].to_pydatetime() for p in engine.point_buffers[user_seq]] == [t0]

        r_seq_t2 = client.post(
            "/api/telemetry/ingest",
            json=_valid_payload(user_seq, t2, lat=39.9810, lng=116.3100, hr_bpm=76),
        )
        assert r_seq_t2.status_code == 200
        assert engine.last_valid_timestamps[user_seq].to_pydatetime() == t2
        assert [p["timestamp"].to_pydatetime() for p in engine.point_buffers[user_seq]] == [t0, t1, t2]
        assert [p["timestamp"].to_pydatetime() for p in engine.trajectory_history_buffers[user_seq]] == [t0, t1, t2]
        # Original user's buffers must stay untouched (cross-user isolation)
        assert [p["timestamp"].to_pydatetime() for p in engine.point_buffers[user_id]] == [t0, t1, t2]
    finally:
        reset_inference_engine()




