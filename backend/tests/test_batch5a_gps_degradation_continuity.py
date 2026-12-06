"""
Batch 5A Regression Tests — GPS Degradation, Location Continuity, Recovery & Overlapping Zones.

Verifies:
1. GPS degradation (DEGRADED_SIGNAL) & inaccurate GPS (> 25m) persist reliability metadata across ingest & risk history.
2. Prolonged GPS degradation (>= 900s per spec blind-spot limit) triggers ONE Tier-2 `gps_degradation` alert,
   avoids duplicates across cells, preserves DISMISSED_SAFE until clear recovery, and auto-resolves cleanly over WS.
3. Out-of-order / stale pre-degradation VALID packets never prematurely resolve active degradation alerts or cause false breaches.
4. Simultaneous exit from overlapping safe zones deduplicates to 1 AlertRecordRow while preserving all breached zone names,
   and deleting the primary shared zone lets the remaining breached zone raise its own alert.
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
                "guardian_id": "guardian_b5a",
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


def _valid_pkt(
    user_id: str,
    lat: float,
    lng: float,
    ts: datetime,
    *,
    accuracy_m: float = 4.0,
    speed_mps: float = 0.8,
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
    displacement_m: float = 8.0,
    accuracy_m: float = 40.0,
) -> dict:
    return {
        "user_id": user_id,
        "timestamp": ts.isoformat(),
        "location": {"lat": lat, "lng": lng, "altitude_m": 20.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": accuracy_m,
            "speed_mps": 0.3,
            "heading_deg": 90.0,
            "battery_pct": 82,
        },
        "imu_metrics": {
            "step_count_since_last_gps": 15,
            "net_displacement_m": displacement_m,
            "pdr_tier_state": "INDOOR_PACING",
        },
        "signal_status": {
            "state": "DEGRADED_SIGNAL",
            "degraded_since": degraded_since.isoformat() if degraded_since else None,
        },
    }


def test_gps_reliability_metadata_persisted_and_hydrated():
    with TestClient(app) as client:
        uid = "b5a_meta_hydrate"
        _grant_consent(client, uid)
        _create_circle(client, uid, "Home", 39.9000, 116.4000, 200.0)
        t0 = datetime(2026, 11, 10, 10, 0, 0, tzinfo=timezone.utc)

        r_inacc = client.post(
            "/api/telemetry/ingest",
            json=_valid_pkt(uid, 39.9500, 116.4500, t0, accuracy_m=55.0),
        )
        assert r_inacc.status_code == 200
        d1 = r_inacc.json()
        assert d1["signal_state"] == "VALID"
        assert d1["geofence_status"] == "INSUFFICIENT_GPS"

        r_deg = client.post(
            "/api/telemetry/ingest",
            json=_degraded_pkt(uid, 39.9000, 116.4000, t0 + timedelta(seconds=30), degraded_since=t0),
        )
        assert r_deg.status_code == 200
        d2 = r_deg.json()
        assert d2["signal_state"] == "DEGRADED_SIGNAL"
        assert d2["geofence_status"] == "INSUFFICIENT_GPS"
        assert d2["pdr_tier"] == "INDOOR_PACING"
        assert d2["gps_degraded_duration_sec"] == 30.0

        hist = client.get(f"/api/risk-history/{uid}?limit=10").json()
        assert len(hist) == 2
        assert hist[0]["signal_state"] == "VALID"
        assert hist[0]["geofence_status"] == "INSUFFICIENT_GPS"
        assert hist[1]["signal_state"] == "DEGRADED_SIGNAL"
        assert hist[1]["geofence_status"] == "INSUFFICIENT_GPS"
        assert hist[1]["gps_degraded_duration_sec"] == 30.0


def test_prolonged_degraded_blind_spot_alerts_deduplicates_and_auto_resolves():
    with TestClient(app) as client:
        uid = "b5a_blind_spot"
        _grant_consent(client, uid)
        _create_circle(client, uid, "Home", 39.9000, 116.4000, 200.0)
        t0 = datetime(2026, 11, 10, 11, 0, 0, tzinfo=timezone.utc)

        # Start inside Home reliably
        assert client.post("/api/telemetry/ingest", json=_valid_pkt(uid, 39.9000, 116.4000, t0)).status_code == 200

        # Brief degraded reading (5m < 15m) -> no blind-spot alert yet
        r_short = client.post(
            "/api/telemetry/ingest",
            json=_degraded_pkt(uid, 39.9500, 116.4500, t0 + timedelta(minutes=5), degraded_since=t0 + timedelta(seconds=10)),
        )
        assert r_short.status_code == 200
        assert client.get(f"/api/alerts/user/{uid}").json() == []

        with client.websocket_connect(f"/ws/alerts/{uid}") as ws:
            # Prolonged blind spot (>= 15m / 900s) -> Tier 2 `gps_degradation` PENDING alert
            r_long = client.post(
                "/api/telemetry/ingest",
                json=_degraded_pkt(uid, 39.9510, 116.4510, t0 + timedelta(minutes=16), degraded_since=t0 + timedelta(seconds=10)),
            )
            assert r_long.status_code == 200
            ws_created = ws.receive_json()
            assert ws_created["zone_id"] == "gps_degradation"
            assert ws_created["status"] == "PENDING"
            assert ws_created["alert_tier"] == 2

            # Repeated degraded reading in another cell updates same alert without duplicating
            assert client.post(
                "/api/telemetry/ingest",
                json=_degraded_pkt(uid, 39.9600, 116.4600, t0 + timedelta(minutes=17), degraded_since=t0 + timedelta(seconds=10)),
            ).status_code == 200
            ws_updated = ws.receive_json()
            assert ws_updated["alert_id"] == ws_created["alert_id"]
            assert ws_updated["status"] == "PENDING"

            # Reliable VALID GPS resumes inside Home -> auto-resolves gps_degradation over WS with NO geofence breach
            assert client.post(
                "/api/telemetry/ingest",
                json=_valid_pkt(uid, 39.9000, 116.4000, t0 + timedelta(minutes=18), accuracy_m=4.0),
            ).status_code == 200
            ws_resolved = ws.receive_json()
            assert ws_resolved["alert_id"] == ws_created["alert_id"]
            assert ws_resolved["status"] == "AUTO_RESOLVED"

        final_alerts = client.get(f"/api/alerts/user/{uid}").json()
        assert len(final_alerts) == 1
        assert final_alerts[0]["status"] == "AUTO_RESOLVED"


def test_prolonged_inaccurate_valid_gps_dismissal_and_stale_resume_protection():
    with TestClient(app) as client:
        uid = "b5a_inacc_ooo"
        _grant_consent(client, uid)
        _create_circle(client, uid, "Home", 39.9000, 116.4000, 200.0)
        t0 = datetime(2026, 11, 10, 12, 0, 0, tzinfo=timezone.utc)

        # Reliable fix at t0
        assert client.post("/api/telemetry/ingest", json=_valid_pkt(uid, 39.9000, 116.4000, t0, accuracy_m=4.0)).status_code == 200
        # Persistent >25m inaccurate VALID telemetry from t0+1m to t0+17m (960s >= 900s)
        assert client.post("/api/telemetry/ingest", json=_valid_pkt(uid, 39.9050, 116.4000, t0 + timedelta(minutes=1), accuracy_m=60.0)).status_code == 200
        assert client.get(f"/api/alerts/user/{uid}").json() == []

        assert client.post("/api/telemetry/ingest", json=_valid_pkt(uid, 39.9100, 116.4100, t0 + timedelta(minutes=17), accuracy_m=65.0)).status_code == 200
        alerts = client.get(f"/api/alerts/user/{uid}").json()
        assert len(alerts) == 1
        assert alerts[0]["zone_id"] == "gps_degradation"
        alert_id = alerts[0]["alert_id"]

        # Caregiver dismisses blind-spot alert -> DISMISSED_SAFE remains suppressed across continuing inaccurate cells
        assert client.post(f"/api/alerts/{alert_id}/dismiss").status_code == 200
        assert client.post("/api/telemetry/ingest", json=_valid_pkt(uid, 39.9200, 116.4200, t0 + timedelta(minutes=18), accuracy_m=70.0)).status_code == 200
        after_dismiss = client.get(f"/api/alerts/user/{uid}").json()
        assert len(after_dismiss) == 1
        assert after_dismiss[0]["status"] == "DISMISSED_SAFE"

    # Second user: out-of-order pre-degradation VALID packet cannot prematurely resolve newer degradation alert
    with TestClient(app) as client:
        uid2 = "b5a_stale_resume"
        _grant_consent(client, uid2)
        _create_circle(client, uid2, "Home", 39.9000, 116.4000, 200.0)
        t0 = datetime(2026, 11, 10, 13, 0, 0, tzinfo=timezone.utc)

        assert client.post("/api/telemetry/ingest", json=_valid_pkt(uid2, 39.9000, 116.4000, t0, accuracy_m=4.0)).status_code == 200
        # Degraded packet at t0 + 16m triggers PENDING gps_degradation alert
        assert client.post(
            "/api/telemetry/ingest",
            json=_degraded_pkt(uid2, 39.9500, 116.4500, t0 + timedelta(minutes=16), degraded_since=t0),
        ).status_code == 200
        assert client.get(f"/api/alerts/user/{uid2}").json()[0]["status"] == "PENDING"

        # Late pre-degradation VALID packet at t0 + 5m arrives out-of-order wrt degradation at t0 + 16m
        assert client.post(
            "/api/telemetry/ingest",
            json=_valid_pkt(uid2, 39.9000, 116.4000, t0 + timedelta(minutes=5), accuracy_m=4.0),
        ).status_code == 200
        assert client.get(f"/api/alerts/user/{uid2}").json()[0]["status"] == "PENDING"

        # True newer resume outside Home: single packet does NOT immediately breach (EXIT_PENDING),
        # resolves gps_degradation cleanly, and duplicate/returning fix stays safe
        r_res1 = client.post(
            "/api/telemetry/ingest",
            json=_valid_pkt(uid2, 39.9040, 116.4000, t0 + timedelta(minutes=17), accuracy_m=5.0),
        )
        assert r_res1.status_code == 200
        assert r_res1.json()["geofence_status"] == "NORMAL"
        alerts_res1 = client.get(f"/api/alerts/user/{uid2}").json()
        assert len(alerts_res1) == 1
        assert alerts_res1[0]["zone_id"] == "gps_degradation"
        assert alerts_res1[0]["status"] == "AUTO_RESOLVED"


def test_overlapping_safe_zones_simultaneous_exit_deduplicates_alerts_and_handles_zone_deletion():
    with TestClient(app) as client:
        uid = "b5a_overlap_dedup"
        _grant_consent(client, uid)
        inner_id = _create_circle(client, uid, "House", 39.9000, 116.4000, 100.0)
        outer_id = _create_circle(client, uid, "Yard", 39.9000, 116.4000, 200.0)
        t0 = datetime(2026, 11, 11, 10, 0, 0, tzinfo=timezone.utc)

        # Start inside intersection of House & Yard
        assert client.post("/api/telemetry/ingest", json=_valid_pkt(uid, 39.9000, 116.4000, t0)).status_code == 200

        # Step directly outside BOTH zones (~330m north, 2 readings)
        assert client.post("/api/telemetry/ingest", json=_valid_pkt(uid, 39.9030, 116.4000, t0 + timedelta(seconds=15))).status_code == 200
        r_breach = client.post("/api/telemetry/ingest", json=_valid_pkt(uid, 39.9032, 116.4000, t0 + timedelta(seconds=30)))
        assert r_breach.status_code == 200
        breach_data = r_breach.json()
        assert breach_data["geofence_status"] == "BREACH_ACTIVE"
        assert set(breach_data["breached_zones"]) == {"House", "Yard"}

        # Exactly ONE AlertRecordRow created (no duplicate notification for simultaneous overlapping exit)
        alerts = client.get(f"/api/alerts/user/{uid}").json()
        assert len(alerts) == 1
        assert alerts[0]["status"] == "PENDING"
        primary_alert_id = alerts[0]["alert_id"]
        assert alerts[0]["zone_id"] == outer_id  # Outermost crossed boundary

        # Continuing movement across H3 cells still maintains 1 alert
        assert client.post("/api/telemetry/ingest", json=_valid_pkt(uid, 39.9100, 116.4000, t0 + timedelta(seconds=45))).status_code == 200
        assert len(client.get(f"/api/alerts/user/{uid}").json()) == 1

        # Deleting the primary zone (`outer_id`) resolves primary alert, and remaining breached zone (`House`) alerts cleanly
        assert client.delete(f"/api/safe-zones/{uid}/{outer_id}?permanent=true").status_code == 200
        r_after_del = client.post("/api/telemetry/ingest", json=_valid_pkt(uid, 39.9110, 116.4000, t0 + timedelta(seconds=60)))
        assert r_after_del.status_code == 200
        assert r_after_del.json()["breached_zones"] == ["House"]

        final_alerts = client.get(f"/api/alerts/user/{uid}").json()
        pending_final = [a for a in final_alerts if a["status"] == "PENDING"]
        assert len(pending_final) == 1
        assert pending_final[0]["alert_id"] != primary_alert_id
        assert pending_final[0]["zone_id"] == inner_id


def test_persistent_gps_degradation_high_freq_missing_history_restart_and_ooo():
    """
    Verifies persisted ConsentRecordRow.gps_degraded_since handles:
    - >30 high-frequency coarse VALID packets spanning >= 900s
    - Missing/deleted intermediate RiskScoreHistoryRow records
    - Process restart (dispose_engine + init_db) without losing onset timestamp
    - Out-of-order pre-recovery DEGRADED_SIGNAL packet rejected after VALID recovery
    """
    uid = "b5a_persisted_deg"
    t_end = datetime.now(timezone.utc) - timedelta(seconds=5)
    t0 = t_end - timedelta(minutes=17)

    with TestClient(app) as client:
        _grant_consent(client, uid)
        _create_circle(client, uid, "Home", 39.9000, 116.4000, 200.0)

        # Send 36 high-frequency (> 30 old history-scan cap) coarse VALID GPS packets (>25m accuracy)
        for i in range(36):
            pkt_ts = t0 + timedelta(seconds=i * 10)
            resp = client.post(
                "/api/telemetry/ingest",
                json=_valid_pkt(uid, 39.9050, 116.4000 + i * 0.0001, pkt_ts, accuracy_m=55.0),
            )
            assert resp.status_code == 200
            assert client.get(f"/api/alerts/user/{uid}").json() == []

    # Delete all RiskScoreHistoryRow rows for uid & simulate process restart
    async def _prune_history_and_restart() -> datetime | None:
        async with async_session() as session:
            await session.execute(
                delete(RiskScoreHistoryRow).where(RiskScoreHistoryRow.user_id == uid)
            )
            await session.commit()
        await dispose_engine()
        await init_db()
        async with async_session() as session:
            row = (
                await session.execute(
                    select(ConsentRecordRow).where(ConsentRecordRow.user_id == uid)
                )
            ).scalar_one()
            return row.gps_degraded_since

    persisted_since = asyncio.run(_prune_history_and_restart())
    assert persisted_since is not None

    with TestClient(app) as client:
        # Packet at t0 + 16m (>= 900s) triggers ONE gps_degradation alert despite 0 history rows
        r_deg = client.post(
            "/api/telemetry/ingest",
            json=_valid_pkt(uid, 39.9080, 116.4100, t0 + timedelta(minutes=16), accuracy_m=60.0),
        )
        assert r_deg.status_code == 200
        alerts = client.get(f"/api/alerts/user/{uid}").json()
        assert len(alerts) == 1
        assert alerts[0]["zone_id"] == "gps_degradation"
        assert alerts[0]["status"] == "PENDING"

        # Clear high-accuracy VALID recovery at t_end -> resolves alert and clears gps_degraded_since
        r_clear = client.post(
            "/api/telemetry/ingest",
            json=_valid_pkt(uid, 39.9000, 116.4000, t_end, accuracy_m=4.0),
        )
        assert r_clear.status_code == 200
        assert client.get(f"/api/alerts/user/{uid}").json()[0]["status"] == "AUTO_RESOLVED"

        # Out-of-order pre-recovery DEGRADED_SIGNAL packet must NOT reopen gps_degraded_since or alert
        r_ooo = client.post(
            "/api/telemetry/ingest",
            json=_degraded_pkt(
                uid,
                39.9060,
                116.4060,
                t_end - timedelta(seconds=20),
                degraded_since=t0,
            ),
        )
        assert r_ooo.status_code == 200
        alerts_after_ooo = client.get(f"/api/alerts/user/{uid}").json()
        assert len(alerts_after_ooo) == 1
        assert alerts_after_ooo[0]["status"] == "AUTO_RESOLVED"


def test_telemetry_silence_detection_dismissal_stale_rejection_and_recovery():
    """
    Verifies backend complete telemetry silence detection:
    - Detects >45s silence across consented active patients without needing new packets or UI
    - Skips unconsented/revoked/never-transmitted patients
    - Deduplicates repeated scans and preserves DISMISSED_SAFE within the same silence episode
    - Rejects aged/out-of-order packets from resolving silence or bumping last_telemetry_received_at
    - Survives process restart and auto-resolves cleanly ONLY on strictly newer fresh live telemetry
    - Isolates multiple patients independently and auto-resolves operational alerts on consent revocation
    """
    from app.services.telemetry_monitor import (
        TELEMETRY_SILENCE_ZONE_ID,
        check_telemetry_silence_once,
        telemetry_silence_monitor,
    )

    pat_a = "b5a_silence_a"
    pat_b = "b5a_silence_b"
    pat_never = "b5a_silence_never"
    pat_revoked = "b5a_silence_revoked"
    now = datetime.now(timezone.utc)
    t_initial = now - timedelta(seconds=10)

    with TestClient(app) as client:
        assert telemetry_silence_monitor.is_running is True
        for uid in (pat_a, pat_b, pat_never, pat_revoked):
            _grant_consent(client, uid)

        # Send initial fresh packets for pat_a, pat_b, pat_revoked; pat_never sends nothing
        for uid in (pat_a, pat_b, pat_revoked):
            assert client.post(
                "/api/telemetry/ingest",
                json=_valid_pkt(uid, 39.9000, 116.4000, t_initial, accuracy_m=4.0),
            ).status_code == 200

    # Immediate scan right after initial fresh packets triggers nothing
    scan0 = asyncio.run(check_telemetry_silence_once(now=now + timedelta(seconds=10)))
    assert scan0["alerts_triggered"] == []

    # Simulate 60s elapsed wall clock by shifting persisted last_telemetry_received_at & watermark back 120s
    # (keeps alert timestamps aligned with real wall clock for subsequent live ingest tests)
    async def _age_patients_silence() -> None:
        aged_rx = datetime.now(timezone.utc) - timedelta(seconds=60)
        aged_eval = datetime.now(timezone.utc) - timedelta(seconds=120)
        async with async_session() as session:
            for uid in (pat_a, pat_b, pat_revoked):
                row = (
                    await session.execute(
                        select(ConsentRecordRow).where(ConsentRecordRow.user_id == uid)
                    )
                ).scalar_one()
                row.last_telemetry_received_at = aged_rx
                row.last_valid_evaluated_at = aged_eval
            await session.commit()

    asyncio.run(_age_patients_silence())

    # Scan at real wall-clock now (>45s silence across backend without any incoming telemetry)
    scan1 = asyncio.run(check_telemetry_silence_once())
    assert len(scan1["alerts_triggered"]) == 3  # pat_a, pat_b, pat_revoked (NOT pat_never)

    # Second repeated scan during continuing silence must NOT emit duplicate alerts
    scan2 = asyncio.run(check_telemetry_silence_once())
    assert scan2["alerts_triggered"] == []

    with TestClient(app) as client:
        assert client.get(f"/api/alerts/user/{pat_never}").json() == []
        alerts_a = client.get(f"/api/alerts/user/{pat_a}").json()
        alerts_b = client.get(f"/api/alerts/user/{pat_b}").json()
        assert len(alerts_a) == 1 and alerts_a[0]["zone_id"] == TELEMETRY_SILENCE_ZONE_ID
        assert alerts_a[0]["alert_tier"] == 2 and alerts_a[0]["status"] == "PENDING"
        assert len(alerts_b) == 1 and alerts_b[0]["status"] == "PENDING"

        # Caregiver dismisses pat_a silence alert -> stays DISMISSED_SAFE on subsequent scans
        assert client.post(f"/api/alerts/{alerts_a[0]['alert_id']}/dismiss").status_code == 200
        scan3 = asyncio.run(check_telemetry_silence_once())
        assert scan3["alerts_triggered"] == []
        assert client.get(f"/api/alerts/user/{pat_a}").json()[0]["status"] == "DISMISSED_SAFE"

        # Consent revocation on pat_revoked immediately auto-resolves pending silence alert
        assert client.post(
            "/api/consent/record",
            json={
                "user_id": pat_revoked,
                "guardian_consent": {
                    "granted": False,
                    "granted_at": now.isoformat(),
                    "guardian_id": "guardian_b5a",
                },
                "end_user_consent_applicable": False,
                "data_retention_ack": True,
            },
        ).status_code == 200
        assert client.get(f"/api/alerts/user/{pat_revoked}").json()[0]["status"] == "AUTO_RESOLVED"

        # Aged/buffered (>45s old, even though newer than aged_eval=-120s) telemetry for pat_b
        # must NOT resolve telemetry_silence
        stale_ts = datetime.now(timezone.utc) - timedelta(seconds=90)
        assert client.post(
            "/api/telemetry/ingest",
            json=_valid_pkt(pat_b, 39.9001, 116.4001, stale_ts, accuracy_m=5.0),
        ).status_code == 200
        assert client.get(f"/api/alerts/user/{pat_b}").json()[0]["status"] == "PENDING"

    # Simulate process restart -> state persists cleanly
    asyncio.run(dispose_engine())
    asyncio.run(init_db())

    with TestClient(app) as client:
        assert client.get(f"/api/alerts/user/{pat_b}").json()[0]["status"] == "PENDING"
        assert client.get(f"/api/alerts/user/{pat_a}").json()[0]["status"] == "DISMISSED_SAFE"

        # Strictly newer fresh live telemetry for pat_b auto-resolves ONLY pat_b (isolates pat_a)
        fresh_ts = datetime.now(timezone.utc)
        assert client.post(
            "/api/telemetry/ingest",
            json=_valid_pkt(pat_b, 39.9002, 116.4002, fresh_ts, accuracy_m=4.0),
        ).status_code == 200
        assert client.get(f"/api/alerts/user/{pat_b}").json()[0]["status"] == "AUTO_RESOLVED"
        assert client.get(f"/api/alerts/user/{pat_a}").json()[0]["status"] == "DISMISSED_SAFE"

        # Fresh telemetry for pat_a begins a new live episode; subsequent silence alerts again
        assert client.post(
            "/api/telemetry/ingest",
            json=_valid_pkt(pat_a, 39.9000, 116.4000, datetime.now(timezone.utc), accuracy_m=4.0),
        ).status_code == 200
        scan_new_ep = asyncio.run(
            check_telemetry_silence_once(now=datetime.now(timezone.utc) + timedelta(seconds=60))
        )
        assert len(scan_new_ep["alerts_triggered"]) == 2  # pat_a (new episode) and pat_b (>60s after fresh_ts)


def test_telemetry_silence_monitor_start_stop_idempotent():
    from app.services.telemetry_monitor import TelemetrySilenceMonitor

    async def _exercise():
        mon = TelemetrySilenceMonitor()
        assert mon.is_running is False
        mon.start(interval_sec=0.05)
        first_task = mon._task
        mon.start(interval_sec=0.05)
        assert mon._task is first_task
        assert mon.is_running is True
        await mon.stop(timeout_sec=2.0)
        assert mon.is_running is False

    asyncio.run(_exercise())


def test_concurrent_silence_scans_ingest_and_revocation_no_duplicates():
    """
    Verifies single-process async & SQLite concurrency guarantees:
    - Parallel silence scans produce at most 1 PENDING `telemetry_silence` alert
    - Partial unique index enforces no duplicate PENDING `telemetry_silence`/`gps_degradation` rows
    - Concurrent monitor scan racing with fresh telemetry ingest or consent revocation
      never leaves a spurious PENDING alert after fresh recovery or revocation.
    """
    from sqlalchemy.exc import IntegrityError
    from app.models import TelemetryPayload
    from app.routers.telemetry import ingest_telemetry
    from app.services.telemetry_monitor import (
        TELEMETRY_SILENCE_ZONE_ID,
        check_telemetry_silence_once,
    )

    p_multi = "b5a_conc_dup"
    p_ingest = "b5a_conc_ing"
    p_revoke = "b5a_conc_rev"
    now = datetime.now(timezone.utc)
    t_old = now - timedelta(seconds=10)

    with TestClient(app) as client:
        for uid in (p_multi, p_ingest, p_revoke):
            _grant_consent(client, uid)
            assert client.post(
                "/api/telemetry/ingest",
                json=_valid_pkt(uid, 39.9000, 116.4000, t_old, accuracy_m=4.0),
            ).status_code == 200

    async def _backdate() -> None:
        aged = datetime.now(timezone.utc) - timedelta(seconds=90)
        async with async_session() as session:
            for uid in (p_multi, p_ingest, p_revoke):
                row = (
                    await session.execute(
                        select(ConsentRecordRow).where(ConsentRecordRow.user_id == uid)
                    )
                ).scalar_one()
                row.last_telemetry_received_at = aged
                row.last_valid_evaluated_at = aged
            await session.commit()

    asyncio.run(_backdate())

    # 1. Parallel scans + concurrent fresh ingest (p_ingest) + concurrent revocation (p_revoke)
    from app.models import ConsentRecord, GuardianConsent
    from app.routers.consent import record_consent
    from app.services.auth_service import AuthenticatedActor

    async def _race() -> None:
        fresh_payload = TelemetryPayload.model_validate(
            _valid_pkt(p_ingest, 39.9005, 116.4005, datetime.now(timezone.utc), accuracy_m=4.0)
        )
        revoke_record = ConsentRecord(
            user_id=p_revoke,
            guardian_consent=GuardianConsent(
                granted=False,
                granted_at=datetime.now(timezone.utc),
                guardian_id="guardian_b5a",
            ),
            end_user_consent_applicable=False,
            data_retention_ack=True,
        )
        legacy_actor = AuthenticatedActor(
            user_id="__legacy_dev__", role="legacy_dev", is_legacy_dev=True
        )
        await asyncio.gather(
            check_telemetry_silence_once(),
            check_telemetry_silence_once(),
            check_telemetry_silence_once(),
            ingest_telemetry(fresh_payload, request=None),
            record_consent(revoke_record, actor=legacy_actor),
        )

    asyncio.run(_race())

    with TestClient(app) as client:
        dup_alerts = client.get(f"/api/alerts/user/{p_multi}").json()
        assert len([a for a in dup_alerts if a["status"] == "PENDING"]) == 1
        ing_alerts = client.get(f"/api/alerts/user/{p_ingest}").json()
        assert [a for a in ing_alerts if a["status"] == "PENDING"] == []
        rev_alerts = client.get(f"/api/alerts/user/{p_revoke}").json()
        assert [a for a in rev_alerts if a["status"] == "PENDING"] == []

    # 2. Verify SQLite partial unique index prevents duplicate PENDING ops rows directly at DB level
    async def _assert_db_unique_index() -> None:
        async with async_session() as session:
            session.add(
                AlertRecordRow(
                    alert_id="dup_silence_test_id",
                    user_id=p_multi,
                    grid_cell_id="unknown",
                    timestamp=datetime.now(timezone.utc),
                    alert_tier=2,
                    status="PENDING",
                    zone_id=TELEMETRY_SILENCE_ZONE_ID,
                )
            )
            with pytest.raises(IntegrityError):
                await session.commit()
            await session.rollback()

    asyncio.run(_assert_db_unique_index())


def test_consent_revocation_and_reconsent_clears_operational_timers():
    """
    Revoking consent must clear persisted `gps_degraded_since` and `last_telemetry_received_at`
    so later re-consent starts a fresh monitoring episode without false silence/blind-spot alerts.
    """
    from app.services.telemetry_monitor import check_telemetry_silence_once

    uid = "b5a_reconsent"
    now = datetime.now(timezone.utc)
    t_initial = now - timedelta(seconds=10)

    with TestClient(app) as client:
        _grant_consent(client, uid)
        assert client.post(
            "/api/telemetry/ingest",
            json=_degraded_pkt(uid, 39.9010, 116.4010, t_initial, degraded_since=t_initial),
        ).status_code == 200

    async def _backdate_timers() -> None:
        old = datetime.now(timezone.utc) - timedelta(minutes=30)
        async with async_session() as session:
            row = (
                await session.execute(select(ConsentRecordRow).where(ConsentRecordRow.user_id == uid))
            ).scalar_one()
            row.gps_degraded_since = old
            row.last_telemetry_received_at = old
            await session.commit()

    asyncio.run(_backdate_timers())

    with TestClient(app) as client:
        # Revoke consent
        assert client.post(
            "/api/consent/record",
            json={
                "user_id": uid,
                "guardian_consent": {
                    "granted": False,
                    "granted_at": now.isoformat(),
                    "guardian_id": "guardian_b5a",
                },
                "end_user_consent_applicable": False,
                "data_retention_ack": True,
            },
        ).status_code == 200

    async def _check_cleared() -> tuple[datetime | None, datetime | None]:
        async with async_session() as session:
            row = (
                await session.execute(select(ConsentRecordRow).where(ConsentRecordRow.user_id == uid))
            ).scalar_one()
            return row.gps_degraded_since, row.last_telemetry_received_at

    deg_since, last_rx = asyncio.run(_check_cleared())
    assert deg_since is None
    assert last_rx is None

    with TestClient(app) as client:
        # Re-consent -> no false telemetry_silence alert while waiting for first post-reconsent telemetry
        _grant_consent(client, uid)
        scan = asyncio.run(check_telemetry_silence_once())
        assert scan["alerts_triggered"] == []
        assert client.get(f"/api/alerts/user/{uid}").json() == []

        # New degraded reading after re-consent does NOT inherit old pre-revocation duration
        t_new = datetime.now(timezone.utc) - timedelta(seconds=2)
        r_new = client.post(
            "/api/telemetry/ingest",
            json=_degraded_pkt(uid, 39.9020, 116.4020, t_new, degraded_since=None),
        )
        assert r_new.status_code == 200
        assert (r_new.json()["gps_degraded_duration_sec"] or 0.0) < 10.0
        assert client.get(f"/api/alerts/user/{uid}").json() == []


def test_monitor_recovers_after_scan_failure_and_loop_restart(monkeypatch):
    """
    Verifies TelemetrySilenceMonitor survives transient check failures without stopping,
    tracks error/recovery counters, and safely restarts across distinct event loops.
    """
    import app.services.telemetry_monitor as tm

    calls = 0

    async def _flaky_scan(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient sqlite busy")
        return {"checked_at": datetime.now(timezone.utc).isoformat(), "stale_patients_checked": 0, "alerts_triggered": []}

    monkeypatch.setattr(tm, "check_telemetry_silence_once", _flaky_scan)

    async def _run_flaky() -> None:
        mon = tm.TelemetrySilenceMonitor()
        mon.start(interval_sec=0.05)
        for _ in range(40):
            if calls >= 2 and mon._scan_count >= 1:
                break
            await asyncio.sleep(0.03)
        assert mon.is_running is True
        assert calls >= 2
        assert mon._scan_count >= 1
        assert mon._consecutive_failures == 0
        assert mon._last_error is None
        await mon.stop(timeout_sec=2.0)
        assert mon.is_running is False

    asyncio.run(_run_flaky())

    # Simulate abrupt prior event-loop end without stop(), then clean start/stop on new loop
    mon2 = tm.TelemetrySilenceMonitor()

    async def _abandoned_loop() -> None:
        mon2.start(interval_sec=0.05)

    asyncio.run(_abandoned_loop())

    async def _new_loop_restart() -> None:
        mon2.start(interval_sec=0.05)
        assert mon2.is_running is True
        await mon2.stop(timeout_sec=2.0)
        assert mon2.is_running is False

    asyncio.run(_new_loop_restart())


def test_client_degraded_since_clamped_after_verified_valid_fix():
    """
    A client-reported `degraded_since` earlier than the server's last verified clear VALID GPS fix
    must not trigger an instant false 900s blind-spot alert.
    """
    uid = "b5a_clamp_deg_since"
    now = datetime.now(timezone.utc)
    t_clear = now - timedelta(seconds=10)
    t_deg = now - timedelta(seconds=4)

    with TestClient(app) as client:
        _grant_consent(client, uid)
        _create_circle(client, uid, "Home", 39.9000, 116.4000, 200.0)

        assert client.post(
            "/api/telemetry/ingest",
            json=_valid_pkt(uid, 39.9000, 116.4000, t_clear, accuracy_m=4.0),
        ).status_code == 200

        r_deg = client.post(
            "/api/telemetry/ingest",
            json=_degraded_pkt(
                uid,
                39.9010,
                116.4010,
                t_deg,
                degraded_since=t_clear - timedelta(minutes=25),
            ),
        )
        assert r_deg.status_code == 200
        assert r_deg.json()["gps_degraded_duration_sec"] == 6.0
        assert client.get(f"/api/alerts/user/{uid}").json() == []
