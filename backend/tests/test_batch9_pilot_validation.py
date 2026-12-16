"""
Batch 9 — Controlled Pilot Validation & Release Gate Tests.

Validates realistic end-to-end journeys, combined fault/stress scenarios, concurrent operations,
and clean-environment production deployment using synthetic patient & caregiver data only.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _BACKEND_DIR.parent
for p in (str(_BACKEND_DIR), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select
from starlette.websockets import WebSocketDisconnect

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
    async_session,
    dispose_engine,
    init_db,
)
from app.main import app
from app.models import AlertStatus, CompanionSessionStatus
from app.services.inference_service import reset_inference_engine
from app.services.telemetry_monitor import telemetry_silence_monitor
from app.state_machines.behavioral_escalation import reset_behavioral_state
from app.state_machines.group_separation import evaluate_group_separation
from app.websocket import risk_stream

_PILOT_SECRET = "pilot_gate_jwt_secret_minimum_32_bytes_key_value_b9"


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
    risk_stream._risk_connections.clear()
    risk_stream._alert_connections.clear()
    risk_stream._ws_socket_actors.clear()
    asyncio.run(_clean())
    yield
    reset_inference_engine()
    reset_behavioral_state()
    risk_stream._risk_connections.clear()
    risk_stream._alert_connections.clear()
    risk_stream._ws_socket_actors.clear()


def _grant_consent(client: TestClient, user_id: str, *, granted: bool = True, guardian_id: str = "cg_pilot_1") -> None:
    res = client.post(
        "/api/consent/record",
        json={
            "user_id": user_id,
            "guardian_consent": {
                "granted": granted,
                "granted_at": datetime.now(timezone.utc).isoformat(),
                "guardian_id": guardian_id,
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    )
    assert res.status_code == 200


def _create_circle(
    client: TestClient,
    user_id: str,
    name: str,
    lat: float,
    lng: float,
    radius_m: float,
) -> str:
    res = client.post(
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
    assert res.status_code == 201
    return res.json()["zone_id"]


def _telemetry_pkt(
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
        "location": {"lat": lat, "lng": lng, "altitude_m": 15.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": accuracy_m,
            "speed_mps": speed_mps,
            "heading_deg": 90.0,
            "battery_pct": 88,
        },
        "signal_status": {"state": "VALID"},
    }


def _seed_hr(user_id: str, bpm: int, ts: datetime) -> None:
    async def _insert():
        async with async_session() as session:
            session.add(
                WearableReadingRow(
                    user_id=user_id,
                    timestamp=ts,
                    heart_rate_bpm=int(bpm),
                    wear_state="ON_WRIST",
                    sensor_status="NOMINAL",
                )
            )
            await session.commit()

    asyncio.run(_insert())


def _setup_active_companion(
    client: TestClient,
    patient_id: str,
    comp_lat: float,
    comp_lng: float,
    ts: datetime,
) -> tuple[str, str]:
    create_res = client.post(
        "/api/companion/sessions/create",
        json={"patient_id": patient_id, "validity_minutes": 90},
    )
    assert create_res.status_code == 200
    session_id = create_res.json()["session_id"]
    invite_token = create_res.json()["invite_token"]

    consent_res = client.post(
        "/api/companion/invite/consent",
        json={"invite_token": invite_token, "granted": True, "companion_alias": "Pilot Companion"},
    )
    assert consent_res.status_code == 200

    loc_res = client.post(
        f"/api/companion/sessions/{session_id}/location",
        json={
            "companion_token": invite_token,
            "lat": comp_lat,
            "lng": comp_lng,
            "accuracy_m": 4.0,
            "timestamp": ts.isoformat(),
        },
    )
    assert loc_res.status_code == 200
    return session_id, invite_token


def _trigger_separation(client: TestClient, patient_id: str, start_ts: datetime) -> str:
    # Two separated points (~260m north of companion at 37.7749, -122.4194)
    for step in range(2):
        res = asyncio.run(
            evaluate_group_separation(
                patient_id=patient_id,
                patient_lat=37.7772 + step * 0.0002,
                patient_lng=-122.4194,
                patient_accuracy_m=4.0,
                patient_timestamp=start_ts + timedelta(seconds=step * 2),
            )
        )
    assert res.status == "SEPARATED"
    assert res.alert_id is not None
    return res.alert_id


def test_b9_companion_termination_and_consent_revoke_resolve_separation_alerts():
    """
    Orphaned group_separation PENDING alerts must auto-resolve (DB + WS + GroupSeparationStateRow)
    when a companion stops sharing, a caregiver ends the session, or patient consent is revoked.
    """
    base_ts = datetime.now(timezone.utc) - timedelta(seconds=20)

    with TestClient(app) as client:
        # Case A: Companion stop-sharing auto-resolves active PENDING alert & pushes WS update
        uid_stop = "b9_comp_stop"
        _grant_consent(client, uid_stop)
        sid_stop, tok_stop = _setup_active_companion(client, uid_stop, 37.7749, -122.4194, base_ts)
        with client.websocket_connect(f"/ws/alerts/{uid_stop}") as ws:
            alert_stop = _trigger_separation(client, uid_stop, base_ts + timedelta(seconds=2))
            first_msg = ws.receive_json()
            assert first_msg["alert_id"] == alert_stop
            assert first_msg["status"] == "PENDING"

            stop_res = client.post(
                f"/api/companion/sessions/{sid_stop}/stop-sharing",
                json={"companion_token": tok_stop},
            )
            assert stop_res.status_code == 200
            resolved_msg = ws.receive_json()
            assert resolved_msg["alert_id"] == alert_stop
            assert resolved_msg["zone_id"] == "group_separation"
            assert resolved_msg["status"] == "AUTO_RESOLVED"

        pending_after_stop = client.get(f"/api/alerts/user/{uid_stop}", params={"status": "PENDING"}).json()
        assert pending_after_stop == []

        # Case B: Caregiver ending companion session auto-resolves active PENDING alert & pushes WS
        uid_end = "b9_comp_end"
        _grant_consent(client, uid_end)
        sid_end, _ = _setup_active_companion(client, uid_end, 37.7749, -122.4194, base_ts)
        with client.websocket_connect(f"/ws/alerts/{uid_end}") as ws:
            alert_end = _trigger_separation(client, uid_end, base_ts + timedelta(seconds=2))
            assert ws.receive_json()["alert_id"] == alert_end

            end_res = client.post(f"/api/companion/sessions/{sid_end}/end")
            assert end_res.status_code == 200
            resolved_msg = ws.receive_json()
            assert resolved_msg["alert_id"] == alert_end
            assert resolved_msg["status"] == "AUTO_RESOLVED"

        # Case C: Consent revocation revokes session, auto-resolves separation alert, resets state, closes WS
        uid_rev = "b9_comp_revoke"
        _grant_consent(client, uid_rev)
        _setup_active_companion(client, uid_rev, 37.7749, -122.4194, base_ts)
        with client.websocket_connect(f"/ws/alerts/{uid_rev}") as ws:
            alert_rev = _trigger_separation(client, uid_rev, base_ts + timedelta(seconds=2))
            assert ws.receive_json()["alert_id"] == alert_rev

            _grant_consent(client, uid_rev, granted=False)
            with pytest.raises(WebSocketDisconnect) as exc_ws:
                ws.receive_text()
            assert exc_ws.value.code == 1008

        async def _verify_revoked_db():
            async with async_session() as session:
                alert = (
                    await session.execute(select(AlertRecordRow).where(AlertRecordRow.alert_id == alert_rev))
                ).scalar_one()
                sep = (
                    await session.execute(
                        select(GroupSeparationStateRow).where(GroupSeparationStateRow.patient_id == uid_rev)
                    )
                ).scalar_one()
                sess_row = (
                    await session.execute(
                        select(CompanionSessionRow).where(CompanionSessionRow.patient_id == uid_rev)
                    )
                ).scalar_one()
                assert alert.status == AlertStatus.AUTO_RESOLVED.value
                assert sep.status == "ACCOMPANIMENT_UNVERIFIED"
                assert sep.active_alert_id is None
                assert sess_row.status == CompanionSessionStatus.REVOKED.value

        asyncio.run(_verify_revoked_db())


def test_b9_overlapping_zones_companion_arousal_ooo_and_reunification_journey():
    """
    Realistic combined pilot journey:
    - Overlapping safe zones exited simultaneously deduplicate into one shared geofence breach alert
      while preserving per-zone BREACHED state on both GeofenceStateRow entries.
    - Companion separation with elevated HR escalates group_separation alert to Tier 3 independently.
    - Duplicate & out-of-order telemetry is ignored without losing state.
    - Companion reunification resolves group_separation without prematurely resolving the zone breach;
      subsequent zone re-entry resolves the geofence breach cleanly across DB/REST/WS.
    """
    uid = "b9_combined_journey"
    t0 = datetime.now(timezone.utc) - timedelta(seconds=45)

    with TestClient(app) as client:
        _grant_consent(client, uid)
        z_home = _create_circle(client, uid, "Home Zone", 37.7749, -122.4194, 80.0)
        z_garden = _create_circle(client, uid, "Garden Annex", 37.7751, -122.4194, 70.0)

        # Baseline normal HR followed by elevated arousal HR
        for idx, bpm in enumerate([72, 74, 73, 75]):
            _seed_hr(uid, bpm, t0 + timedelta(seconds=idx * 4))
        _seed_hr(uid, 118, t0 + timedelta(seconds=20))

        # Companion remains at Home anchor while patient exits both overlapping zones
        sid, tok = _setup_active_companion(client, uid, 37.7749, -122.4194, t0 + timedelta(seconds=18))

        # 2 telemetry packets inside both overlapping zones first
        for step in range(2):
            r_in = client.post(
                "/api/telemetry/ingest",
                json=_telemetry_pkt(uid, 37.7750, -122.4194, t0 + timedelta(seconds=22 + step * 2)),
            )
            assert r_in.status_code == 200

        with client.websocket_connect(f"/ws/alerts/{uid}") as ws:
            # Move ~320m north (outside Home & Garden, and > 50m from companion) for 2 debounced steps
            for step in range(2):
                r_out = client.post(
                    "/api/telemetry/ingest",
                    json=_telemetry_pkt(
                        uid,
                        37.7779 + step * 0.0001,
                        -122.4194,
                        t0 + timedelta(seconds=26 + step * 2),
                        speed_mps=1.4,
                    ),
                )
                assert r_out.status_code == 200

            pending = client.get(f"/api/alerts/user/{uid}", params={"status": "PENDING"}).json()
            by_zone = {a["zone_id"]: a for a in pending}
            gf_alerts = [a for a in pending if a["zone_id"] in (z_home, z_garden)]
            assert len(gf_alerts) == 1
            gf_alert_id = gf_alerts[0]["alert_id"]
            assert "group_separation" in by_zone
            sep_alert_id = by_zone["group_separation"]["alert_id"]
            assert by_zone["group_separation"]["alert_tier"] == 3

            # Phase 1 WS assertions: exact 2 PENDING alert pushes (overlapping zone breach + Tier 3 separation)
            exit_ws = [ws.receive_json() for _ in range(2)]
            exit_by_id = {m["alert_id"]: m for m in exit_ws}
            assert set(exit_by_id.keys()) == {gf_alert_id, sep_alert_id}
            assert exit_by_id[gf_alert_id]["status"] == "PENDING"
            assert exit_by_id[sep_alert_id]["status"] == "PENDING"
            assert exit_by_id[sep_alert_id]["zone_id"] == "group_separation"
            assert exit_by_id[sep_alert_id]["alert_tier"] == 3

            async def _check_both_zones_breached():
                async with async_session() as session:
                    rows = (
                        await session.execute(select(GeofenceStateRow).where(GeofenceStateRow.user_id == uid))
                    ).scalars().all()
                    by_id = {r.zone_id: r for r in rows}
                    assert by_id[z_home].state == "BREACHED"
                    assert by_id[z_garden].state == "BREACHED"
                    assert by_id[z_home].active_alert_id == gf_alert_id
                    assert by_id[z_garden].active_alert_id == gf_alert_id

            asyncio.run(_check_both_zones_breached())

            # Duplicate and older out-of-order packets must not regress geofence or separation alerts
            r_dup = client.post(
                "/api/telemetry/ingest",
                json=_telemetry_pkt(uid, 37.7749, -122.4194, t0 + timedelta(seconds=28)),
            )
            r_ooo = client.post(
                "/api/telemetry/ingest",
                json=_telemetry_pkt(uid, 37.7749, -122.4194, t0 + timedelta(seconds=23)),
            )
            assert r_dup.status_code == 200
            assert r_ooo.status_code == 200

            still_pending_ids = {a["alert_id"] for a in client.get(f"/api/alerts/user/{uid}", params={"status": "PENDING"}).json()}
            assert still_pending_ids == {gf_alert_id, sep_alert_id}

            # Companion moves to patient location (~320m north) -> reunification resolves separation only
            comp_upd = client.post(
                f"/api/companion/sessions/{sid}/location",
                json={
                    "companion_token": tok,
                    "lat": 37.7780,
                    "lng": -122.4194,
                    "accuracy_m": 4.0,
                    "timestamp": (t0 + timedelta(seconds=31)).isoformat(),
                },
            )
            assert comp_upd.status_code == 200

            # Refresh patient telemetry while reunited -> confirms WITH_COMPANION (2 readings)
            for step in range(2):
                r_re = client.post(
                    "/api/telemetry/ingest",
                    json=_telemetry_pkt(
                        uid,
                        37.7780,
                        -122.4194,
                        t0 + timedelta(seconds=33 + step * 2),
                    ),
                )
                assert r_re.status_code == 200

            # Phase 2 WS assertions: 2 ongoing breach timestamp refreshes + 1 exact separation AUTO_RESOLVED
            rejoin_ws = [ws.receive_json() for _ in range(3)]
            assert {m["alert_id"] for m in rejoin_ws} == {gf_alert_id, sep_alert_id}
            assert any(
                m["alert_id"] == sep_alert_id and m["zone_id"] == "group_separation" and m["status"] == "AUTO_RESOLVED"
                for m in rejoin_ws
            )

            pending_after_rejoin = client.get(f"/api/alerts/user/{uid}", params={"status": "PENDING"}).json()
            assert [a["alert_id"] for a in pending_after_rejoin] == [gf_alert_id]

            # Companion walks back inside Home & Garden zones with patient -> both return safely
            comp_back = client.post(
                f"/api/companion/sessions/{sid}/location",
                json={
                    "companion_token": tok,
                    "lat": 37.7750,
                    "lng": -122.4194,
                    "accuracy_m": 4.0,
                    "timestamp": (t0 + timedelta(seconds=36)).isoformat(),
                },
            )
            assert comp_back.status_code == 200

            # Patient returns inside Home & Garden zones (2 debounced entry points) -> safe-zone alert auto-resolves
            for step in range(2):
                r_home = client.post(
                    "/api/telemetry/ingest",
                    json=_telemetry_pkt(
                        uid,
                        37.7750,
                        -122.4194,
                        t0 + timedelta(seconds=37 + step * 2),
                    ),
                )
                assert r_home.status_code == 200

            # Phase 3 WS assertion: exact safe-zone AUTO_RESOLVED event
            home_ws = ws.receive_json()
            assert home_ws["alert_id"] == gf_alert_id
            assert home_ws["status"] == "AUTO_RESOLVED"

            final_pending = client.get(f"/api/alerts/user/{uid}", params={"status": "PENDING"}).json()
            assert final_pending == []


def test_b9_db_unavailability_recovery_and_ingest_rollback_safety(monkeypatch):
    """
    Simulate DB outage -> monitor degradation & 503 readiness -> recovery -> 200 readiness,
    plus mid-transaction ingest failure leaving persisted state intact and recoverable.
    """
    uid = "b9_db_fault"
    now = datetime.now(timezone.utc) - timedelta(seconds=5)

    with TestClient(app) as client:
        _grant_consent(client, uid)
        assert client.get("/ready").status_code == 200

        # Simulate monitor DB outages crossing threshold (>= 3 consecutive failures)
        async def _fail_scan(*, threshold_seconds: float = 45.0):
            raise RuntimeError("simulated sqlite unavailability")

        monkeypatch.setattr("app.services.telemetry_monitor.check_telemetry_silence_once", _fail_scan)

        async def _drive_failures():
            for _ in range(3):
                try:
                    await _fail_scan()
                except Exception as exc:
                    telemetry_silence_monitor._consecutive_failures += 1
                    telemetry_silence_monitor._last_error = f"{type(exc).__name__}: {exc}"

        client.portal.call(_drive_failures)
        r_deg = client.get("/ready")
        assert r_deg.status_code == 503
        assert r_deg.json()["status"] == "degraded"
        assert r_deg.json()["checks"]["telemetry_monitor"]["healthy"] is False

        # Restore DB/monitor scan and confirm clean readiness recovery
        monkeypatch.undo()
        telemetry_silence_monitor._consecutive_failures = 0
        telemetry_silence_monitor._last_error = None
        r_rec = client.get("/ready")
        assert r_rec.status_code == 200
        assert r_rec.json()["status"] == "ready"

        # Baseline valid packet commits cleanly
        ok_res = client.post(
            "/api/telemetry/ingest",
            json=_telemetry_pkt(uid, 37.7749, -122.4194, now),
        )
        assert ok_res.status_code == 200

        # Inject transient failure inside geofence persistence during ingest -> rolls back cleanly
        async def _fail_geofence(*_args, **_kwargs):
            raise RuntimeError("simulated disk I/O error during commit")

        monkeypatch.setattr("app.routers.telemetry.evaluate_patient_geofence_boundaries", _fail_geofence)
        with pytest.raises(RuntimeError, match="simulated disk I/O error"):
            client.post(
                "/api/telemetry/ingest",
                json=_telemetry_pkt(uid, 37.7755, -122.4194, now + timedelta(seconds=2)),
            )
        monkeypatch.undo()

        # Verify consent + initial history survived and next packet recovers normally
        hist = client.get(f"/api/risk-history/{uid}")
        assert hist.status_code == 200
        assert len(hist.json()) == 1

        recover_res = client.post(
            "/api/telemetry/ingest",
            json=_telemetry_pkt(uid, 37.7756, -122.4194, now + timedelta(seconds=4)),
        )
        assert recover_res.status_code == 200
        assert len(client.get(f"/api/risk-history/{uid}").json()) == 2


def test_b9_concurrent_dismissals_lockout_and_telemetry_ingest_race():
    """
    Simultaneous alert dismissals + concurrent telemetry ingestions must remain atomic:
    - Duplicate dismissals of the same alert produce 1 'dismissed' and rest 'already_dismissed'.
    - 4th dismissal in the same grid cell triggers recalibration lockout and keeps alert PENDING.
    - Concurrent telemetry ingestion never corrupts state or raises database-locked errors.
    """
    uid = "b9_concurrency"
    cell_id = f"cell_b9_{uuid4().hex[:8]}"
    now = datetime.now(timezone.utc) - timedelta(seconds=30)

    async def _seed_alerts() -> list[str]:
        alert_ids: list[str] = []
        async with async_session() as session:
            for idx in range(4):
                aid = f"alert_b9_{idx}_{uuid4().hex[:6]}"
                alert_ids.append(aid)
                session.add(
                    AlertRecordRow(
                        alert_id=aid,
                        user_id=uid,
                        grid_cell_id=cell_id,
                        timestamp=now + timedelta(seconds=idx),
                        alert_tier=2,
                        status=AlertStatus.PENDING.value,
                        zone_id="zone_b9",
                    )
                )
            await session.commit()
        return alert_ids

    with TestClient(app) as client:
        _grant_consent(client, uid)
    alert_ids = asyncio.run(_seed_alerts())

    async def _run_concurrent():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            # Race 5 duplicate dismissals on alert 0 simultaneously alongside telemetry ingestion
            dismiss_calls = [
                ac.post(
                    f"/api/alerts/{alert_ids[0]}/dismiss",
                    json={"alert_id": alert_ids[0], "dismissed_by": "cg_b9", "notes": "ok"},
                )
                for _ in range(5)
            ]
            telem_calls = [
                ac.post(
                    "/api/telemetry/ingest",
                    json=_telemetry_pkt(uid, 37.7749, -122.4194, now + timedelta(seconds=10 + i * 2)),
                )
                for i in range(4)
            ]
            results = await asyncio.gather(*(dismiss_calls + telem_calls))

            dismiss_resps = results[:5]
            telem_resps = results[5:]
            assert all(r.status_code == 200 for r in dismiss_resps)
            assert all(r.status_code == 200 for r in telem_resps)

            statuses = [r.json()["status"] for r in dismiss_resps]
            assert statuses.count("dismissed") == 1
            assert statuses.count("already_dismissed") == 4

            # Dismiss alerts 1 and 2 sequentially, then verify alert 3 hits recalibration_required
            for aid in alert_ids[1:3]:
                r = await ac.post(
                    f"/api/alerts/{aid}/dismiss",
                    json={"alert_id": aid, "dismissed_by": "cg_b9", "notes": "safe"},
                )
                assert r.status_code == 200
                assert r.json()["status"] == "dismissed"

            lockout = await ac.post(
                f"/api/alerts/{alert_ids[3]}/dismiss",
                json={"alert_id": alert_ids[3], "dismissed_by": "cg_b9", "notes": "fourth"},
            )
            assert lockout.status_code == 200
            assert lockout.json()["status"] == "recalibration_required"

    asyncio.run(_run_concurrent())

    async def _verify_final_alert():
        async with async_session() as session:
            fourth = (
                await session.execute(select(AlertRecordRow).where(AlertRecordRow.alert_id == alert_ids[3]))
            ).scalar_one()
            assert fourth.status == AlertStatus.PENDING.value

    asyncio.run(_verify_final_alert())


def test_b9_clean_db_deployment_cli_production_boot_and_restart(tmp_path):
    """
    Execute backend/scripts/provision_user.py against a fresh clean SQLite DB in tmp_path,
    boot app in strict APP_ENV=production mode inside a clean subprocess, provision a device token,
    record consent + safe zone, ingest synthetic trajectory + delayed packets, and verify persistence
    across process restart.
    """
    pilot_db = tmp_path / "clean_pilot.db"
    env = os.environ.copy()
    env["DATABASE_PATH"] = str(pilot_db)
    env.pop("DATABASE_URL", None)
    env["APP_ENV"] = "production"
    env["JWT_SECRET"] = _PILOT_SECRET
    env["CORS_ALLOWED_ORIGINS"] = "https://care.pilot.example"
    env["WS_ALLOWED_ORIGINS"] = "https://care.pilot.example"
    env["ENFORCE_HTTPS"] = "true"
    env["ALLOW_UNAUTHENTICATED_DEV"] = "false"
    env["ENABLE_DEV_SIMULATION"] = "false"
    env["BACKUP_ENCRYPTION_KEY"] = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    env["PYTHONPATH"] = f"{_REPO_ROOT}{os.pathsep}{_BACKEND_DIR}"

    # 1. Run operator CLI to provision primary guardian linked to synthetic patient, plus patient user
    cli_cg = subprocess.run(
        [
            sys.executable,
            str(_BACKEND_DIR / "scripts" / "provision_user.py"),
            "--user-id",
            "cg_pilot_prim",
            "--email",
            "pilot.cg@example.org",
            "--password",
            "PilotGuardianPass123!",
            "--role",
            "caregiver",
            "--link-patient",
            "pat_pilot_01",
            "--access-level",
            "primary_guardian",
        ],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_cg.returncode == 0, f"CLI caregiver failed: {cli_cg.stderr}"
    assert "Provisioned user_id=cg_pilot_prim" in cli_cg.stdout
    assert "access_level=primary_guardian" in cli_cg.stdout

    # 2. Boot production app against clean pilot DB, run journey, simulate restart, verify persistence
    script = """
from datetime import datetime, timedelta, timezone
from fastapi.testclient import TestClient
from app.main import app

with TestClient(app, base_url="https://testserver") as client:
    ready = client.get("/ready")
    assert ready.status_code == 200, ready.text
    assert ready.json()["status"] == "ready"
    caps = client.get("/api/auth/capabilities").json()
    assert caps == {
        "auth_required": True,
        "dev_simulation_enabled": False,
        "public_registration_enabled": False,
    }

    login = client.post("/api/auth/login", json={"email": "pilot.cg@example.org", "password": "PilotGuardianPass123!"})
    assert login.status_code == 200, login.text
    hdrs = {"Authorization": f"Bearer {login.json()['access_token']}"}

    consent = client.post(
        "/api/consent/record",
        headers=hdrs,
        json={
            "user_id": "pat_pilot_01",
            "guardian_consent": {
                "granted": True,
                "granted_at": datetime.now(timezone.utc).isoformat(),
                "guardian_id": "cg_pilot_prim",
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    )
    assert consent.status_code == 200, consent.text

    dev = client.post("/api/auth/devices", headers=hdrs, json={"patient_id": "pat_pilot_01", "device_name": "PilotTracker"})
    assert dev.status_code == 201, dev.text
    dev_hdrs = {"Authorization": f"Bearer {dev.json()['device_token']}"}

    sz = client.post(
        "/api/safe-zones/pat_pilot_01",
        headers=hdrs,
        json={"name": "PilotHome", "geometry_type": "circle", "center_lat": 37.7749, "center_lng": -122.4194, "radius_m": 80.0},
    )
    assert sz.status_code == 201, sz.text

    t0 = datetime.now(timezone.utc) - timedelta(seconds=10)
    for i in range(2):
        pkt = {
            "user_id": "pat_pilot_01",
            "timestamp": (t0 + timedelta(seconds=i * 2)).isoformat(),
            "location": {"lat": 37.7749, "lng": -122.4194, "altitude_m": 15.0},
            "sensor_metrics": {"horizontal_accuracy_m": 4.0, "speed_mps": 0.4, "heading_deg": 90.0, "battery_pct": 90},
            "signal_status": {"state": "VALID"},
        }
        assert client.post("/api/telemetry/ingest", headers=dev_hdrs, json=pkt).status_code == 200

# Restart simulation: fresh lifespan context reads persisted SQLite records
with TestClient(app, base_url="https://testserver") as client2:
    assert client2.get("/ready").status_code == 200
    login2 = client2.post("/api/auth/login", json={"email": "pilot.cg@example.org", "password": "PilotGuardianPass123!"})
    assert login2.status_code == 200
    hdrs2 = {"Authorization": f"Bearer {login2.json()['access_token']}"}
    hist = client2.get("/api/risk-history/pat_pilot_01", headers=hdrs2)
    assert hist.status_code == 200
    assert len(hist.json()) == 2
"""
    boot = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert boot.returncode == 0, f"Production boot script failed:\nSTDOUT:\n{boot.stdout}\nSTDERR:\n{boot.stderr}"
