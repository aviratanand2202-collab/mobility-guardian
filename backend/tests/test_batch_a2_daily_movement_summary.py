"""
Batch A2 Regression Tests: Read-Only Daily Movement Summaries.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sys
import pytest

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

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
from app.models import RiskScoreOutput, RiskTier, SignalState, Location, SensorMetrics, ActivityType
from app.services.auth_service import link_caregiver_patient, provision_user_account
from app.services.inference_service import reset_inference_engine
from app.services.rate_limiter import reset_rate_limiters
from app.state_machines.behavioral_escalation import reset_behavioral_state
from app.websocket import risk_stream

_PROD_JWT_SECRET = "batch_a2_prod_test_jwt_secret_minimum_32_bytes_key"


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean_prod_env(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", _PROD_JWT_SECRET)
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


def _seed_users():
    async def _setup():
        for uid, email, pw, role, name in [
            ("pat_a2", "pat_a2@example.org", "PatientPassword!123", "patient", "Eleanor"),
            ("pat_a2_other", "pat_a2_other@example.org", "PatientPassword!123", "patient", "Arthur"),
            ("cg_a2_pri", "cg_a2_pri@example.org", "CaregiverPassword!123", "caregiver", "Maya"),
            ("cg_a2_sec", "cg_a2_sec@example.org", "CaregiverPassword!123", "caregiver", "Leo"),
            ("cg_a2_unassigned", "cg_a2_unassigned@example.org", "CaregiverPassword!123", "caregiver", "Sam"),
            ("tech_a2", "tech_a2@example.org", "TechPassword!123", "technical", "Op"),
        ]:
            await provision_user_account(
                user_id=uid,
                email=email,
                password=pw,
                role=role,
                display_name=name,
            )
        await link_caregiver_patient(
            caregiver_id="cg_a2_pri",
            patient_id="pat_a2",
            access_level="primary_guardian",
            granted_by="seed",
        )
        await link_caregiver_patient(
            caregiver_id="cg_a2_sec",
            patient_id="pat_a2",
            access_level="secondary_caregiver",
            granted_by="cg_a2_pri",
        )

    asyncio.run(_setup())


def _insert_history_points(user_id: str, rows_spec: list[dict]):
    async def _ins():
        async with app_db.async_session() as session:
            for item in rows_spec:
                ts = datetime.fromisoformat(item["ts"].replace("Z", "+00:00"))
                sig = item.get("signal_state", "VALID")
                acc = item.get("accuracy_m", 5.0)
                lat = item.get("lat")
                lng = item.get("lng")
                loc = Location(lat=lat, lng=lng) if (lat is not None and lng is not None) else None
                out = RiskScoreOutput(
                    user_id=user_id,
                    timestamp=ts,
                    risk_tier=RiskTier.NORMAL_TRANSIT,
                    risk_score=0.2,
                    polling_tier=1,
                    location=loc,
                    signal_status=None,
                    signal_state=SignalState(sig),
                    sensor_metrics=SensorMetrics(
                        horizontal_accuracy_m=acc,
                        speed_mps=1.0,
                        heading_deg=0.0,
                        activity_type=ActivityType.WALKING,
                        battery_pct=90,
                    ),
                )
                session.add(
                    RiskScoreHistoryRow(
                        user_id=user_id,
                        timestamp=ts,
                        risk_tier="NORMAL_TRANSIT",
                        risk_score=0.2,
                        polling_tier=1,
                        grid_cell_id="8928308280fffff",
                        raw_output_json=out.model_dump_json(),
                    )
                )
            await session.commit()

    asyncio.run(_ins())


def test_empty_day_and_input_validation():
    _seed_users()
    client = _https_client()
    tok_pri = _login(client, "cg_a2_pri@example.org", "CaregiverPassword!123")
    _grant_consent(client, tok_pri, "pat_a2", "cg_a2_pri")
    h_pri = {"Authorization": f"Bearer {tok_pri}"}

    r = client.get("/api/risk-history/pat_a2/daily-summary?date=2026-10-10&tz=UTC", headers=h_pri)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["data_coverage"]["coverage_status"] == "NO_DATA"
    assert body["data_coverage"]["total_points"] == 0
    assert body["distance_travelled_m"] is None
    assert body["time_inside_safe_zones_sec"] is None
    assert body["time_outside_safe_zones_sec"] is None
    assert body["unverified_time_sec"] == 0.0
    assert body["frequently_visited_places"] == []
    assert body["unusual_events"]["total_count"] == 0

    # Invalid date or timezone rejected cleanly with 422
    assert client.get("/api/risk-history/pat_a2/daily-summary?date=20261010&tz=UTC", headers=h_pri).status_code == 422
    assert client.get("/api/risk-history/pat_a2/daily-summary?date=2026-13-40&tz=UTC", headers=h_pri).status_code == 422
    assert client.get("/api/risk-history/pat_a2/daily-summary?date=2026-10-10&tz=Mars/Olympus", headers=h_pri).status_code == 422


def test_gaps_degraded_points_jumps_and_missing_zones_caveats():
    _seed_users()
    client = _https_client()
    tok_pri = _login(client, "cg_a2_pri@example.org", "CaregiverPassword!123")
    _grant_consent(client, tok_pri, "pat_a2", "cg_a2_pri")
    h_pri = {"Authorization": f"Bearer {tok_pri}"}

    # Points on 2026-10-10 UTC:
    # 10:00 -> 10:01: ~111m valid move
    # 10:01 -> 10:21: 20m gap (should NOT add straight-line jump; added to unverified)
    # 10:21 -> 10:22: DEGRADED_SIGNAL (excluded)
    # 10:22 -> 10:23: accuracy 40m > 25m (excluded)
    # 10:23 -> 10:24 -> 10:25: valid segment ~111m, then 50km jump in 60s (>45 m/s, excluded!)
    _insert_history_points(
        "pat_a2",
        [
            {"ts": "2026-10-10T10:00:00Z", "lat": 37.7740, "lng": -122.4194},
            {"ts": "2026-10-10T10:01:00Z", "lat": 37.7750, "lng": -122.4194},
            {"ts": "2026-10-10T10:21:00Z", "lat": 37.7900, "lng": -122.4194},
            {"ts": "2026-10-10T10:22:00Z", "lat": 37.7910, "lng": -122.4194, "signal_state": "DEGRADED_SIGNAL"},
            {"ts": "2026-10-10T10:23:00Z", "lat": 37.7920, "lng": -122.4194, "accuracy_m": 40.0},
            {"ts": "2026-10-10T10:24:00Z", "lat": 37.7930, "lng": -122.4194},
            {"ts": "2026-10-10T10:25:00Z", "lat": 37.7940, "lng": -122.4194},
            {"ts": "2026-10-10T10:26:00Z", "lat": 38.2500, "lng": -122.4194},
        ],
    )

    r = client.get("/api/risk-history/pat_a2/daily-summary?date=2026-10-10&tz=UTC", headers=h_pri)
    assert r.status_code == 200, r.text
    body = r.json()
    cov = body["data_coverage"]
    assert cov["total_points"] == 8
    assert cov["valid_points"] == 6
    assert cov["degraded_or_invalid_points"] == 2
    assert cov["valid_segments"] == 2  # (10:00->10:01) and (10:24->10:25)
    assert cov["skipped_gap_segments"] == 1
    assert cov["skipped_jump_segments"] == 1
    assert cov["skipped_unreliable_segments"] >= 2
    assert cov["safe_zone_configured"] is False
    assert cov["coverage_status"] == "PARTIAL"

    # Distance must only count the two ~111m valid segments (~222m total), NOT the 1.6km gap or 50km jump!
    assert 190.0 <= body["distance_travelled_m"] <= 250.0
    assert body["time_inside_safe_zones_sec"] is None
    assert body["time_outside_safe_zones_sec"] is None
    assert body["unverified_time_sec"] >= 1200.0
    assert len(cov["caveats"]) >= 3


def test_multiple_zone_visits_timezone_boundaries_and_events():
    _seed_users()
    client = _https_client()
    tok_pri = _login(client, "cg_a2_pri@example.org", "CaregiverPassword!123")
    _grant_consent(client, tok_pri, "pat_a2", "cg_a2_pri")
    h_pri = {"Authorization": f"Bearer {tok_pri}"}

    # Create two categorized saved places
    r_home = client.post(
        "/api/safe-zones/pat_a2",
        headers=h_pri,
        json={
            "name": "Home",
            "category": "home",
            "geometry_type": "circle",
            "center_lat": 37.7740,
            "center_lng": -122.4194,
            "radius_m": 150.0,
        },
    )
    assert r_home.status_code == 201
    zid_home = r_home.json()["zone_id"]

    r_hosp = client.post(
        "/api/safe-zones/pat_a2",
        headers=h_pri,
        json={
            "name": "City Hospital",
            "category": "hospital",
            "geometry_type": "circle",
            "center_lat": 37.7840,
            "center_lng": -122.4194,
            "radius_m": 150.0,
        },
    )
    assert r_hosp.status_code == 201

    # Morning in Asia/Kolkata (+05:30): 2026-10-09T20:00Z = 2026-10-10 01:30+05:30 (belongs to 2026-10-10 IST!)
    _insert_history_points(
        "pat_a2",
        [
            {"ts": "2026-10-09T20:00:00Z", "lat": 37.7740, "lng": -122.4194},  # Inside Home
            {"ts": "2026-10-09T20:03:00Z", "lat": 37.7740, "lng": -122.4194},  # +180s inside Home
            {"ts": "2026-10-09T20:05:00Z", "lat": 37.7790, "lng": -122.4194},  # Transition (+60s in, +60s out)
            {"ts": "2026-10-09T20:07:00Z", "lat": 37.7840, "lng": -122.4194},  # Transition (+60s out, +60s in Hosp)
            {"ts": "2026-10-09T20:11:00Z", "lat": 37.7840, "lng": -122.4194},  # +240s inside Hospital
            {"ts": "2026-10-09T20:13:00Z", "lat": 37.7740, "lng": -122.4194},  # Re-visit Home (2nd visit)
        ],
    )

    # Seed alert events inside that local day
    async def _seed_alerts():
        async with app_db.async_session() as session:
            ts = datetime(2026, 10, 9, 20, 6, tzinfo=timezone.utc)
            alerts = [
                AlertRecordRow(alert_id="a_loop", user_id="pat_a2", grid_cell_id="8928308280fffff", timestamp=ts, alert_tier=2, status="PENDING", zone_id="loop_detection"),
                AlertRecordRow(alert_id="a_beh", user_id="pat_a2", grid_cell_id="8928308280fffff", timestamp=ts, alert_tier=3, status="ACKNOWLEDGED", zone_id="behavioral_escalation"),
                AlertRecordRow(alert_id="a_geo", user_id="pat_a2", grid_cell_id="8928308280fffff", timestamp=ts, alert_tier=3, status="AUTO_RESOLVED", zone_id=zid_home),
                AlertRecordRow(alert_id="a_sep", user_id="pat_a2", grid_cell_id="8928308280fffff", timestamp=ts, alert_tier=2, status="PENDING", zone_id="group_separation"),
                AlertRecordRow(alert_id="a_sig", user_id="pat_a2", grid_cell_id="8928308280fffff", timestamp=ts, alert_tier=2, status="AUTO_RESOLVED", zone_id="gps_degradation"),
                AlertRecordRow(alert_id="a_sos", user_id="pat_a2", grid_cell_id="8928308280fffff", timestamp=ts, alert_tier=3, status="ESCALATED", zone_id="sos_emergency"),
            ]
            session.add_all(alerts)
            await session.commit()

    asyncio.run(_seed_alerts())

    # Query 2026-10-09 UTC -> sees all data
    # Query 2026-10-09 Asia/Kolkata -> empty (because 20:00Z is already 2026-10-10 in IST)
    r_ist_prev = client.get("/api/risk-history/pat_a2/daily-summary?date=2026-10-09&tz=Asia/Kolkata", headers=h_pri)
    assert r_ist_prev.status_code == 200
    assert r_ist_prev.json()["data_coverage"]["coverage_status"] == "NO_DATA"

    # Query 2026-10-10 Asia/Kolkata -> captures full visit & event timeline
    r_ist = client.get("/api/risk-history/pat_a2/daily-summary?date=2026-10-10&tz=Asia/Kolkata", headers=h_pri)
    assert r_ist.status_code == 200, r_ist.text
    body = r_ist.json()
    assert body["data_coverage"]["coverage_status"] == "GOOD"
    assert body["time_inside_safe_zones_sec"] == 660.0
    assert body["time_outside_safe_zones_sec"] == 120.0
    assert body["unverified_time_sec"] == 0.0

    places = {p["name"]: p for p in body["frequently_visited_places"]}
    assert places["City Hospital"]["category"] == "hospital"
    assert places["City Hospital"]["visit_count"] == 1
    assert places["City Hospital"]["total_dwell_sec"] == 240.0
    assert places["Home"]["category"] == "home"
    assert places["Home"]["visit_count"] == 2
    assert places["Home"]["total_dwell_sec"] == 180.0

    ev = body["unusual_events"]
    assert ev["total_count"] == 4
    assert ev["loop_events"] == 1
    assert ev["behavioral_events"] == 1
    assert ev["geofence_events"] == 1
    assert ev["separation_events"] == 1
    assert ev["signal_continuity_events"] == 1
    assert ev["sos_events"] == 1

    # Confirm read-only: alerts and risk_score_history untouched
    async def _check_ro():
        async with app_db.async_session() as session:
            a_rows = (await session.execute(select(AlertRecordRow).where(AlertRecordRow.user_id == "pat_a2"))).scalars().all()
            h_rows = (await session.execute(select(RiskScoreHistoryRow).where(RiskScoreHistoryRow.user_id == "pat_a2"))).scalars().all()
            assert len(a_rows) == 6
            assert len(h_rows) == 6

    asyncio.run(_check_ro())


def test_daily_summary_rbac_isolation_and_consent():
    _seed_users()
    client = _https_client()
    tok_pri = _login(client, "cg_a2_pri@example.org", "CaregiverPassword!123")
    tok_sec = _login(client, "cg_a2_sec@example.org", "CaregiverPassword!123")
    tok_unassigned = _login(client, "cg_a2_unassigned@example.org", "CaregiverPassword!123")
    tok_pat = _login(client, "pat_a2@example.org", "PatientPassword!123")
    tok_other = _login(client, "pat_a2_other@example.org", "PatientPassword!123")
    tok_tech = _login(client, "tech_a2@example.org", "TechPassword!123")

    url = "/api/risk-history/pat_a2/daily-summary?date=2026-10-10&tz=UTC"

    # Unauthenticated -> 401
    assert client.get(url).status_code == 401
    # Unconsented -> primary caregiver 403
    assert client.get(url, headers={"Authorization": f"Bearer {tok_pri}"}).status_code == 403

    _grant_consent(client, tok_pri, "pat_a2", "cg_a2_pri")

    # Allowed: primary guardian, secondary caregiver, patient self
    assert client.get(url, headers={"Authorization": f"Bearer {tok_pri}"}).status_code == 200
    assert client.get(url, headers={"Authorization": f"Bearer {tok_sec}"}).status_code == 200
    assert client.get(url, headers={"Authorization": f"Bearer {tok_pat}"}).status_code == 200

    # Forbidden: unassigned caregiver, other patient, technical operator
    assert client.get(url, headers={"Authorization": f"Bearer {tok_unassigned}"}).status_code == 403
    assert client.get(url, headers={"Authorization": f"Bearer {tok_other}"}).status_code == 403
    assert client.get(url, headers={"Authorization": f"Bearer {tok_tech}"}).status_code == 403



def test_dst_transitions_and_exact_local_midnight_boundaries():
    """Verify DST 23h/25h days (America/New_York) and inclusive-start / exclusive-end midnight boundaries."""
    _seed_users()
    client = _https_client()
    tok_pri = _login(client, "cg_a2_pri@example.org", "CaregiverPassword!123")
    _grant_consent(client, tok_pri, "pat_a2", "cg_a2_pri")
    h_pri = {"Authorization": f"Bearer {tok_pri}"}

    # 2026-03-08 Spring Forward in America/New_York: 00:00 EST (05:00Z) -> 2026-03-09 00:00 EDT (04:00Z) = 23 hours
    # 2026-11-01 Fall Back in America/New_York: 00:00 EDT (04:00Z) -> 2026-11-02 00:00 EST (05:00Z) = 25 hours
    _insert_history_points(
        "pat_a2",
        [
            {"ts": "2026-03-08T04:59:59Z", "lat": 40.7128, "lng": -74.0060},  # 2026-03-07 23:59:59 EST
            {"ts": "2026-03-08T05:00:00Z", "lat": 40.7128, "lng": -74.0060},  # Exact local midnight 2026-03-08 EST
            {"ts": "2026-03-08T05:02:00Z", "lat": 40.7138, "lng": -74.0060},  # Inside 2026-03-08 (~111m)
            {"ts": "2026-03-09T03:59:59Z", "lat": 40.7138, "lng": -74.0060},  # Still 2026-03-08 23:59:59 EDT
            {"ts": "2026-03-09T04:00:00Z", "lat": 40.7148, "lng": -74.0060},  # Exact next midnight 2026-03-09 EDT
            # Fall back repeated 01:00-02:00 AM hour (05:00Z EDT vs 06:00Z EST)
            {"ts": "2026-11-01T05:30:00Z", "lat": 40.7128, "lng": -74.0060},  # First 01:30 EDT
            {"ts": "2026-11-01T05:32:00Z", "lat": 40.7138, "lng": -74.0060},  # +2m (~111m)
            {"ts": "2026-11-01T06:30:00Z", "lat": 40.7148, "lng": -74.0060},  # Repeated 01:30 EST
            {"ts": "2026-11-01T06:32:00Z", "lat": 40.7158, "lng": -74.0060},  # +2m (~111m)
        ],
    )

    # Check Spring Forward 2026-03-08 (23h window)
    r_spring = client.get(
        "/api/risk-history/pat_a2/daily-summary?date=2026-03-08&tz=America/New_York",
        headers=h_pri,
    )
    assert r_spring.status_code == 200, r_spring.text
    b_spring = r_spring.json()
    ws = datetime.fromisoformat(b_spring["window_start_utc"].replace("Z", "+00:00"))
    we = datetime.fromisoformat(b_spring["window_end_utc"].replace("Z", "+00:00"))
    assert ws == datetime(2026, 3, 8, 5, 0, tzinfo=timezone.utc)
    assert we == datetime(2026, 3, 9, 4, 0, tzinfo=timezone.utc)
    assert (we - ws).total_seconds() == 23 * 3600
    assert b_spring["data_coverage"]["total_points"] == 3  # 05:00:00, 05:02:00, 03:59:59 (next day)

    # Verify 04:59:59Z landed on 2026-03-07 and 04:00:00Z landed on 2026-03-09
    r_prev = client.get("/api/risk-history/pat_a2/daily-summary?date=2026-03-07&tz=America/New_York", headers=h_pri)
    assert r_prev.json()["data_coverage"]["total_points"] == 1
    r_next = client.get("/api/risk-history/pat_a2/daily-summary?date=2026-03-09&tz=America/New_York", headers=h_pri)
    assert r_next.json()["data_coverage"]["total_points"] == 1

    # Check Fall Back 2026-11-01 (25h window, both ambiguous 1:30 AM hours included)
    r_fall = client.get(
        "/api/risk-history/pat_a2/daily-summary?date=2026-11-01&tz=America/New_York",
        headers=h_pri,
    )
    assert r_fall.status_code == 200, r_fall.text
    b_fall = r_fall.json()
    f_ws = datetime.fromisoformat(b_fall["window_start_utc"].replace("Z", "+00:00"))
    f_we = datetime.fromisoformat(b_fall["window_end_utc"].replace("Z", "+00:00"))
    assert f_ws == datetime(2026, 11, 1, 4, 0, tzinfo=timezone.utc)
    assert f_we == datetime(2026, 11, 2, 5, 0, tzinfo=timezone.utc)
    assert (f_we - f_ws).total_seconds() == 25 * 3600
    assert b_fall["data_coverage"]["total_points"] == 4
    assert 200.0 <= b_fall["distance_travelled_m"] <= 250.0
