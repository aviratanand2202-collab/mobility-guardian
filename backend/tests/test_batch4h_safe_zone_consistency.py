"""
Batch 4H Regression Tests — Safe-Zone Source-of-Truth & Cross-System Consistency.

Verifies:
A. Caregiver CRUD -> Geofence, ML safe_area_state, Behavioral Escalation, and Companion summary
   without manual engine.set_user_safe_area() calls.
B. Safe-zone update, soft-disable, and re-enable propagation without server restarts.
C. Multiple enabled zones and mixed enabled/disabled zones (circular + polygon).
D. Legacy profile JSON compatibility and DB-over-profile precedence without mutating profile files.
E. Failure handling: missing config, invalid geometry, malformed legacy profile, and DB read failures
   never produce false INSIDE_SAFE_AREA or fall back to stale caches.
"""
import asyncio
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import sys
from unittest.mock import patch

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, text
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
from app.routers import companion as companion_router
from app.services import safe_zone_service
from app.services.inference_service import (
    evaluate_shadow_inference,
    get_inference_engine,
    reset_inference_engine,
)
from app.state_machines.behavioral_escalation import get_or_create_behavioral_state
from app.state_machines.geofence_boundary import evaluate_patient_geofence_boundaries
from ml.src.geofence import SafeAreaBoundary, SafeAreaState, evaluate_geospatial_context


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean_state():
    reset_inference_engine()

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
                "guardian_id": "guardian_4h_test",
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    )
    assert resp.status_code == 200


def _ingest_payload(
    user_id: str,
    ts: datetime,
    lat: float,
    lng: float,
    speed_mps: float = 0.8,
) -> dict:
    return {
        "user_id": user_id,
        "timestamp": ts.isoformat(),
        "location": {"lat": lat, "lng": lng, "altitude_m": 45.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": 5.0,
            "speed_mps": speed_mps,
            "heading_deg": 90.0,
            "battery_pct": 85,
        },
        "signal_status": {"state": "VALID"},
    }


def _create_companion_session(client: TestClient, patient_id: str, comp_lat: float, comp_lng: float) -> str:
    res = client.post(
        "/api/companion/sessions/create",
        json={"patient_id": patient_id, "validity_minutes": 60},
    )
    assert res.status_code == 201 or res.status_code == 200
    sid = res.json()["session_id"]
    tok = res.json()["invite_token"]
    c_res = client.post("/api/companion/invite/consent", json={"invite_token": tok, "granted": True})
    assert c_res.status_code == 200
    l_res = client.post(
        f"/api/companion/sessions/{sid}/location",
        json={
            "companion_token": tok,
            "lat": comp_lat,
            "lng": comp_lng,
            "accuracy_m": 5.0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )
    assert l_res.status_code == 200
    return sid


def test_crud_to_all_consumers_without_manual_engine_sync(client: TestClient, monkeypatch):
    """Creating a safe zone via CRUD propagates to Geofence, ML, Behavioral Escalation, and Companion."""
    user_id = "sz_crud_sync_user"
    _grant_consent(client, user_id)
    monkeypatch.setattr("app.routers.telemetry.is_behavioral_risk_escalation_enabled", lambda: True)
    monkeypatch.setattr("app.services.inference_service.is_ml_inference_enabled", lambda: True)

    # Create safe zone purely via REST CRUD API (no engine.set_user_safe_area!)
    sz_res = client.post(
        f"/api/safe-zones/{user_id}",
        json={
            "name": "Home 4H",
            "geometry_type": "circle",
            "center_lat": 39.9800,
            "center_lng": 116.3100,
            "radius_m": 150.0,
        },
    )
    assert sz_res.status_code == 201

    # Mock engine.predict_telemetry_reading? No! Use the REAL RiskInferenceEngine so we prove
    # safe_area flows end-to-end into evaluate_geospatial_context().
    # Feed accumulating points inside safe zone -> verify INSIDE_SAFE_AREA
    t0 = datetime(2026, 10, 20, 10, 0, 0, tzinfo=timezone.utc)
    r_in = client.post(
        "/api/telemetry/ingest",
        json=_ingest_payload(user_id, t0, 39.9801, 116.3101),
    )
    assert r_in.status_code == 200
    ml_in = r_in.json()["ml_evaluation"]
    assert ml_in["safe_area_state"] == "INSIDE_SAFE_AREA"
    assert ml_in["safe_zone_source"] == "DB_ACTIVE"

    geo_in = asyncio.run(
        evaluate_patient_geofence_boundaries(user_id, 39.9801, 116.3101, 5.0, t0 + timedelta(seconds=5))
    )
    assert geo_in.zone_states[0]["state"] == "INSIDE"

    # Simulate 2 fresh WINDOW_EVALUATED PACING ML evaluations inside safe zone -> MUST NOT escalate!
    engine = get_inference_engine()
    orig_predict = engine.predict_telemetry_reading

    def _pacing_inside_or_outside(payload_dict, **kwargs):
        out = orig_predict(payload_dict, **kwargs)
        loc = payload_dict.get("location") or {}
        idx = int(datetime.fromisoformat(payload_dict["timestamp"]).timestamp())
        # Preserve real geospatial evaluation computed by RiskInferenceEngine from passed safe_area!
        return {
            **out,
            "evaluation_status": "WINDOW_EVALUATED",
            "is_fresh_evaluation": True,
            "is_carried_forward": False,
            "source_window_id": f"win_{idx}",
            "evaluation_timestamp": payload_dict["timestamp"],
            "location": loc,
            "kinematic_features": {
                **out.get("kinematic_features", {}),
                "behavioral_indicator": "PACING",
                "behavioral_confidence": 0.92,
            },
            "trigger_state": {
                "status": "WINDOW_EVALUATED",
                "calibrated_probability": 0.85,
                "raw_probability": 0.80,
            },
            "metadata": {
                **out.get("metadata", {}),
                "window_id": f"win_{idx}",
                "evaluation_status": "WINDOW_EVALUATED",
            },
        }

    with patch.object(engine, "predict_telemetry_reading", side_effect=_pacing_inside_or_outside):
        for step in (1, 2):
            resp = client.post(
                "/api/telemetry/ingest",
                json=_ingest_payload(user_id, t0 + timedelta(seconds=20 * step), 39.9801, 116.3101),
            )
            assert resp.status_code == 200
            assert resp.json()["ml_evaluation"]["safe_area_state"] == "INSIDE_SAFE_AREA"
            assert resp.json()["risk_tier"] in ("QUIESCENT", "NORMAL_TRANSIT")

        assert get_or_create_behavioral_state(user_id).is_escalated is False

        # Move OUTSIDE safe zone (~550m north) -> ML reports OUTSIDE_SAFE_AREA and 2 pacing windows escalate!
        for step in (3, 4):
            resp_out = client.post(
                "/api/telemetry/ingest",
                json=_ingest_payload(user_id, t0 + timedelta(seconds=20 * step), 39.9850, 116.3100),
            )
            assert resp_out.status_code == 200
            assert resp_out.json()["ml_evaluation"]["safe_area_state"] == "OUTSIDE_SAFE_AREA"

        assert resp_out.json()["risk_tier"] == "SUSPICIOUS"
        assert resp_out.json()["risk_score"] >= 65.0
        assert get_or_create_behavioral_state(user_id).is_escalated is True

    # Companion active-session summary sees DB safe zone and accompanied departure outside zone
    _create_companion_session(client, user_id, 39.9851, 116.3100)
    active = client.get(
        f"/api/companion/sessions/active/{user_id}",
        params={"threshold_meters": 50.0},
    )
    assert active.status_code == 200
    sess = active.json()["active_session"]
    assert sess["safe_zone"]["configured"] is True
    assert sess["safe_zone"]["name"] == "Home 4H"
    assert sess["safe_zone"]["center"] == [39.98, 116.31]
    assert sess["safe_zone"]["radius_m"] == 150.0
    assert sess["safe_zone_departure_accompanied"] is True


def test_update_disable_and_reenable_propagate_live(client: TestClient, monkeypatch):
    """Updating, soft-disabling, and re-enabling a safe zone takes effect immediately across consumers."""
    user_id = "sz_lifecycle_4h"
    _grant_consent(client, user_id)
    monkeypatch.setattr("app.services.inference_service.is_ml_inference_enabled", lambda: True)

    created = client.post(
        f"/api/safe-zones/{user_id}",
        json={
            "name": "Home Initial",
            "geometry_type": "circle",
            "center_lat": 39.9000,
            "center_lng": 116.4000,
            "radius_m": 300.0,
        },
    ).json()
    zid = created["zone_id"]

    t0 = datetime(2026, 10, 20, 11, 0, 0, tzinfo=timezone.utc)
    # Point ~200m north of center -> initially INSIDE (radius 300m)
    r1 = client.post("/api/telemetry/ingest", json=_ingest_payload(user_id, t0, 39.9018, 116.4000))
    assert r1.json()["ml_evaluation"]["safe_area_state"] == "INSIDE_SAFE_AREA"

    # 1. Update radius to 100m -> same coordinate now OUTSIDE_SAFE_AREA immediately
    upd = client.put(
        f"/api/safe-zones/{user_id}/{zid}",
        json={"name": "Home Compact", "radius_m": 100.0},
    )
    assert upd.status_code == 200
    r2 = client.post(
        "/api/telemetry/ingest",
        json=_ingest_payload(user_id, t0 + timedelta(seconds=10), 39.9018, 116.4000),
    )
    assert r2.json()["ml_evaluation"]["safe_area_state"] == "OUTSIDE_SAFE_AREA"

    _create_companion_session(client, user_id, 39.9018, 116.4000)
    comp_upd = client.get(
        f"/api/companion/sessions/active/{user_id}",
    ).json()["active_session"]
    assert comp_upd["safe_zone"]["configured"] is True
    assert comp_upd["safe_zone"]["name"] == "Home Compact"
    assert comp_upd["safe_zone"]["radius_m"] == 100.0

    # 2. Seed a stale in-memory override on engine to prove soft-disable does NOT fall back to stale cache!
    get_inference_engine().set_user_safe_area(
        user_id, {"type": "circle", "center": [39.9000, 116.4000], "radius_m": 5000.0}
    )

    dis = client.delete(f"/api/safe-zones/{user_id}/{zid}")
    assert dis.status_code == 200
    assert dis.json()["status"] == "disabled"

    r3 = client.post(
        "/api/telemetry/ingest",
        json=_ingest_payload(user_id, t0 + timedelta(seconds=20), 39.9018, 116.4000),
    )
    assert r3.json()["ml_evaluation"]["safe_area_state"] == "SAFE_AREA_UNAVAILABLE"
    assert r3.json()["ml_evaluation"]["safe_zone_source"] == "DB_DISABLED"

    comp_dis = client.get(
        f"/api/companion/sessions/active/{user_id}",
    ).json()["active_session"]
    assert comp_dis["safe_zone"]["configured"] is False
    assert comp_dis["safe_zone_departure_accompanied"] is False

    # 3. Re-enable -> immediately active again
    reenable = client.put(f"/api/safe-zones/{user_id}/{zid}", json={"is_enabled": True})
    assert reenable.status_code == 200
    r4 = client.post(
        "/api/telemetry/ingest",
        json=_ingest_payload(user_id, t0 + timedelta(seconds=30), 39.9001, 116.4000),
    )
    assert r4.json()["ml_evaluation"]["safe_area_state"] == "INSIDE_SAFE_AREA"
    assert r4.json()["ml_evaluation"]["safe_zone_source"] == "DB_ACTIVE"


def test_multiple_enabled_and_mixed_disabled_zones_consistency(client: TestClient, monkeypatch):
    """Disabled zones are ignored while multiple enabled zones (circle + polygon) evaluate identically."""
    user_id = "sz_multi_4h"
    _grant_consent(client, user_id)
    monkeypatch.setattr("app.services.inference_service.is_ml_inference_enabled", lambda: True)

    # Disabled zone at 39.80, 116.20
    z_disabled = client.post(
        f"/api/safe-zones/{user_id}",
        json={
            "name": "Disabled Park",
            "geometry_type": "circle",
            "center_lat": 39.8000,
            "center_lng": 116.2000,
            "radius_m": 200.0,
            "is_enabled": False,
        },
    )
    assert z_disabled.status_code == 201

    # Enabled circle at 39.90, 116.40
    z_circle = client.post(
        f"/api/safe-zones/{user_id}",
        json={
            "name": "Home Circle",
            "geometry_type": "circle",
            "center_lat": 39.9000,
            "center_lng": 116.4000,
            "radius_m": 150.0,
            "is_enabled": True,
        },
    )
    assert z_circle.status_code == 201

    # Enabled polygon around 39.95..39.96, 116.45..116.46
    z_poly = client.post(
        f"/api/safe-zones/{user_id}",
        json={
            "name": "Clinic Polygon",
            "geometry_type": "polygon",
            "polygon_vertices": [
                [39.9500, 116.4500],
                [39.9600, 116.4500],
                [39.9600, 116.4600],
                [39.9500, 116.4600],
            ],
            "is_enabled": True,
        },
    )
    assert z_poly.status_code == 201

    t0 = datetime(2026, 10, 20, 12, 0, 0, tzinfo=timezone.utc)

    # 1. Inside disabled zone only -> must evaluate OUTSIDE_SAFE_AREA (not INSIDE!)
    r_dis = client.post("/api/telemetry/ingest", json=_ingest_payload(user_id, t0, 39.8000, 116.2000))
    assert r_dis.json()["ml_evaluation"]["safe_area_state"] == "OUTSIDE_SAFE_AREA"
    geo_dis = asyncio.run(
        evaluate_patient_geofence_boundaries(user_id, 39.8000, 116.2000, 5.0, t0 + timedelta(seconds=1))
    )
    assert len(geo_dis.zone_states) == 2
    assert all(z["state"] != "INSIDE" for z in geo_dis.zone_states)

    # 2. Inside enabled polygon zone -> ML and Geofence both say INSIDE
    r_poly = client.post(
        "/api/telemetry/ingest",
        json=_ingest_payload(user_id, t0 + timedelta(seconds=10), 39.9550, 116.4550),
    )
    assert r_poly.json()["ml_evaluation"]["safe_area_state"] == "INSIDE_SAFE_AREA"
    geo_poly = asyncio.run(
        evaluate_patient_geofence_boundaries(user_id, 39.9550, 116.4550, 5.0, t0 + timedelta(seconds=11))
    )
    assert any(z["name"] == "Clinic Polygon" and z["state"] == "INSIDE" for z in geo_poly.zone_states)

    _create_companion_session(client, user_id, 39.9551, 116.4550)
    comp = client.get(
        f"/api/companion/sessions/active/{user_id}",
    ).json()["active_session"]
    assert comp["safe_zone"]["configured"] is True
    assert comp["safe_zone"]["zone_count"] == 2
    assert comp["safe_zone_departure_accompanied"] is False


def test_legacy_profile_fallback_and_db_precedence_without_overwriting_profile_file(
    client: TestClient,
    tmp_path: Path,
    monkeypatch,
):
    """Profile-only users still work; DB zones override profile cleanly without mutating the JSON file."""
    user_id = "sz_legacy_profile_user"
    _grant_consent(client, user_id)
    monkeypatch.setattr("app.services.inference_service.is_ml_inference_enabled", lambda: True)

    profile_payload = {
        "user_id": user_id,
        "trip_count": 0,
        "safe_area": {
            "type": "circle",
            "name": "Legacy JSON Zone",
            "center": [39.7000, 116.1000],
            "radius_m": 150.0,
        },
    }
    raw_before = json.dumps(profile_payload, indent=2)
    prof_path = tmp_path / f"{user_id}.json"
    prof_path.write_text(raw_before, encoding="utf-8")

    engine = get_inference_engine()
    monkeypatch.setattr(engine, "profiles_dir", tmp_path)

    t0 = datetime(2026, 10, 20, 13, 0, 0, tzinfo=timezone.utc)
    # 1. No DB rows -> falls back to legacy JSON profile
    r_leg = client.post("/api/telemetry/ingest", json=_ingest_payload(user_id, t0, 39.7001, 116.1001))
    assert r_leg.json()["ml_evaluation"]["safe_area_state"] == "INSIDE_SAFE_AREA"
    assert r_leg.json()["ml_evaluation"]["safe_zone_source"] == "NONE"

    _create_companion_session(client, user_id, 39.7001, 116.1001)
    comp_leg = client.get(
        f"/api/companion/sessions/active/{user_id}",
    ).json()["active_session"]
    assert comp_leg["safe_zone"]["configured"] is True
    assert comp_leg["safe_zone"]["name"] == "Legacy JSON Zone"

    # 2. Add authoritative DB zone at a different location -> overrides legacy JSON across consumers
    db_res = client.post(
        f"/api/safe-zones/{user_id}",
        json={
            "name": "Authoritative DB Zone",
            "geometry_type": "circle",
            "center_lat": 39.9900,
            "center_lng": 116.3300,
            "radius_m": 150.0,
        },
    )
    assert db_res.status_code == 201

    r_db = client.post(
        "/api/telemetry/ingest",
        json=_ingest_payload(user_id, t0 + timedelta(seconds=10), 39.7001, 116.1001),
    )
    assert r_db.json()["ml_evaluation"]["safe_area_state"] == "OUTSIDE_SAFE_AREA"
    assert r_db.json()["ml_evaluation"]["safe_zone_source"] == "DB_ACTIVE"

    comp_db = client.get(
        f"/api/companion/sessions/active/{user_id}",
    ).json()["active_session"]
    assert comp_db["safe_zone"]["configured"] is True
    assert comp_db["safe_zone"]["name"] == "Authoritative DB Zone"

    # 3. Permanently delete DB zone -> must NOT resurrect the superseded legacy profile JSON!
    db_zone_id = db_res.json()["zone_id"]
    perm_del = client.delete(f"/api/safe-zones/{user_id}/{db_zone_id}?permanent=true")
    assert perm_del.status_code == 200
    assert perm_del.json()["status"] == "deleted"
    assert client.get(f"/api/safe-zones/{user_id}").json() == []

    # Re-recording consent must also preserve safe_zones_managed=True
    _grant_consent(client, user_id)

    # Coordinate inside the old legacy zone MUST evaluate SAFE_AREA_UNAVAILABLE (DB_REMOVED)
    r_perm_del = client.post(
        "/api/telemetry/ingest",
        json=_ingest_payload(user_id, t0 + timedelta(seconds=20), 39.7001, 116.1001),
    )
    assert r_perm_del.json()["ml_evaluation"]["safe_area_state"] == "SAFE_AREA_UNAVAILABLE"
    assert r_perm_del.json()["ml_evaluation"]["safe_zone_source"] == "DB_REMOVED"

    comp_perm_del = client.get(
        f"/api/companion/sessions/active/{user_id}",
    ).json()["active_session"]
    assert comp_perm_del["safe_zone"]["configured"] is False
    assert comp_perm_del["safe_zone_departure_accompanied"] is False

    # Legacy JSON profile file on disk must remain completely untouched
    assert prof_path.read_text(encoding="utf-8") == raw_before


def test_failure_paths_never_fabricate_inside_or_fallback_to_stale(
    client: TestClient,
    tmp_path: Path,
    monkeypatch,
):
    """
    Missing config, invalid geometry, malformed legacy profile, and DB read errors
    never yield INSIDE_SAFE_AREA and never fall back to stale in-memory zones.
    """
    monkeypatch.setattr("app.services.inference_service.is_ml_inference_enabled", lambda: True)
    engine = get_inference_engine()
    monkeypatch.setattr(engine, "profiles_dir", tmp_path)
    t0 = datetime(2026, 10, 20, 14, 0, 0, tzinfo=timezone.utc)

    # 1. Missing config -> SAFE_AREA_UNAVAILABLE / configured False
    uid_missing = "sz_missing_4h"
    _grant_consent(client, uid_missing)
    r_miss = client.post("/api/telemetry/ingest", json=_ingest_payload(uid_missing, t0, 39.9, 116.4))
    assert r_miss.json()["ml_evaluation"]["safe_area_state"] == "SAFE_AREA_UNAVAILABLE"

    # 2. Invalid CRUD input rejected with 422
    bad_crud = client.post(
        f"/api/safe-zones/{uid_missing}",
        json={
            "name": "Bad Zone",
            "geometry_type": "circle",
            "center_lat": 95.0,
            "center_lng": 116.4,
            "radius_m": 100.0,
        },
    )
    assert bad_crud.status_code == 422

    # 3. Corrupted DB SafeZoneRow (radius_m = -5.0, center_lat = 999.0) -> DB_INVALID / SAFE_AREA_UNAVAILABLE
    uid_corrupt = "sz_corrupt_db_4h"
    _grant_consent(client, uid_corrupt)

    async def _seed_corrupt():
        async with app_db.async_session() as session:
            session.add(
                SafeZoneRow(
                    zone_id="z_bad_1",
                    user_id=uid_corrupt,
                    name="Corrupt Zone",
                    geometry_type="circle",
                    center_lat=999.0,
                    center_lng=116.4,
                    radius_m=-10.0,
                    is_enabled=True,
                )
            )
            await session.commit()

    asyncio.run(_seed_corrupt())
    r_bad_db = client.post("/api/telemetry/ingest", json=_ingest_payload(uid_corrupt, t0, 39.9, 116.4))
    assert r_bad_db.json()["ml_evaluation"]["safe_area_state"] == "SAFE_AREA_UNAVAILABLE"
    assert r_bad_db.json()["ml_evaluation"]["safe_zone_source"] == "DB_INVALID"

    _create_companion_session(client, uid_corrupt, 39.9, 116.4)
    comp_bad = client.get(
        f"/api/companion/sessions/active/{uid_corrupt}",
    ).json()["active_session"]
    assert comp_bad["safe_zone"]["configured"] is False
    assert comp_bad["safe_zone"].get("invalid_config") is True

    # 4. Malformed legacy profile (invalid JSON and invalid safe_area values)
    uid_mal_json = "sz_malformed_json_4h"
    (tmp_path / f"{uid_mal_json}.json").write_text("{broken json", encoding="utf-8")
    _grant_consent(client, uid_mal_json)
    r_mal = client.post("/api/telemetry/ingest", json=_ingest_payload(uid_mal_json, t0, 39.9, 116.4))
    assert r_mal.json()["ml_evaluation"]["safe_area_state"] == "SAFE_AREA_UNAVAILABLE"

    uid_bad_spec = "sz_bad_legacy_spec_4h"
    (tmp_path / f"{uid_bad_spec}.json").write_text(
        json.dumps(
            {
                "user_id": uid_bad_spec,
                "trip_count": 0,
                "safe_area": {"center_latitude": 39.9, "center_longitude": 116.4, "radius_m": -25.0},
            }
        ),
        encoding="utf-8",
    )
    _grant_consent(client, uid_bad_spec)
    r_bad_spec = client.post("/api/telemetry/ingest", json=_ingest_payload(uid_bad_spec, t0, 39.9, 116.4))
    assert r_bad_spec.json()["ml_evaluation"]["safe_area_state"] == "SAFE_AREA_UNAVAILABLE"
    assert SafeAreaBoundary.from_spec({"center_latitude": 39.9, "center_longitude": 116.4, "radius_m": float("inf")}) is None
    assert evaluate_geospatial_context(39.9, 116.4, safe_area=SafeAreaBoundary(zones=[])).safe_area_state == SafeAreaState.SAFE_AREA_UNAVAILABLE

    # 5. DB read failure must NEVER fall back to stale in-memory engine safe area or produce INSIDE_SAFE_AREA
    uid_db_err = "sz_db_err_4h"
    engine.set_user_safe_area(
        uid_db_err, {"type": "circle", "center": [39.9, 116.4], "radius_m": 5000.0}
    )

    class _FailingSessionCtx:
        async def __aenter__(self):
            raise RuntimeError("simulated database read failure")

        async def __aexit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(safe_zone_service, "async_session", lambda: _FailingSessionCtx())
    from app.models import TelemetryPayload

    payload_obj = TelemetryPayload(**_ingest_payload(uid_db_err, t0, 39.9, 116.4))
    ml_err = asyncio.run(evaluate_shadow_inference(payload_obj))
    assert ml_err["safe_area_state"] == "SAFE_AREA_UNAVAILABLE"
    assert ml_err["safe_zone_source"] == "DB_ERROR"
    assert "simulated database read failure" in ml_err["safe_zone_error"]

    comp_err_boundary, comp_err_info = asyncio.run(
        companion_router.get_patient_configured_safe_zone(uid_db_err)
    )
    assert comp_err_boundary is None
    assert comp_err_info["configured"] is False
    assert comp_err_info.get("read_error") is True


def test_consent_safe_zones_managed_migration_backfill(tmp_path: Path, monkeypatch):
    """Pre-migration consent_records safely gains safe_zones_managed and backfills DB-managed users."""
    legacy_db = tmp_path / "legacy_consent_sz.db"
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
                data_retention_ack BOOLEAN NOT NULL
            )
            """
        )
        raw_conn.execute(
            """
            CREATE TABLE safe_zones (
                zone_id VARCHAR PRIMARY KEY,
                user_id VARCHAR NOT NULL,
                name VARCHAR NOT NULL,
                description VARCHAR,
                geometry_type VARCHAR NOT NULL,
                center_lat FLOAT,
                center_lng FLOAT,
                radius_m FLOAT,
                polygon_vertices_json TEXT,
                is_enabled BOOLEAN NOT NULL,
                created_at DATETIME NOT NULL,
                updated_at DATETIME NOT NULL
            )
            """
        )
        raw_conn.execute(
            "INSERT INTO consent_records VALUES ('u_has_sz', 1, '2026-10-20 09:00:00', 'g1', 0, NULL, NULL, 1)"
        )
        raw_conn.execute(
            "INSERT INTO consent_records VALUES ('u_legacy_only', 1, '2026-10-20 09:00:00', 'g1', 0, NULL, NULL, 1)"
        )
        raw_conn.execute(
            "INSERT INTO safe_zones VALUES ('z1', 'u_has_sz', 'Home', NULL, 'circle', 39.9, 116.4, 200.0, NULL, 1, '2026-10-20 09:00:00', '2026-10-20 09:00:00')"
        )
        raw_conn.commit()

    legacy_engine = create_async_engine(f"sqlite+aiosqlite:///{legacy_db}", echo=False)
    legacy_maker = async_sessionmaker(legacy_engine, class_=AsyncSession, expire_on_commit=False)

    async def _run():
        monkeypatch.setattr(app_db, "engine", legacy_engine)
        monkeypatch.setattr(app_db, "async_session", legacy_maker)
        await app_db.init_db()
        await app_db.init_db()  # Idempotent

        async with legacy_engine.connect() as conn:
            rows = (
                await conn.execute(
                    text("SELECT user_id, safe_zones_managed FROM consent_records ORDER BY user_id")
                )
            ).fetchall()
            assert rows == [("u_has_sz", 1), ("u_legacy_only", 0)]

        await legacy_engine.dispose()

    asyncio.run(_run())
