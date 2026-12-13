"""
Batch 4M — Security, Authorization, Consent & Privacy Integrity Tests.

Covers:
1. Path traversal & identifier validation across ML profile storage and REST/WS APIs.
2. Dual-consent & consent revocation enforcement across telemetry, safe zones, companion sessions, and invites.
3. Companion bearer token redaction once ACTIVE, constant-time token checks, and temporary privacy boundaries.
4. WebSocket handshake consent enforcement, live revocation disconnect, and cross-user event isolation.
5. Error sanitization & REST resource scoping without leaking internal paths or cross-user records.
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
from starlette.websockets import WebSocketDisconnect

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
from app.services.inference_service import reset_inference_engine
from app.state_machines.behavioral_escalation import reset_behavioral_state
from app.websocket import risk_stream
from ml.src.inference import InferenceConfig, RiskInferenceEngine


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean_state():
    reset_inference_engine()
    reset_behavioral_state()
    risk_stream._risk_connections.clear()
    risk_stream._alert_connections.clear()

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
    risk_stream._risk_connections.clear()
    risk_stream._alert_connections.clear()


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _record_consent(
    client: TestClient,
    user_id: str,
    *,
    guardian_granted: bool = True,
    end_user_applicable: bool = False,
    end_user_granted: bool | None = None,
):
    payload = {
        "user_id": user_id,
        "guardian_consent": {
            "granted": guardian_granted,
            "granted_at": datetime.now(timezone.utc).isoformat(),
            "guardian_id": "guardian_sec_4m",
        },
        "end_user_consent_applicable": end_user_applicable,
        "end_user_consent": (
            {"granted": bool(end_user_granted), "granted_at": datetime.now(timezone.utc).isoformat()}
            if end_user_applicable and end_user_granted is not None
            else None
        ),
        "data_retention_ack": True,
    }
    return client.post("/api/consent/record", json=payload)


def _telemetry_body(user_id: str, ts: datetime, *, speed_mps: float = 0.8) -> dict:
    return {
        "user_id": user_id,
        "timestamp": ts.isoformat(),
        "location": {"lat": 37.7749, "lng": -122.4194, "altitude_m": 25.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": 5.0,
            "speed_mps": speed_mps,
            "heading_deg": 90.0,
            "battery_pct": 85,
        },
        "signal_status": {"state": "VALID"},
    }


def test_path_traversal_blocked_in_ml_profiles_and_rest_routes(client: TestClient, tmp_path: Path):
    profiles_dir = tmp_path / "profiles"
    outside_target = tmp_path / "escaped.json"
    outside_target.write_text('{"safe_area": {"center_latitude": 0.0, "center_longitude": 0.0, "radius_m": 9999}}', encoding="utf-8")

    cfg = InferenceConfig(
        model_dir=str(Path(__file__).resolve().parents[2] / "ml" / "models" / "xgboost"),
        profiles_dir=str(profiles_dir),
    )
    engine = RiskInferenceEngine(config=cfg)

    assert engine.load_user_profile("../escaped") is None
    assert engine.load_user_profile("..\\escaped") is None
    assert engine.load_user_profile("subdir/escaped") is None

    with pytest.raises(ValueError, match="Invalid user_id"):
        engine.save_user_profile("../outside_write", {"trip_count": 1})
    assert not (tmp_path / "outside_write.json").exists()

    assert engine.delete_user_profile("../escaped") is False
    assert outside_target.exists()

    # REST endpoints reject traversal, control characters, and blank identifiers cleanly (422)
    malicious_ids = ["..%2Fescaped", "user..dotdot", "%20%20%20", "bad%00id"]
    for bad_id in malicious_ids:
        assert client.get(f"/api/risk-history/{bad_id}").status_code in (404, 422)
        assert client.get(f"/api/wearable/{bad_id}/latest").status_code in (404, 422)
        assert client.get(f"/api/alerts/user/{bad_id}").status_code in (404, 422)
        assert client.get(f"/api/companion/sessions/active/{bad_id}").status_code in (404, 422)

    assert client.post(
        "/api/telemetry/ingest",
        json=_telemetry_body("../escaped", datetime.now(timezone.utc)),
    ).status_code == 422
    assert client.post(
        "/api/telemetry/ingest",
        json=_telemetry_body("bad\x00id", datetime.now(timezone.utc)),
    ).status_code == 422
    assert _record_consent(client, "../escaped").status_code == 422


def test_consent_revocation_terminates_active_and_pending_companion_sessions(client: TestClient):
    uid = "patient-4m-consent"
    # Dual consent required, end user has NOT granted yet -> fail closed everywhere
    assert _record_consent(
        client, uid, guardian_granted=True, end_user_applicable=True, end_user_granted=False
    ).status_code == 200

    assert client.post(
        "/api/telemetry/ingest",
        json=_telemetry_body(uid, datetime.now(timezone.utc)),
    ).status_code == 403
    assert client.post(
        f"/api/safe-zones/{uid}",
        json={"name": "Home", "geometry_type": "circle", "center_lat": 37.77, "center_lng": -122.41, "radius_m": 100},
    ).status_code == 403
    assert client.post(
        "/api/companion/sessions/create",
        json={"patient_id": uid, "validity_minutes": 60},
    ).status_code == 403

    # Grant full dual consent
    assert _record_consent(
        client, uid, guardian_granted=True, end_user_applicable=True, end_user_granted=True
    ).status_code == 200

    sess_res = client.post(
        "/api/companion/sessions/create",
        json={"patient_id": uid, "validity_minutes": 60},
    )
    assert sess_res.status_code == 200
    sid = sess_res.json()["session_id"]
    token = sess_res.json()["invite_token"]

    # Activate session & post initial location
    assert client.post(
        "/api/companion/invite/consent",
        json={"granted": True, "companion_alias": "Trusted Helper"},
        headers={"X-Companion-Token": token},
    ).status_code == 200
    assert client.post(
        f"/api/companion/sessions/{sid}/location",
        json={"companion_token": token, "lat": 37.7749, "lng": -122.4194, "accuracy_m": 5.0},
    ).status_code == 200

    # Revoke patient consent -> session immediately REVOKED, all companion endpoints blocked
    assert _record_consent(
        client, uid, guardian_granted=True, end_user_applicable=True, end_user_granted=False
    ).status_code == 200

    assert client.post(
        "/api/companion/invite/inspect",
        json={},
        headers={"X-Companion-Token": token},
    ).status_code in (400, 403)
    assert client.post(
        "/api/companion/invite/consent",
        json={"granted": True},
        headers={"X-Companion-Token": token},
    ).status_code in (400, 403)
    assert client.post(
        f"/api/companion/sessions/{sid}/location",
        json={"companion_token": token, "lat": 37.7750, "lng": -122.4195, "accuracy_m": 5.0},
    ).status_code == 403
    assert client.get(f"/api/companion/sessions/active/{uid}").json()["active_session"] is None

    # Re-granting patient consent MUST NOT resurrect previously revoked invite tokens
    assert _record_consent(
        client, uid, guardian_granted=True, end_user_applicable=True, end_user_granted=True
    ).status_code == 200
    assert client.post(
        f"/api/companion/sessions/{sid}/location",
        json={"companion_token": token, "lat": 37.7751, "lng": -122.4196, "accuracy_m": 5.0},
    ).status_code == 403


def test_companion_token_redacted_when_active_and_temp_personal_id_hidden(client: TestClient):
    uid = "patient-4m-privacy"
    assert _record_consent(client, uid).status_code == 200

    create_res = client.post(
        "/api/companion/sessions/create",
        json={"patient_id": uid, "validity_minutes": 60},
    )
    sid = create_res.json()["session_id"]
    token = create_res.json()["invite_token"]

    # Active session polling never exposes hashed/raw invite_token
    pending_active = client.get(f"/api/companion/sessions/active/{uid}").json()["active_session"]
    assert pending_active["status"] == "PENDING_INVITE"
    assert pending_active["invite_token"] is None

    # Even if DB row has a companion_user_id on a temporary trusted_companion session, never leak it
    async def _seed_temp_comp_id():
        async with app_db.async_session() as session:
            row = (
                await session.execute(
                    select(CompanionSessionRow).where(CompanionSessionRow.session_id == sid)
                )
            ).scalar_one()
            row.relationship = "trusted_companion"
            row.companion_user_id = "secret_guest_user_id"
            await session.commit()

    asyncio.run(_seed_temp_comp_id())

    assert client.post(
        "/api/companion/invite/consent",
        json={"granted": True, "companion_alias": "Guest Friend"},
        headers={"X-Companion-Token": token},
    ).status_code == 200

    # Once ACTIVE, polling /sessions/active MUST redact live bearer token & hide temporary guest ID
    active = client.get(f"/api/companion/sessions/active/{uid}").json()["active_session"]
    assert active["status"] == "ACTIVE"
    assert active["invite_token"] is None
    assert active["companion_user_id"] is None

    # Wrong bearer tokens cannot update location or revoke session
    assert client.post(
        f"/api/companion/sessions/{sid}/location",
        json={"companion_token": "forged_token", "lat": 37.7749, "lng": -122.4194},
    ).status_code == 401
    assert client.post(
        f"/api/companion/sessions/{sid}/stop-sharing",
        headers={"X-Companion-Token": "forged_token"},
    ).status_code == 401


def test_websocket_consent_enforcement_revocation_close_and_user_isolation(client: TestClient):
    uid_a = "patient-4m-ws-a"
    uid_b = "patient-4m-ws-b"

    # Unconsented & malformed WebSocket connection attempts rejected
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/risk/{uid_a}"):
            pass
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/alerts/{uid_a}"):
            pass
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/risk/bad..user"):
            pass

    assert _record_consent(client, uid_a).status_code == 200
    assert _record_consent(client, uid_b).status_code == 200

    # Cross-user _fanout guard must drop mismatched user_id payloads before sending
    async def _check_fanout_isolation():
        sent: list[dict] = []

        class _DummyWS:
            async def send_json(self, data):
                sent.append(data)

        risk_stream._risk_connections[uid_b] = [_DummyWS()]
        await risk_stream.push_risk_update(uid_b, {"user_id": uid_a, "risk_score": 99.0})
        assert sent == []
        await risk_stream.push_risk_update(uid_b, {"user_id": uid_b, "risk_score": 10.0})
        assert len(sent) == 1 and sent[0]["user_id"] == uid_b
        risk_stream._risk_connections.clear()

    asyncio.run(_check_fanout_isolation())

    # Active WS connections for uid_a are closed immediately when consent is revoked
    t0 = datetime.now(timezone.utc) - timedelta(seconds=10)
    with client.websocket_connect(f"/ws/risk/{uid_a}") as ws_a, client.websocket_connect(
        f"/ws/risk/{uid_b}"
    ) as ws_b:
        assert client.post(
            "/api/telemetry/ingest",
            json=_telemetry_body(uid_a, t0, speed_mps=0.5),
        ).status_code == 200
        assert ws_a.receive_json()["user_id"] == uid_a

        # Revoking uid_a consent terminates ws_a, while uid_b continues receiving
        assert _record_consent(client, uid_a, guardian_granted=False).status_code == 200
        with pytest.raises(WebSocketDisconnect):
            ws_a.receive_json()

        assert client.post(
            "/api/telemetry/ingest",
            json=_telemetry_body(uid_b, t0 + timedelta(seconds=1), speed_mps=0.5),
        ).status_code == 200
        assert ws_b.receive_json()["user_id"] == uid_b

    # Re-connecting uid_a fails until consent is restored
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/risk/{uid_a}"):
            pass


def test_cross_user_rest_isolation_and_error_redaction(client: TestClient):
    uid_a = "patient-4m-iso-a"
    uid_b = "patient-4m-iso-b"
    assert _record_consent(client, uid_a).status_code == 200
    assert _record_consent(client, uid_b).status_code == 200

    # Unscoped /api/alerts must fail closed
    assert client.get("/api/alerts").status_code == 400

    t0 = datetime.now(timezone.utc) - timedelta(seconds=10)
    # High speed triggers alert only on uid_a
    r_a = client.post(
        "/api/telemetry/ingest",
        json=_telemetry_body(uid_a, t0, speed_mps=7.5),
    )
    assert r_a.status_code == 200
    assert client.get(f"/api/alerts/user/{uid_b}").json() == []
    assert client.get(f"/api/risk-history/{uid_b}").json() == []

    # Model comparison error response must not expose internal server paths
    with patch("app.routers.model_comparison._EVAL_FILE", Path("Z:/nonexistent/secret_path/eval.json")):
        err = client.get("/api/models/comparison")
        assert err.status_code == 503
        assert "secret_path" not in err.text
