"""
Batch 4N — Identity, Authentication, RBAC, Ownership & Fail-Closed Production Security Tests.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select
from starlette.websockets import WebSocketDisconnect

from app import config as app_config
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
from app.services import auth_service
from app.services.auth_service import (
    REFRESH_COOKIE_NAME,
    link_caregiver_patient,
    provision_user_account,
)
from app.services.inference_service import reset_inference_engine
from app.services.rate_limiter import reset_rate_limiters
from app.state_machines.behavioral_escalation import reset_behavioral_state
from app.websocket import risk_stream

_TEST_PROD_JWT_SECRET = "prod_test_jwt_secret_minimum_32_bytes_key_value_4n"


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _prod_fail_closed_env(monkeypatch):
    """Run all Batch 4N security tests in strict production fail-closed configuration."""
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", _TEST_PROD_JWT_SECRET)
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("WS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("TRUSTED_PROXY_IPS", "testclient")
    monkeypatch.setenv("ENFORCE_HTTPS", "true")
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_DEV", "false")
    monkeypatch.setenv("ENABLE_DEV_SIMULATION", "false")

    reset_inference_engine()
    reset_behavioral_state()
    reset_rate_limiters()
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

    asyncio.run(_clean())
    yield
    reset_inference_engine()
    reset_behavioral_state()
    risk_stream._risk_connections.clear()
    risk_stream._alert_connections.clear()
    risk_stream._ws_socket_actors.clear()


@pytest.fixture
def https_client():
    with TestClient(app, base_url="https://testserver") as c:
        yield c


def _telemetry_body(user_id: str, ts: datetime, *, speed_mps: float = 0.8) -> dict:
    return {
        "user_id": user_id,
        "timestamp": ts.isoformat(),
        "location": {"lat": 37.7749, "lng": -122.4194, "altitude_m": 20.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": 5.0,
            "speed_mps": speed_mps,
            "heading_deg": 90.0,
            "battery_pct": 85,
        },
        "signal_status": {"state": "VALID"},
    }


def _consent_body(user_id: str, guardian_granted: bool = True, guardian_id: str = "cg_primary") -> dict:
    return {
        "user_id": user_id,
        "guardian_consent": {
            "granted": guardian_granted,
            "granted_at": datetime.now(timezone.utc).isoformat(),
            "guardian_id": guardian_id,
        },
        "end_user_consent_applicable": False,
        "data_retention_ack": True,
    }


def test_production_fail_closed_config_https_and_simulator_lockdown(monkeypatch):
    # Conflicting APP_ENV vs MOBILITY_ENV or malformed APP_ENV fail closed to production
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("MOBILITY_ENV", "production")
    monkeypatch.setenv("ENFORCE_HTTPS", "false")
    assert app_config.get_app_env() == "production"
    assert app_config.is_production() is True
    assert app_config.is_https_enforced() is True
    assert app_config.is_auth_required() is True
    assert app_config.is_dev_simulation_enabled() is False
    monkeypatch.delenv("MOBILITY_ENV", raising=False)

    monkeypatch.setenv("APP_ENV", "prod_typo")
    assert app_config.get_app_env() == "production"
    assert app_config.is_https_enforced() is True

    # Even if insecure dev env vars are left set, production ignores them
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_DEV", "true")
    monkeypatch.setenv("ENABLE_DEV_SIMULATION", "true")
    monkeypatch.setenv("ENFORCE_HTTPS", "false")
    assert app_config.is_production() is True
    assert app_config.is_https_enforced() is True
    assert app_config.is_auth_required() is True
    assert app_config.is_dev_simulation_enabled() is False
    assert app_config.is_cookie_secure() is True

    # Missing/short JWT secret fails closed
    monkeypatch.setenv("JWT_SECRET", "too-short")
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        app_config.get_jwt_secret()

    monkeypatch.setenv("JWT_SECRET", _TEST_PROD_JWT_SECRET)

    # Capabilities report protected non-simulator state with registration disabled by default
    with TestClient(app, base_url="https://testserver") as client:
        caps = client.get("/api/auth/capabilities").json()
        assert caps == {
            "auth_required": True,
            "dev_simulation_enabled": False,
            "public_registration_enabled": False,
        }

    # Plaintext HTTP requests rejected in production
    with TestClient(app, base_url="http://testserver") as http_client:
        assert http_client.get("/api/auth/me").status_code == 403
        assert http_client.post(
            "/api/auth/login",
            json={"email": "x@example.org", "password": "Password123!"},
        ).status_code == 403


def test_registration_role_escalation_jwt_refresh_rotation_and_logout(https_client: TestClient, monkeypatch):
    # Production disables public registration by default
    disabled_reg = https_client.post(
        "/api/auth/register",
        json={"email": "blocked@example.org", "password": "StrongPassword123!"},
    )
    assert disabled_reg.status_code == 403

    monkeypatch.setenv("ALLOW_PUBLIC_REGISTRATION", "true")

    # Public registration cannot create caregiver or technical roles or send unexpected fields
    for forbidden_role in ("caregiver", "technical", "admin"):
        r = https_client.post(
            "/api/auth/register",
            json={
                "email": f"bad_{forbidden_role}@example.org",
                "password": "StrongPassword123!",
                "role": forbidden_role,
            },
        )
        assert r.status_code == 403

    r_extra = https_client.post(
        "/api/auth/register",
        json={
            "email": "extra@example.org",
            "password": "StrongPassword123!",
            "role": "patient",
            "is_active": True,
        },
    )
    assert r_extra.status_code == 422

    # Valid patient registration hashes password with Argon2id & sets Secure HttpOnly cookie
    reg = https_client.post(
        "/api/auth/register",
        json={
            "email": "pat1@example.org",
            "password": "StrongPassword123!",
            "user_id": "patient_4n_1",
        },
    )
    assert reg.status_code == 201
    token1 = reg.json()["access_token"]
    assert reg.json()["user"]["role"] == "patient"
    cookie_header = reg.headers.get("set-cookie", "").lower()
    assert "httponly" in cookie_header and "secure" in cookie_header
    first_refresh_cookie = reg.cookies.get(REFRESH_COOKIE_NAME)
    assert first_refresh_cookie

    async def _check_hash():
        async with app_db.async_session() as session:
            u = (
                await session.execute(select(UserRow).where(UserRow.user_id == "patient_4n_1"))
            ).scalar_one()
            assert u.password_hash.startswith("$argon2id$")
            assert "StrongPassword123!" not in u.password_hash

    asyncio.run(_check_hash())

    # Invalid password returns generic 401
    bad_login = https_client.post(
        "/api/auth/login",
        json={"email": "pat1@example.org", "password": "WrongPassword!"},
    )
    assert bad_login.status_code == 401
    assert "argon" not in bad_login.text.lower()

    # Tampered/expired/wrong-claim JWT rejected
    bad_sig = jwt.encode(
        {
            "sub": "patient_4n_1",
            "role": "caregiver",
            "tv": 1,
            "jti": "j1",
            "iss": "mobility-guardian",
            "aud": "mobility-guardian-api",
            "iat": 1,
            "exp": int((datetime.now(timezone.utc) + timedelta(minutes=5)).timestamp()),
        },
        "wrong_secret_wrong_secret_wrong_secret",
        algorithm="HS256",
    )
    assert https_client.get("/api/auth/me", headers={"Authorization": f"Bearer {bad_sig}"}).status_code == 401

    # Refresh/cookie endpoints enforce CSRF Origin and Sec-Fetch-Site allowlists
    assert https_client.post(
        "/api/auth/refresh",
        headers={"Origin": "https://evil.example.org"},
        cookies={REFRESH_COOKIE_NAME: first_refresh_cookie},
    ).status_code == 403
    assert https_client.post(
        "/api/auth/refresh",
        headers={"Sec-Fetch-Site": "cross-site"},
        cookies={REFRESH_COOKIE_NAME: first_refresh_cookie},
    ).status_code == 403
    assert https_client.post(
        "/api/auth/login",
        headers={"Origin": "https://evil.example.org"},
        json={"email": "pat1@example.org", "password": "StrongPassword123!"},
    ).status_code == 403
    assert https_client.post(
        "/api/auth/register",
        headers={"Origin": "https://evil.example.org"},
        json={"email": "csrfpat@example.org", "password": "StrongPassword123!"},
    ).status_code == 403

    # Refresh rotation issues new cookie and invalidates old cookie; replaying old cookie revokes all
    ref_ok = https_client.post(
        "/api/auth/refresh",
        headers={"Origin": "https://care.example.org", "Sec-Fetch-Site": "same-origin"},
        cookies={REFRESH_COOKIE_NAME: first_refresh_cookie},
    )
    assert ref_ok.status_code == 200
    rotated_token = ref_ok.json()["access_token"]
    assert ref_ok.cookies.get(REFRESH_COOKIE_NAME) != first_refresh_cookie

    replay = https_client.post("/api/auth/refresh", cookies={REFRESH_COOKIE_NAME: first_refresh_cookie})
    assert replay.status_code == 401
    # Previously valid access token also revoked due to token_version bump on compromise
    assert https_client.get(
        "/api/auth/me", headers={"Authorization": f"Bearer {rotated_token}"}
    ).status_code == 401

    # Re-login + CSRF-checked logout revokes tokens immediately
    login_ok = https_client.post(
        "/api/auth/login",
        json={"email": "pat1@example.org", "password": "StrongPassword123!"},
    )
    assert login_ok.status_code == 200
    tok = login_ok.json()["access_token"]
    assert https_client.post(
        "/api/auth/logout",
        headers={"Authorization": f"Bearer {tok}", "Origin": "https://evil.example.org"},
    ).status_code == 403
    assert https_client.post(
        "/api/auth/logout", headers={"Authorization": f"Bearer {tok}"}
    ).status_code == 200
    assert https_client.get("/api/auth/me", headers={"Authorization": f"Bearer {tok}"}).status_code == 401


def test_rbac_ownership_primary_secondary_technical_and_alert_idor(https_client: TestClient):
    async def _seed():
        await provision_user_account(
            user_id="cg_prim", email="prim@example.org", password="CaregiverPass123!", role="caregiver"
        )
        await provision_user_account(
            user_id="cg_sec", email="sec@example.org", password="CaregiverPass123!", role="caregiver"
        )
        await provision_user_account(
            user_id="cg_other", email="other@example.org", password="CaregiverPass123!", role="caregiver"
        )
        await provision_user_account(
            user_id="tech_1", email="tech@example.org", password="TechPass12345!", role="technical"
        )
        await provision_user_account(
            user_id="pat_a", email="pata@example.org", password="PatientPass123!", role="patient"
        )
        await provision_user_account(
            user_id="pat_b", email="patb@example.org", password="PatientPass123!", role="patient"
        )
        await link_caregiver_patient(caregiver_id="cg_prim", patient_id="pat_a", access_level="primary_guardian")
        # Attempting to link a second active primary_guardian for pat_a must fail
        with pytest.raises(ValueError, match="already has an active primary guardian"):
            await link_caregiver_patient(
                caregiver_id="cg_other", patient_id="pat_a", access_level="primary_guardian"
            )

    asyncio.run(_seed())

    def _login(email: str, pw: str) -> dict[str, str]:
        r = https_client.post("/api/auth/login", json={"email": email, "password": pw})
        assert r.status_code == 200
        return {"Authorization": f"Bearer {r.json()['access_token']}"}

    h_prim = _login("prim@example.org", "CaregiverPass123!")
    h_sec = _login("sec@example.org", "CaregiverPass123!")
    h_other = _login("other@example.org", "CaregiverPass123!")
    h_tech = _login("tech@example.org", "TechPass12345!")
    h_pat_a = _login("pata@example.org", "PatientPass123!")
    h_pat_b = _login("patb@example.org", "PatientPass123!")

    # Unauthenticated requests fail closed (401) across protected endpoints
    assert https_client.get("/api/alerts/user/pat_a").status_code == 401
    assert https_client.get("/api/risk-history/pat_a").status_code == 401
    assert https_client.get("/api/wearable/pat_a/latest").status_code == 401
    assert https_client.get("/api/models/comparison").status_code == 401

    # Primary guardian assigns secondary caregiver; secondary caregiver cannot assign/promote
    assert https_client.post(
        "/api/auth/caregivers/assign",
        headers=h_prim,
        json={"caregiver_email": "sec@example.org", "patient_id": "pat_a", "access_level": "secondary_caregiver"},
    ).status_code == 200
    assert https_client.post(
        "/api/auth/caregivers/assign",
        headers=h_sec,
        json={"caregiver_email": "other@example.org", "patient_id": "pat_a", "access_level": "secondary_caregiver"},
    ).status_code == 403

    # Consent & Safe Zone & Companion management restricted to primary_guardian only
    assert https_client.post("/api/consent/record", headers=h_pat_a, json=_consent_body("pat_a")).status_code == 403
    assert https_client.post("/api/consent/record", headers=h_sec, json=_consent_body("pat_a")).status_code == 403
    assert https_client.post("/api/consent/record", headers=h_prim, json=_consent_body("pat_a")).status_code == 200

    sz_payload = {"name": "Home", "geometry_type": "circle", "center_lat": 37.77, "center_lng": -122.41, "radius_m": 100}
    assert https_client.post("/api/safe-zones/pat_a", headers=h_sec, json=sz_payload).status_code == 403
    assert https_client.post("/api/safe-zones/pat_a", headers=h_pat_a, json=sz_payload).status_code == 403
    sz_res = https_client.post("/api/safe-zones/pat_a", headers=h_prim, json=sz_payload)
    assert sz_res.status_code == 201
    zone_id = sz_res.json()["zone_id"]
    assert https_client.delete(f"/api/safe-zones/pat_a/{zone_id}", headers=h_sec).status_code == 403

    # Device provisioning bound strictly to primary_guardian -> patient
    assert https_client.post(
        "/api/auth/devices", headers=h_sec, json={"patient_id": "pat_a", "device_name": "Watch"}
    ).status_code == 403
    dev_res = https_client.post(
        "/api/auth/devices", headers=h_prim, json={"patient_id": "pat_a", "device_name": "Watch"}
    )
    assert dev_res.status_code == 201
    dev_id = dev_res.json()["device_id"]
    dev_tok = dev_res.json()["device_token"]

    # Device credentials cannot call human APIs
    assert https_client.get("/api/auth/me", headers={"Authorization": f"Bearer {dev_tok}"}).status_code == 403
    # Telemetry strictly requires patient-bound device token (unauthenticated, caregiver, tech & human patient JWTs rejected)
    ts0 = datetime.now(timezone.utc) - timedelta(seconds=10)
    assert https_client.post(
        "/api/telemetry/ingest", json=_telemetry_body("pat_a", ts0, speed_mps=7.5)
    ).status_code == 401
    assert https_client.post(
        "/api/telemetry/ingest", headers=h_prim, json=_telemetry_body("pat_a", ts0, speed_mps=7.5)
    ).status_code == 403
    assert https_client.post(
        "/api/telemetry/ingest", headers=h_tech, json=_telemetry_body("pat_a", ts0, speed_mps=7.5)
    ).status_code == 403
    assert https_client.post(
        "/api/telemetry/ingest", headers=h_pat_a, json=_telemetry_body("pat_a", ts0, speed_mps=7.5)
    ).status_code == 403
    assert https_client.post(
        "/api/telemetry/ingest",
        headers={"Authorization": f"Bearer {dev_tok}"},
        json=_telemetry_body("pat_b", ts0, speed_mps=7.5),
    ).status_code == 403
    # Valid bound device succeeds & generates alert
    assert https_client.post(
        "/api/telemetry/ingest",
        headers={"Authorization": f"Bearer {dev_tok}"},
        json=_telemetry_body("pat_a", ts0, speed_mps=7.5),
    ).status_code == 200

    # Simulator endpoint unconditionally disabled in production
    assert https_client.post(
        "/api/companion/simulation/step",
        headers=h_tech,
        json={"patient_id": "pat_a", "scenario": "WALKING_TOGETHER"},
    ).status_code == 403
    assert https_client.post(
        "/api/companion/simulation/step",
        headers=h_prim,
        json={"patient_id": "pat_a", "scenario": "WALKING_TOGETHER"},
    ).status_code == 403

    # Technical user gets anonymized summary & model comparison ONLY; denied all patient PHI endpoints
    assert https_client.get("/api/models/comparison", headers=h_tech).status_code == 200
    tech_sum = https_client.get("/api/models/technical-summary", headers=h_tech)
    assert tech_sum.status_code == 200
    assert tech_sum.json()["privacy_scope"] == "ANONYMIZED_AGGREGATE_ONLY"
    assert "pat_a" not in tech_sum.text

    for forbidden_path in (
        "/api/risk-history/pat_a",
        "/api/wearable/pat_a/latest",
        "/api/alerts/user/pat_a",
        "/api/safe-zones/pat_a",
        "/api/consent/pat_a",
        "/api/companion/sessions/active/pat_a",
    ):
        assert https_client.get(forbidden_path, headers=h_tech).status_code == 403
        assert https_client.get(forbidden_path, headers=h_other).status_code == 403
        assert https_client.get(forbidden_path, headers=h_pat_b).status_code == 403

    # Alert-ID ownership check prevents IDOR across unassigned users & patients
    alerts = https_client.get("/api/alerts/user/pat_a", headers=h_sec).json()
    assert len(alerts) == 1
    alert_id = alerts[0]["alert_id"]
    assert https_client.get(f"/api/alerts/{alert_id}", headers=h_other).status_code == 403
    assert https_client.get(f"/api/alerts/{alert_id}", headers=h_tech).status_code == 403
    assert https_client.get(f"/api/alerts/{alert_id}", headers=h_pat_b).status_code == 403
    assert https_client.post(f"/api/alerts/{alert_id}/dismiss", headers=h_pat_a).status_code == 403
    assert https_client.post(f"/api/alerts/{alert_id}/dismiss", headers=h_other).status_code == 403
    # Secondary caregiver IS permitted to dismiss assigned patient's safety alert
    assert https_client.post(f"/api/alerts/{alert_id}/dismiss", headers=h_sec).status_code == 200

    # Device revocation stops subsequent telemetry immediately
    assert https_client.post(f"/api/auth/devices/{dev_id}/revoke", headers=h_prim).status_code == 200
    assert https_client.post(
        "/api/telemetry/ingest",
        headers={"Authorization": f"Bearer {dev_tok}"},
        json=_telemetry_body("pat_a", ts0 + timedelta(seconds=5), speed_mps=0.5),
    ).status_code == 401


def test_websocket_tickets_origin_validation_and_revocation_close(https_client: TestClient):
    async def _seed():
        await provision_user_account(
            user_id="cg_prim_ws", email="primws@example.org", password="CaregiverPass123!", role="caregiver"
        )
        await provision_user_account(
            user_id="cg_sec_ws", email="secws@example.org", password="CaregiverPass123!", role="caregiver"
        )
        await provision_user_account(
            user_id="tech_ws", email="techws@example.org", password="TechPass12345!", role="technical"
        )
        await link_caregiver_patient(caregiver_id="cg_prim_ws", patient_id="pat_ws", access_level="primary_guardian")
        await link_caregiver_patient(caregiver_id="cg_sec_ws", patient_id="pat_ws", access_level="secondary_caregiver")

    asyncio.run(_seed())

    h_prim = {"Authorization": f"Bearer {https_client.post('/api/auth/login', json={'email': 'primws@example.org', 'password': 'CaregiverPass123!'}).json()['access_token']}"}
    h_sec = {"Authorization": f"Bearer {https_client.post('/api/auth/login', json={'email': 'secws@example.org', 'password': 'CaregiverPass123!'}).json()['access_token']}"}
    h_tech = {"Authorization": f"Bearer {https_client.post('/api/auth/login', json={'email': 'techws@example.org', 'password': 'TechPass12345!'}).json()['access_token']}"}

    # WS ticket cannot be issued without active patient consent
    assert https_client.post(
        "/api/auth/ws-ticket", headers=h_prim, json={"patient_id": "pat_ws", "stream": "risk"}
    ).status_code == 403

    assert https_client.post("/api/consent/record", headers=h_prim, json=_consent_body("pat_ws")).status_code == 200
    dev_tok = https_client.post(
        "/api/auth/devices", headers=h_prim, json={"patient_id": "pat_ws", "device_name": "Phone"}
    ).json()["device_token"]

    # Technical user cannot obtain WS ticket
    assert https_client.post("/api/auth/ws-ticket", headers=h_tech, json={"patient_id": "pat_ws"}).status_code == 403

    # Missing ticket / foreign origin rejected
    with pytest.raises(WebSocketDisconnect):
        with https_client.websocket_connect("/ws/risk/pat_ws"):
            pass

    t_prim_wrong_stream = https_client.post(
        "/api/auth/ws-ticket", headers=h_prim, json={"patient_id": "pat_ws", "stream": "risk"}
    ).json()["ticket"]
    with pytest.raises(WebSocketDisconnect):
        with https_client.websocket_connect(
            f"/ws/alerts/pat_ws?ticket={t_prim_wrong_stream}",
            headers={"Origin": "https://care.example.org", "X-Forwarded-Proto": "wss"},
        ):
            pass

    t_prim = https_client.post(
        "/api/auth/ws-ticket", headers=h_prim, json={"patient_id": "pat_ws", "stream": "risk"}
    ).json()["ticket"]
    t_sec = https_client.post(
        "/api/auth/ws-ticket", headers=h_sec, json={"patient_id": "pat_ws", "stream": "risk"}
    ).json()["ticket"]

    with pytest.raises(WebSocketDisconnect):
        with https_client.websocket_connect(
            f"/ws/risk/pat_ws?ticket={t_prim}",
            headers={"Origin": "https://evil.example.com", "X-Forwarded-Proto": "wss"},
        ):
            pass

    # Plaintext ws:// without TLS proxy header fails closed in production
    with pytest.raises(WebSocketDisconnect):
        with https_client.websocket_connect(
            f"/ws/risk/pat_ws?ticket={t_prim}",
            headers={"Origin": "https://care.example.org"},
        ):
            pass

    # Valid ticket + allowed Origin + WSS connects; ticket cannot be reused once consumed
    with https_client.websocket_connect(
        f"/ws/risk/pat_ws?ticket={t_prim}",
        headers={"Origin": "https://care.example.org", "X-Forwarded-Proto": "wss"},
    ) as ws_prim, https_client.websocket_connect(
        f"/ws/risk/pat_ws?ticket={t_sec}",
        headers={"Origin": "https://care.example.org", "X-Forwarded-Proto": "wss"},
    ) as ws_sec:
        # Ticket replay must fail
        with pytest.raises(WebSocketDisconnect):
            with https_client.websocket_connect(
                f"/ws/risk/pat_ws?ticket={t_prim}",
                headers={"Origin": "https://care.example.org", "X-Forwarded-Proto": "wss"},
            ):
                pass

        ts0 = datetime.now(timezone.utc) - timedelta(seconds=10)
        assert https_client.post(
            "/api/telemetry/ingest",
            headers={"Authorization": f"Bearer {dev_tok}"},
            json=_telemetry_body("pat_ws", ts0, speed_mps=1.0),
        ).status_code == 200
        assert ws_prim.receive_json()["user_id"] == "pat_ws"
        assert ws_sec.receive_json()["user_id"] == "pat_ws"

        # Revoking secondary caregiver closes ONLY secondary caregiver's socket
        assert https_client.post(
            "/api/auth/caregivers/revoke",
            headers=h_prim,
            json={"caregiver_id": "cg_sec_ws", "patient_id": "pat_ws"},
        ).status_code == 200
        with pytest.raises(WebSocketDisconnect):
            ws_sec.receive_json()

        assert https_client.post(
            "/api/telemetry/ingest",
            headers={"Authorization": f"Bearer {dev_tok}"},
            json=_telemetry_body("pat_ws", ts0 + timedelta(seconds=2), speed_mps=1.0),
        ).status_code == 200
        assert ws_prim.receive_json()["user_id"] == "pat_ws"

        # Logging out primary guardian immediately closes remaining socket
        assert https_client.post("/api/auth/logout", headers=h_prim).status_code == 200
        with pytest.raises(WebSocketDisconnect):
            ws_prim.receive_json()

    # Refresh token replay immediately terminates newly opened WS sockets for that actor
    login_1 = https_client.post(
        "/api/auth/login",
        json={"email": "primws@example.org", "password": "CaregiverPass123!"},
    )
    stale_cookie = login_1.cookies.get(REFRESH_COOKIE_NAME)
    fresh_res = https_client.post("/api/auth/refresh", cookies={REFRESH_COOKIE_NAME: stale_cookie})
    assert fresh_res.status_code == 200
    fresh_hdr = {"Authorization": f"Bearer {fresh_res.json()['access_token']}"}
    t_replay_ws = https_client.post(
        "/api/auth/ws-ticket", headers=fresh_hdr, json={"patient_id": "pat_ws", "stream": "risk"}
    ).json()["ticket"]
    with https_client.websocket_connect(
        f"/ws/risk/pat_ws?ticket={t_replay_ws}",
        headers={"Origin": "https://care.example.org", "X-Forwarded-Proto": "wss"},
    ) as ws_live:
        replay_res = https_client.post("/api/auth/refresh", cookies={REFRESH_COOKIE_NAME: stale_cookie})
        assert replay_res.status_code == 401
        with pytest.raises(WebSocketDisconnect):
            ws_live.receive_json()


def test_companion_workflow_and_ws_alerts_under_prod_auth(https_client: TestClient):
    async def _seed():
        await provision_user_account(
            user_id="cg_prim_c", email="primc@example.org", password="CaregiverPass123!", role="caregiver"
        )
        await provision_user_account(
            user_id="cg_sec_c", email="secc@example.org", password="CaregiverPass123!", role="caregiver"
        )
        await link_caregiver_patient(caregiver_id="cg_prim_c", patient_id="pat_c", access_level="primary_guardian")
        await link_caregiver_patient(caregiver_id="cg_sec_c", patient_id="pat_c", access_level="secondary_caregiver")

    asyncio.run(_seed())
    h_prim = {"Authorization": f"Bearer {https_client.post('/api/auth/login', json={'email': 'primc@example.org', 'password': 'CaregiverPass123!'}).json()['access_token']}"}
    h_sec = {"Authorization": f"Bearer {https_client.post('/api/auth/login', json={'email': 'secc@example.org', 'password': 'CaregiverPass123!'}).json()['access_token']}"}

    assert https_client.post("/api/consent/record", headers=h_prim, json=_consent_body("pat_c")).status_code == 200
    dev_tok = https_client.post(
        "/api/auth/devices", headers=h_prim, json={"patient_id": "pat_c", "device_name": "Belt"}
    ).json()["device_token"]

    # Secondary caregiver cannot create companion invite; primary guardian can
    assert https_client.post(
        "/api/companion/sessions/create",
        headers=h_sec,
        json={"patient_id": "pat_c", "validity_minutes": 30},
    ).status_code == 403
    sess = https_client.post(
        "/api/companion/sessions/create",
        headers=h_prim,
        json={"patient_id": "pat_c", "validity_minutes": 30},
    )
    assert sess.status_code == 200
    sid = sess.json()["session_id"]
    invite_tok = sess.json()["invite_token"]

    # Guest companion flow works over HTTPS without human login using scoped invite token in header
    assert https_client.post(
        "/api/companion/invite/inspect",
        json={},
        headers={"X-Companion-Token": invite_tok},
    ).status_code == 200
    assert https_client.post(
        "/api/companion/invite/consent",
        json={"granted": True, "companion_alias": "Neighbor Lee"},
        headers={"X-Companion-Token": invite_tok},
    ).status_code == 200
    assert https_client.post(
        f"/api/companion/sessions/{sid}/location",
        json={"companion_token": invite_tok, "lat": 37.7749, "lng": -122.4194, "accuracy_m": 5.0},
    ).status_code == 200

    # Secondary caregiver can view active companion status (with bearer token redacted) but cannot end session
    sec_active = https_client.get("/api/companion/sessions/active/pat_c", headers=h_sec)
    assert sec_active.status_code == 200
    assert sec_active.json()["active_session"]["companion_alias"] == "Neighbor Lee"
    assert sec_active.json()["active_session"]["invite_token"] is None
    assert https_client.post(f"/api/companion/sessions/{sid}/end", headers=h_sec).status_code == 403

    # Alert WebSocket delivers live alerts when authorized via ticket
    t_alert = https_client.post("/api/auth/ws-ticket", headers=h_sec, json={"patient_id": "pat_c"}).json()["ticket"]
    with https_client.websocket_connect(
        f"/ws/alerts/pat_c?ticket={t_alert}",
        headers={"Origin": "https://care.example.org", "X-Forwarded-Proto": "wss"},
    ) as ws_alerts:
        assert https_client.post(
            "/api/telemetry/ingest",
            headers={"Authorization": f"Bearer {dev_tok}"},
            json=_telemetry_body("pat_c", datetime.now(timezone.utc) - timedelta(seconds=5), speed_mps=8.0),
        ).status_code == 200
        alert_msg = ws_alerts.receive_json()
        assert alert_msg["user_id"] == "pat_c"
        assert alert_msg["status"] == "PENDING"

    # Companion can stop sharing independently using scoped companion_token header
    assert https_client.post(
        f"/api/companion/sessions/{sid}/stop-sharing",
        headers={"X-Companion-Token": invite_tok},
    ).status_code == 200
    assert https_client.post(
        f"/api/companion/sessions/{sid}/location",
        json={"companion_token": invite_tok, "lat": 37.7750, "lng": -122.4195},
    ).status_code == 403
