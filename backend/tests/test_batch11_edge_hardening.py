"""
Batch 11 — Authentication Edge Hardening, Registration Policy & Rate-Limiting Tests.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete

from app import config as app_config
import app.db as app_db
from app.db import (
    AlertRecordRow,
    CaregiverPatientLinkRow,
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
from app.services.auth_service import link_caregiver_patient, provision_user_account
from app.services.inference_service import reset_inference_engine
from app.services.rate_limiter import reset_rate_limiters
from app.state_machines.behavioral_escalation import reset_behavioral_state
from app.websocket import risk_stream

_PROD_JWT_SECRET = "batch11_prod_test_jwt_secret_minimum_32_bytes_key"


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean_prod_env(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", _PROD_JWT_SECRET)
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("WS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("ENFORCE_HTTPS", "true")
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_DEV", "false")
    monkeypatch.setenv("ENABLE_DEV_SIMULATION", "false")
    monkeypatch.delenv("ALLOW_PUBLIC_REGISTRATION", raising=False)
    monkeypatch.delenv("RATE_LIMIT_ENABLED", raising=False)
    monkeypatch.delenv("RATE_LIMIT_LOGIN_MAX_ATTEMPTS", raising=False)
    monkeypatch.delenv("RATE_LIMIT_LOGIN_IP_MAX", raising=False)
    monkeypatch.delenv("RATE_LIMIT_LOGIN_WINDOW_SEC", raising=False)
    monkeypatch.delenv("RATE_LIMIT_REGISTER_MAX_ATTEMPTS", raising=False)
    monkeypatch.delenv("RATE_LIMIT_TELEMETRY_MAX_REQUESTS", raising=False)
    monkeypatch.delenv("RATE_LIMIT_TELEMETRY_IP_MAX", raising=False)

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
                UserRow,
                AlertRecordRow,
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
    reset_rate_limiters()
    reset_inference_engine()
    reset_behavioral_state()


@pytest.fixture
def https_client():
    with TestClient(app, base_url="https://testserver") as c:
        yield c


def _telemetry_body(user_id: str, ts: datetime) -> dict:
    return {
        "user_id": user_id,
        "timestamp": ts.isoformat(),
        "location": {"lat": 37.7749, "lng": -122.4194, "altitude_m": 15.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": 4.0,
            "speed_mps": 0.4,
            "heading_deg": 90.0,
            "battery_pct": 88,
        },
        "signal_status": {"state": "VALID"},
    }


def test_b11_production_registration_policy_and_malformed_config_fail_closed(
    https_client: TestClient,
    monkeypatch,
):
    # Production disables public registration by default
    caps = https_client.get("/api/auth/capabilities").json()
    assert caps["public_registration_enabled"] is False
    reg_closed = https_client.post(
        "/api/auth/register",
        json={"email": "newpat@example.org", "password": "StrongPassword123!"},
    )
    assert reg_closed.status_code == 403
    assert "disabled" in reg_closed.json()["detail"].lower()

    # Malformed production registration or rate-limit config fails closed at startup validation
    monkeypatch.setenv("ALLOW_PUBLIC_REGISTRATION", "invalid_bool")
    with pytest.raises(RuntimeError, match="ALLOW_PUBLIC_REGISTRATION"):
        app_config.validate_startup_config()
    monkeypatch.delenv("ALLOW_PUBLIC_REGISTRATION", raising=False)

    monkeypatch.setenv("RATE_LIMIT_LOGIN_MAX_ATTEMPTS", "0")
    with pytest.raises(RuntimeError, match="RATE_LIMIT_LOGIN_MAX_ATTEMPTS"):
        app_config.validate_startup_config()
    monkeypatch.setenv("RATE_LIMIT_LOGIN_MAX_ATTEMPTS", "not_an_int")
    with pytest.raises(RuntimeError, match="RATE_LIMIT_LOGIN_MAX_ATTEMPTS"):
        app_config.validate_startup_config()
    monkeypatch.delenv("RATE_LIMIT_LOGIN_MAX_ATTEMPTS", raising=False)

    # Rate limiting cannot be disabled in production
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
    assert app_config.is_rate_limiting_enabled() is True

    # Development enables public registration by default while preserving CLI/operator flows
    monkeypatch.setenv("APP_ENV", "development")
    assert app_config.is_public_registration_enabled() is True
    dev_caps = https_client.get("/api/auth/capabilities").json()
    assert dev_caps["public_registration_enabled"] is True


def test_b11_registration_prevents_email_and_userid_enumeration(
    https_client: TestClient,
    monkeypatch,
):
    monkeypatch.setenv("ALLOW_PUBLIC_REGISTRATION", "true")
    monkeypatch.setenv("RATE_LIMIT_REGISTER_MAX_ATTEMPTS", "20")

    first = https_client.post(
        "/api/auth/register",
        json={
            "email": "existing_pat@example.org",
            "password": "StrongPassword123!",
            "user_id": "pat_b11_taken",
        },
    )
    assert first.status_code == 201

    # Duplicate email (with fresh/blank user_id) vs duplicate user_id (with fresh email)
    # must produce identical status codes and generic detail messages without leaking account existence.
    dup_email = https_client.post(
        "/api/auth/register",
        json={
            "email": "existing_pat@example.org",
            "password": "StrongPassword123!",
            "user_id": "pat_b11_unused",
        },
    )
    dup_uid = https_client.post(
        "/api/auth/register",
        json={
            "email": "brand_new_email@example.org",
            "password": "StrongPassword123!",
            "user_id": "pat_b11_taken",
        },
    )
    assert dup_email.status_code == 400
    assert dup_uid.status_code == 400
    assert dup_email.json()["detail"] == dup_uid.json()["detail"]
    assert "already registered" not in dup_email.json()["detail"].lower()
    assert "email" not in dup_email.json()["detail"].lower()
    assert "user_id" not in dup_email.json()["detail"].lower()


def test_b11_login_rate_limiting_and_non_leaking_responses(
    https_client: TestClient,
    monkeypatch,
    caplog,
):
    async def _seed():
        await provision_user_account(
            user_id="pat_b11_login",
            email="login.target@example.org",
            password="ValidPassword123!",
            role="patient",
        )

    asyncio.run(_seed())
    monkeypatch.setenv("RATE_LIMIT_LOGIN_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("RATE_LIMIT_LOGIN_IP_MAX", "12")
    monkeypatch.setenv("RATE_LIMIT_LOGIN_WINDOW_SEC", "60")

    with caplog.at_level("WARNING"):
        for _ in range(3):
            bad = https_client.post(
                "/api/auth/login",
                json={"email": "login.target@example.org", "password": "WrongPassword999!"},
            )
            assert bad.status_code == 401
            assert bad.json()["detail"] == "Invalid email or password."

        # 4th attempt hits account brute-force limit -> 429 with Retry-After and zero secret/email leak
        throttled = https_client.post(
            "/api/auth/login",
            json={"email": "login.target@example.org", "password": "ValidPassword123!"},
        )
        assert throttled.status_code == 429
        assert int(throttled.headers["Retry-After"]) >= 1
        assert "login.target@example.org" not in throttled.text
        assert "ValidPassword123!" not in throttled.text
        assert "WrongPassword999!" not in throttled.text

    assert "login.target@example.org" not in caplog.text
    assert "ValidPassword123!" not in caplog.text

    # Clearing limiter allows valid login, and successful login clears failure streak
    reset_rate_limiters()
    for _ in range(2):
        assert https_client.post(
            "/api/auth/login",
            json={"email": "login.target@example.org", "password": "WrongPassword!"},
        ).status_code == 401
    ok = https_client.post(
        "/api/auth/login",
        json={"email": "login.target@example.org", "password": "ValidPassword123!"},
    )
    assert ok.status_code == 200


def test_b11_register_and_telemetry_rate_limiting_preserves_valid_device_flow(
    https_client: TestClient,
    monkeypatch,
):
    # 1. Registration rate limit stops automated account creation
    monkeypatch.setenv("ALLOW_PUBLIC_REGISTRATION", "true")
    monkeypatch.setenv("RATE_LIMIT_REGISTER_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("RATE_LIMIT_REGISTER_WINDOW_SEC", "60")

    for idx in range(2):
        r = https_client.post(
            "/api/auth/register",
            json={"email": f"auto_{idx}@example.org", "password": "StrongPassword123!"},
        )
        assert r.status_code == 201
    r_block = https_client.post(
        "/api/auth/register",
        json={"email": "auto_blocked@example.org", "password": "StrongPassword123!"},
    )
    assert r_block.status_code == 429
    assert int(r_block.headers["Retry-After"]) >= 1

    # 2. Telemetry ingestion throttling allows configured valid cadence & rejects floods cleanly
    async def _seed_care():
        await provision_user_account(
            user_id="cg_b11",
            email="cg.b11@example.org",
            password="CaregiverPass123!",
            role="caregiver",
        )
        await provision_user_account(
            user_id="pat_b11_tel",
            email="pat.tel@example.org",
            password="PatientPass123!",
            role="patient",
        )
        await link_caregiver_patient(
            caregiver_id="cg_b11",
            patient_id="pat_b11_tel",
            access_level="primary_guardian",
        )

    asyncio.run(_seed_care())
    login_cg = https_client.post(
        "/api/auth/login",
        json={"email": "cg.b11@example.org", "password": "CaregiverPass123!"},
    )
    assert login_cg.status_code == 200
    hdrs = {"Authorization": f"Bearer {login_cg.json()['access_token']}"}

    assert https_client.post(
        "/api/consent/record",
        headers=hdrs,
        json={
            "user_id": "pat_b11_tel",
            "guardian_consent": {
                "granted": True,
                "granted_at": datetime.now(timezone.utc).isoformat(),
                "guardian_id": "cg_b11",
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    ).status_code == 200

    dev = https_client.post(
        "/api/auth/devices",
        headers=hdrs,
        json={"patient_id": "pat_b11_tel", "device_name": "B11Watch"},
    )
    assert dev.status_code == 201
    dev_hdrs = {"Authorization": f"Bearer {dev.json()['device_token']}"}

    monkeypatch.setenv("RATE_LIMIT_TELEMETRY_MAX_REQUESTS", "3")
    monkeypatch.setenv("RATE_LIMIT_TELEMETRY_IP_MAX", "10")
    monkeypatch.setenv("RATE_LIMIT_TELEMETRY_WINDOW_SEC", "60")

    t0 = datetime.now(timezone.utc) - timedelta(seconds=10)
    for step in range(3):
        res_ok = https_client.post(
            "/api/telemetry/ingest",
            headers=dev_hdrs,
            json=_telemetry_body("pat_b11_tel", t0 + timedelta(seconds=step * 2)),
        )
        assert res_ok.status_code == 200

    # 4th rapid telemetry packet within tight test window hits 429 cleanly without partial state corruption
    res_flood = https_client.post(
        "/api/telemetry/ingest",
        headers=dev_hdrs,
        json=_telemetry_body("pat_b11_tel", t0 + timedelta(seconds=8)),
    )
    assert res_flood.status_code == 429
    assert int(res_flood.headers["Retry-After"]) >= 1

    hist = https_client.get("/api/risk-history/pat_b11_tel", headers=hdrs)
    assert hist.status_code == 200
    assert len(hist.json()) == 3
