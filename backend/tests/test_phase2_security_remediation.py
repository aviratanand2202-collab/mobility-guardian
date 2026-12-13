"""
Phase 2 Critical Security Remediation Tests.

Covers:
1. Companion token hashing, header/body transport, replay prevention, URL secret rejection,
   and safe migration of legacy plaintext CompanionSessionRow tokens.
2. Trusted reverse-proxy X-Forwarded-Proto enforcement for HTTP and WebSockets.
3. Production HTTP security headers (CSP, HSTS only on HTTPS, XFO, nosniff, Referrer-Policy).
4. Fail-closed startup validation of BACKUP_ENCRYPTION_KEY in production.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import secrets
import sys

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, text
from starlette.websockets import WebSocketDisconnect

import app.config as app_config
import app.db as app_db
from app.db import (
    CompanionSessionRow,
    ConsentRecordRow,
    UserRow,
    apply_schema_and_migrations,
    dispose_engine,
    init_db,
)
from app.main import app
from app.services.auth_service import (
    create_access_token,
    hash_opaque_token,
    link_caregiver_patient,
    provision_user_account,
)
from app.services.rate_limiter import reset_rate_limiters

_JWT_SECRET = "phase2_security_test_jwt_secret_minimum_32_bytes"
_BACKUP_KEY = secrets.token_hex(32)


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", _JWT_SECRET)
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", _BACKUP_KEY)
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY_ID", "k_test")
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("WS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_DEV", "false")
    monkeypatch.setenv("TRUSTED_PROXY_IPS", "127.0.0.1,::1")
    reset_rate_limiters()

    async def _wipe():
        async with app_db.async_session() as session:
            for m in (CompanionSessionRow, ConsentRecordRow, UserRow):
                await session.execute(delete(m))
            await session.commit()

    asyncio.run(_wipe())
    yield


def _seed_patient_and_caregiver():
    async def _seed():
        cg = await provision_user_account(
            user_id="cg_sec_p2",
            email="cg_sec_p2@example.org",
            password="CaregiverPassword123!",
            role="caregiver",
            display_name="Guardian",
        )
        await provision_user_account(
            user_id="pt_sec_p2",
            email="pt_sec_p2@example.org",
            password="PatientPassword123!",
            role="patient",
            display_name="Patient",
        )
        await link_caregiver_patient(
            caregiver_id="cg_sec_p2",
            patient_id="pt_sec_p2",
            access_level="primary_guardian",
            relationship="mother",
        )
        async with app_db.async_session() as session:
            now = datetime.now(timezone.utc)
            session.add(
                ConsentRecordRow(
                    user_id="pt_sec_p2",
                    guardian_granted=True,
                    guardian_id="cg_sec_p2",
                    guardian_granted_at=now,
                    end_user_consent_applicable=False,
                    end_user_granted=False,
                    data_retention_ack=True,
                )
            )
            await session.commit()
        tok, _ = create_access_token(cg)
        return tok

    return asyncio.run(_seed())


def test_companion_token_hashing_header_transport_replay_and_url_rejection():
    jwt_tok = _seed_patient_and_caregiver()
    client = TestClient(app, base_url="https://care.example.org")
    auth_h = {"Authorization": f"Bearer {jwt_tok}"}

    # 1. Create companion session -> raw token returned ONCE, DB stores hash only
    res = client.post(
        "/api/companion/sessions/create",
        json={"patient_id": "pt_sec_p2", "validity_minutes": 60},
        headers=auth_h,
    )
    assert res.status_code == 200, res.text
    sid = res.json()["session_id"]
    raw_tok = res.json()["invite_token"]
    assert raw_tok

    async def _check_db_hash():
        async with app_db.async_session() as session:
            row = (
                await session.execute(
                    select(CompanionSessionRow).where(CompanionSessionRow.session_id == sid)
                )
            ).scalar_one()
            assert row.invite_token == f"hashed:{sid}"
            assert row.invite_token_hash == hash_opaque_token(raw_tok)

    asyncio.run(_check_db_hash())

    # 2. Active session poll never exposes invite_token
    act = client.get("/api/companion/sessions/active/pt_sec_p2", headers=auth_h)
    assert act.status_code == 200
    assert act.json()["active_session"]["invite_token"] is None

    # 3. Inspect & consent via X-Companion-Token header
    insp = client.post(
        "/api/companion/invite/inspect",
        json={},
        headers={"X-Companion-Token": raw_tok},
    )
    assert insp.status_code == 200, insp.text
    assert insp.json()["session_id"] == sid

    # Query param secret must be rejected
    insp_q = client.post(f"/api/companion/invite/inspect?invite_token={raw_tok}", json={})
    assert insp_q.status_code == 400

    cons = client.post(
        "/api/companion/invite/consent",
        json={"granted": True, "companion_alias": "Trusted Friend"},
        headers={"X-Companion-Token": raw_tok},
    )
    assert cons.status_code == 200, cons.text

    # 4. Replay prevention on already-consumed invite
    replay = client.post(
        "/api/companion/invite/consent",
        json={"granted": True, "companion_alias": "Hijack"},
        headers={"X-Companion-Token": raw_tok},
    )
    assert replay.status_code == 409

    # 5. Stop-sharing rejects query param and accepts X-Companion-Token header
    stop_q = client.post(f"/api/companion/sessions/{sid}/stop-sharing?companion_token={raw_tok}")
    assert stop_q.status_code == 400

    stop_bad = client.post(
        f"/api/companion/sessions/{sid}/stop-sharing",
        headers={"X-Companion-Token": "wrong_token"},
    )
    assert stop_bad.status_code == 401

    stop_ok = client.post(
        f"/api/companion/sessions/{sid}/stop-sharing",
        headers={"X-Companion-Token": raw_tok},
    )
    assert stop_ok.status_code == 200, stop_ok.text


def test_legacy_plaintext_companion_session_migration():
    _seed_patient_and_caregiver()

    async def _test_mig():
        now = datetime.now(timezone.utc)
        async with app_db.async_session() as session:
            session.add(
                CompanionSessionRow(
                    session_id="cs_legacy_mig",
                    patient_id="pt_sec_p2",
                    caregiver_id="cg_sec_p2",
                    invite_token="legacy_plain_tok_123",
                    invite_token_hash=None,
                    status="PENDING_INVITE",
                    created_at=now,
                    expires_at=now + timedelta(hours=1),
                    consent_granted=False,
                )
            )
            await session.commit()

        await apply_schema_and_migrations(app_db.engine)

        async with app_db.async_session() as session:
            row = (
                await session.execute(
                    select(CompanionSessionRow).where(CompanionSessionRow.session_id == "cs_legacy_mig")
                )
            ).scalar_one()
            assert row.invite_token == "hashed:cs_legacy_mig"
            assert row.invite_token_hash == hash_opaque_token("legacy_plain_tok_123")

    asyncio.run(_test_mig())

    # Migrated token still works via X-Companion-Token
    client = TestClient(app, base_url="https://care.example.org")
    insp = client.post(
        "/api/companion/invite/inspect",
        json={},
        headers={"X-Companion-Token": "legacy_plain_tok_123"},
    )
    assert insp.status_code == 200, insp.text


def test_trusted_proxy_https_and_websocket_enforcement(monkeypatch):
    jwt_tok = _seed_patient_and_caregiver()
    http_client = TestClient(app, base_url="http://care.example.org")

    # 1. Direct HTTP without forwarded headers -> 403
    r1 = http_client.get("/api/consent/pt_sec_p2", headers={"Authorization": f"Bearer {jwt_tok}"})
    assert r1.status_code == 403

    # 2. Direct HTTP with spoofed X-Forwarded-Proto: https from untrusted peer ('testclient') -> 403
    r2 = http_client.get(
        "/api/consent/pt_sec_p2",
        headers={"Authorization": f"Bearer {jwt_tok}", "X-Forwarded-Proto": "https"},
    )
    assert r2.status_code == 403

    # Untrusted WebSocket with spoofed X-Forwarded-Proto: https -> rejected (1008)
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with http_client.websocket_connect(
            "/ws/risk/pt_sec_p2?ticket=dummy",
            headers={"Origin": "https://care.example.org", "X-Forwarded-Proto": "https"},
        ):
            pass
    assert exc_info.value.code == 1008

    # 3. Trusted proxy forwarding HTTPS -> allowed
    monkeypatch.setenv("TRUSTED_PROXY_IPS", "testclient")
    r3 = http_client.get(
        "/api/consent/pt_sec_p2",
        headers={"Authorization": f"Bearer {jwt_tok}", "X-Forwarded-Proto": "https"},
    )
    assert r3.status_code == 200

    tk = http_client.post(
        "/api/auth/ws-ticket",
        json={"patient_id": "pt_sec_p2", "stream": "risk"},
        headers={"Authorization": f"Bearer {jwt_tok}", "X-Forwarded-Proto": "https"},
    )
    assert tk.status_code == 200
    ticket = tk.json()["ticket"]
    with http_client.websocket_connect(
        f"/ws/risk/pt_sec_p2?ticket={ticket}",
        headers={"Origin": "https://care.example.org", "X-Forwarded-Proto": "https"},
    ) as ws:
        assert ws is not None

    # 4. Untrusted proxy IP configured -> 'testclient' rejected again
    monkeypatch.setenv("TRUSTED_PROXY_IPS", "10.0.0.99")
    r4 = http_client.get(
        "/api/consent/pt_sec_p2",
        headers={"Authorization": f"Bearer {jwt_tok}", "X-Forwarded-Proto": "https"},
    )
    assert r4.status_code == 403


def test_http_security_headers_production_vs_dev(monkeypatch):
    # Production HTTPS -> full headers + HSTS + enforcing CSP
    https_client = TestClient(app, base_url="https://care.example.org")
    r_prod = https_client.get("/health")
    assert r_prod.status_code == 200
    assert r_prod.headers["x-content-type-options"] == "nosniff"
    assert r_prod.headers["x-frame-options"] == "DENY"
    assert r_prod.headers["referrer-policy"] == "no-referrer"
    assert "strict-transport-security" in r_prod.headers
    assert "content-security-policy" in r_prod.headers
    assert "content-security-policy-report-only" not in r_prod.headers

    # Development HTTP -> Report-Only CSP and NO HSTS
    monkeypatch.setenv("APP_ENV", "development")
    dev_client = TestClient(app, base_url="http://127.0.0.1:8000")
    r_dev = dev_client.get("/health")
    assert r_dev.status_code == 200
    assert r_dev.headers["x-content-type-options"] == "nosniff"
    assert "strict-transport-security" not in r_dev.headers
    assert "content-security-policy-report-only" in r_dev.headers


def test_backup_encryption_startup_validation(monkeypatch):
    # Missing in production -> fail closed
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("BACKUP_ENCRYPTION_KEY", raising=False)
    with pytest.raises(RuntimeError, match="BACKUP_ENCRYPTION_KEY"):
        app_config.validate_startup_config()

    # Malformed in production -> fail closed
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", "not_a_valid_key")
    with pytest.raises(RuntimeError):
        app_config.validate_startup_config()

    # Valid in production -> succeeds & preserves key_id
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", _BACKUP_KEY)
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY_ID", "k_prod_2")
    summary = app_config.validate_startup_config()
    assert summary["env"] == "production"
    assert app_config.get_backup_encryption_settings()["key_id"] == "k_prod_2"

    # Development without backup key -> allowed
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.delenv("BACKUP_ENCRYPTION_KEY", raising=False)
    dev_summary = app_config.validate_startup_config()
    assert dev_summary["env"] == "development"
