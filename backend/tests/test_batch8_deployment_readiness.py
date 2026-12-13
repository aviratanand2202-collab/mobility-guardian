"""
Batch 8 Regression Tests — Deployment Readiness, Configuration Fail-Closed Checks,
SQLite PRAGMAs, Health/Readiness Diagnostics & Clean WebSocket Shutdown.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import sys

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _BACKEND_DIR.parent
for p in (str(_BACKEND_DIR), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from starlette.websockets import WebSocketDisconnect

from app import config as app_config
from app import db as app_db
from app import main as app_main
from app.services.telemetry_monitor import telemetry_silence_monitor
from app.websocket import risk_stream


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(app_db.init_db())
    yield
    asyncio.run(app_db.dispose_engine())


def test_b8_startup_config_fail_closed_and_redacts_secrets(monkeypatch, caplog):
    """
    Production configuration must fail closed on weak/missing JWT_SECRET or wildcard CORS/WS origins,
    resolve conflicting env vars fail-closed to 'production', and never log secret values.
    """
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("MOBILITY_ENV", raising=False)
    monkeypatch.setenv("JWT_SECRET", "too-short")
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        app_config.validate_startup_config()

    secret_val = "b8_super_secret_jwt_signing_key_at_least_32_bytes!"
    monkeypatch.setenv("JWT_SECRET", secret_val)
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "*")
    with pytest.raises(RuntimeError, match="Wildcard"):
        app_config.validate_startup_config()

    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("WS_ALLOWED_ORIGINS", "*")
    with pytest.raises(RuntimeError, match="Wildcard"):
        app_config.validate_startup_config()

    # Conflicting APP_ENV vs MOBILITY_ENV fails closed to production
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("MOBILITY_ENV", "production")
    monkeypatch.setenv("WS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
    with caplog.at_level(logging.INFO):
        summary = app_config.validate_startup_config()

    assert summary["env"] == "production"
    assert summary["auth_required"] is True
    assert summary["https_enforced"] is True
    assert summary["cookie_secure"] is True
    assert summary["dev_simulation_enabled"] is False
    assert secret_val not in str(summary)
    assert secret_val not in caplog.text


def test_b8_sqlite_pragmas_and_idempotent_migrations(tmp_path):
    """Verify file-backed SQLite applies WAL, busy_timeout >= 5000, foreign_keys=ON, and init_db repeats safely."""
    from sqlalchemy import event
    from sqlalchemy.ext.asyncio import create_async_engine

    db_file = tmp_path / "b8_pragmas.db"
    test_engine = create_async_engine(f"sqlite+aiosqlite:///{db_file}", echo=False)
    event.listen(test_engine.sync_engine, "connect", app_db._configure_sqlite_connection)

    async def _check():
        try:
            async with test_engine.begin() as conn:
                await conn.run_sync(app_db.Base.metadata.create_all)
                await conn.run_sync(app_db.Base.metadata.create_all)
                fk = (await conn.execute(text("PRAGMA foreign_keys"))).scalar_one()
                bt = (await conn.execute(text("PRAGMA busy_timeout"))).scalar_one()
                jm = (await conn.execute(text("PRAGMA journal_mode"))).scalar_one()
                assert int(fk) == 1
                assert int(bt) >= 5000
                assert str(jm).lower() == "wal"
        finally:
            await test_engine.dispose()

    asyncio.run(_check())
    asyncio.run(app_db.init_db())


def test_b8_health_and_ready_endpoints_reflect_runtime_state(monkeypatch):
    """
    /health returns lightweight 200 ok; /ready verifies DB connectivity and TelemetrySilenceMonitor
    health without exposing secrets or PHI, returning 503 when dependencies degrade.
    """
    with TestClient(app_main.app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json() == {"status": "ok"}

        r = client.get("/ready")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ready"
        assert body["deployment_mode"] == "single_process_sqlite"
        assert body["checks"]["database"] == "ok"
        assert body["checks"]["telemetry_monitor"]["running"] is True
        assert body["checks"]["telemetry_monitor"]["healthy"] is True

        # Stopping monitor degrades readiness cleanly (503) while /health stays 200
        client.portal.call(telemetry_silence_monitor.stop)
        r_deg = client.get("/ready")
        assert r_deg.status_code == 503
        assert r_deg.json()["status"] == "degraded"
        assert r_deg.json()["checks"]["telemetry_monitor"]["running"] is False

    # Restarting lifespan restores monitor & /ready returns 200; DB failure degrades cleanly (503)
    with TestClient(app_main.app) as client:
        assert client.get("/ready").status_code == 200

        async def _db_down():
            return False

        monkeypatch.setattr(app_main, "check_db_health", _db_down)
        r_db_down = client.get("/ready")
        assert r_db_down.status_code == 503
        assert r_db_down.json()["checks"]["database"] == "error"


def test_b8_shutdown_closes_active_websockets_cleanly():
    """Verify server shutdown closes active WebSocket streams with code 1001 and empties registries."""
    uid = "b8_ws_shutdown"
    with TestClient(app_main.app) as client:
        assert (
            client.post(
                "/api/consent/record",
                json={
                    "user_id": uid,
                    "guardian_consent": {
                        "granted": True,
                        "granted_at": "2026-10-20T08:00:00Z",
                        "guardian_id": "guardian_b8",
                    },
                    "end_user_consent_applicable": False,
                    "data_retention_ack": True,
                },
            ).status_code
            == 200
        )

        with client.websocket_connect(f"/ws/risk/{uid}") as ws_risk, client.websocket_connect(
            f"/ws/alerts/{uid}"
        ) as ws_alerts:
            assert uid in risk_stream._risk_connections
            assert uid in risk_stream._alert_connections
            asyncio.run(risk_stream.close_all_connections(code=1001, reason="Server shutting down"))
            with pytest.raises(WebSocketDisconnect) as ex_r:
                ws_risk.receive_text()
            assert ex_r.value.code == 1001
            with pytest.raises(WebSocketDisconnect) as ex_a:
                ws_alerts.receive_text()
            assert ex_a.value.code == 1001

    assert risk_stream._risk_connections == {}
    assert risk_stream._alert_connections == {}
    assert risk_stream._ws_socket_actors == {}


def test_b8_requirements_include_auth_runtime_dependencies():
    """backend/requirements.txt must include PyJWT, argon2-cffi, and cryptography."""
    req_text = (_REPO_ROOT / "backend" / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "pyjwt" in req_text
    assert "argon2-cffi" in req_text
    assert "cryptography" in req_text
    assert "fastapi" in req_text
    assert "sqlalchemy" in req_text
