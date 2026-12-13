"""
Phase 4 Production Deployment Readiness Tests.

Covers:
1. Fail-closed startup validation for TRUSTED_PROXY_IPS wildcard and non-SQLite DATABASE_URL.
2. /health and /ready sanitization (no PII, tokens, or secrets; 503 when degraded).
3. Isolated WAL-safe AES-256-GCM encrypted backup + restore verification drill.
4. Structural verification of Nginx reverse-proxy template and security header parity.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
import secrets
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient

import app.config as app_config
from app.main import app
from app.services.sqlite_backup import create_sqlite_backup, validate_restore_drill

_JWT_SECRET = "phase4_prod_readiness_jwt_secret_minimum_32_bytes"
_BACKUP_KEY = secrets.token_hex(32)


def test_p4_startup_validation_trusted_proxy_and_sqlite_url(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", _JWT_SECRET)
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", _BACKUP_KEY)
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("WS_ALLOWED_ORIGINS", "https://care.example.org")

    monkeypatch.setenv("TRUSTED_PROXY_IPS", "*")
    with pytest.raises(RuntimeError, match="TRUSTED_PROXY_IPS"):
        app_config.validate_startup_config()

    monkeypatch.setenv("TRUSTED_PROXY_IPS", "127.0.0.1,::1")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://user:pass@localhost/db")
    with pytest.raises(RuntimeError, match="SQLite"):
        app_config.validate_startup_config()

    monkeypatch.delenv("DATABASE_URL", raising=False)
    summary = app_config.validate_startup_config()
    assert summary["trusted_proxy_count"] == 2
    assert _JWT_SECRET not in str(summary)
    assert _BACKUP_KEY not in str(summary)


def test_p4_health_and_ready_endpoints(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", _JWT_SECRET)
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", _BACKUP_KEY)
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("WS_ALLOWED_ORIGINS", "https://care.example.org")

    with TestClient(app, base_url="https://care.example.org") as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json() == {"status": "ok"}

        r = client.get("/ready")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ready"
        assert body["deployment_mode"] == "single_process_sqlite"
        assert body["checks"]["database"] == "ok"
        assert body["checks"]["telemetry_monitor"]["healthy"] is True
        assert _JWT_SECRET not in r.text
        assert _BACKUP_KEY not in r.text


def test_p4_isolated_encrypted_backup_and_restore_drill(tmp_path, monkeypatch):
    from sqlalchemy.ext.asyncio import create_async_engine
    from app.db import apply_schema_and_migrations

    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", _JWT_SECRET)
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", _BACKUP_KEY)
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY_ID", "k_p4")

    src_db = tmp_path / "isolated_p4.db"

    async def _init_src():
        eng = create_async_engine(f"sqlite+aiosqlite:///{src_db}")
        await apply_schema_and_migrations(eng)
        await eng.dispose()

    asyncio.run(_init_src())

    bak_path = tmp_path / "isolated_p4.mgbak"
    b_res = create_sqlite_backup(src_db, bak_path, verify_integrity=True)
    assert b_res["encrypted"] is True
    assert bak_path.exists()

    # Production plaintext backup must be refused
    with pytest.raises(RuntimeError):
        create_sqlite_backup(src_db, tmp_path / "plain.db", allow_plaintext=True)

    r_res = asyncio.run(validate_restore_drill(bak_path, verify_startup_schema=True))
    assert r_res["drill_status"] == "passed"
    assert r_res["integrity_ok"] is True
    assert r_res["foreign_key_ok"] is True
    assert r_res["live_db_untouched"] is True


def test_p4_nginx_template_security_directives():
    tpl = (_REPO_ROOT / "deploy" / "nginx" / "mobility-guardian.conf.template").read_text(encoding="utf-8")
    for required in (
        "listen 443 ssl;",
        "http2 on;",
        "return 301 https://$host$request_uri;",
        "Strict-Transport-Security",
        "X-Content-Type-Options",
        "X-Frame-Options",
        "Referrer-Policy",
        "Content-Security-Policy",
        "proxy_set_header X-Forwarded-Proto $scheme;",
        "proxy_set_header Upgrade $http_upgrade;",
        "location ^~ /api/",
        "location ^~ /ws/",
        "try_files $uri $uri/ /index.html;",
        "location ~* \\.(db|db-wal|db-shm|sqlite|sqlite3|mgbak|log|parquet|pkl|joblib|onnx|env|bak)$",
    ):
        assert required in tpl, f"Missing Nginx directive: {required}"
