"""
Batch 13 Hardened Operational Readiness Tests:
1. Authenticated AES-256-GCM WAL backups & isolated restore drills (tamper, wrong-key,
   interrupted-write, permissions, key rotation, production plaintext refusal).
2. Strict patient erasure security (patient self or X-Admin-Erasure-Token only; primary_guardian
   denied 403), transaction rollback safety, concurrency serialization, and unrelated preservation.
3. Retention UTC expiry boundaries, invalid TTL fail-closed config, pending-alert preservation,
   transaction rollback safety, and patient isolation.
4. Webhook reliability: bounded concurrency & pending queue, duplicate storm suppression,
   bounded retry/backoff on transient errors (vs no-retry on 4xx), and cancel-safe shutdown.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from functools import partial
import json
import os
from pathlib import Path
import sqlite3
import stat
import sys

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, event, select
from sqlalchemy.ext.asyncio import create_async_engine
from starlette.websockets import WebSocketDisconnect

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app import config as app_config
from app import db as app_db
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
from app.services import data_lifecycle as dl_mod
from app.services.auth_service import AuthenticatedActor, get_current_actor, hash_opaque_token, hash_password
from app.services.data_lifecycle import describe_retention_status, erase_patient_data, run_retention_sweep
from app.services.external_monitoring import ExternalMonitoringNotifier, external_notifier
from app.services.inference_service import get_inference_engine
from app.services.sqlite_backup import ENCRYPTED_MAGIC, create_sqlite_backup, validate_restore_drill
from app.services.telemetry_monitor import TelemetrySilenceMonitor, check_telemetry_silence_once
from app.state_machines.behavioral_escalation import get_or_create_behavioral_state, reset_behavioral_state


_TEST_PATIENTS = ["pat_b13_erase", "pat_b13_keep", "pat_b13_ret", "pat_b13_mon", "pat_b13_conc"]
_TEST_CAREGIVERS = ["cg_b13_prim", "cg_b13_sec"]
_TEST_CELL = "8928308280b13ff"
_KEY_1_HEX = "0123456789abcdef" * 4
_KEY_2_HEX = "fedcba9876543210" * 4


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean():
    async def _wipe():
        async with async_session() as session:
            for model, col in (
                (RiskScoreHistoryRow, RiskScoreHistoryRow.user_id),
                (WearableReadingRow, WearableReadingRow.user_id),
                (AlertRecordRow, AlertRecordRow.user_id),
                (GeofenceStateRow, GeofenceStateRow.user_id),
                (SafeZoneRow, SafeZoneRow.user_id),
                (LoopStateRow, LoopStateRow.user_id),
                (PDRStateRow, PDRStateRow.user_id),
                (GroupSeparationStateRow, GroupSeparationStateRow.patient_id),
                (CompanionSessionRow, CompanionSessionRow.patient_id),
                (PatientDeviceRow, PatientDeviceRow.patient_id),
                (CaregiverPatientLinkRow, CaregiverPatientLinkRow.patient_id),
                (ConsentRecordRow, ConsentRecordRow.user_id),
                (RefreshSessionRow, RefreshSessionRow.user_id),
                (WsTicketRow, WsTicketRow.target_patient_id),
            ):
                await session.execute(delete(model).where(col.in_(_TEST_PATIENTS)))
            await session.execute(delete(UserRow).where(UserRow.user_id.in_(_TEST_PATIENTS + _TEST_CAREGIVERS)))
            await session.execute(delete(CellDismissalStateRow).where(CellDismissalStateRow.grid_cell_id == _TEST_CELL))
            await session.commit()

    asyncio.run(_wipe())
    external_notifier.set_transport(None)
    external_notifier.configure_bounds(
        max_concurrent=4,
        max_pending=64,
        max_retries=2,
        backoff_base_sec=0.05,
        dedupe_window_sec=0.0,
    )
    external_notifier.reset_metrics()
    app.dependency_overrides.clear()
    yield
    asyncio.run(_wipe())
    external_notifier.set_transport(None)
    external_notifier.configure_bounds(
        max_concurrent=4,
        max_pending=64,
        max_retries=2,
        backoff_base_sec=0.2,
        dedupe_window_sec=30.0,
    )
    external_notifier.reset_metrics()
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------------
# 1. Authenticated Encrypted SQLite Backup & Isolated Restore Drill
# ---------------------------------------------------------------------------

def test_b13_encrypted_wal_backup_tamper_wrong_key_rotation_and_restore(tmp_path, monkeypatch):
    live_db = tmp_path / "live_stage.db"
    backup_k1 = tmp_path / "backups" / "snap_k1.mgbak"
    backup_k2 = tmp_path / "backups" / "snap_k2.mgbak"
    monkeypatch.setenv("DATABASE_PATH", str(live_db))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{live_db}")
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.delenv("BACKUP_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("BACKUP_ENCRYPTION_PREVIOUS_KEYS", raising=False)

    iso_engine = create_async_engine(f"sqlite+aiosqlite:///{live_db}", echo=False)
    event.listen(iso_engine.sync_engine, "connect", app_db._configure_sqlite_connection)

    async def _seed_live():
        await app_db.apply_schema_and_migrations(iso_engine)
        async with iso_engine.begin() as conn:
            await conn.execute(
                ConsentRecordRow.__table__.insert().values(
                    user_id="pat_snap_1",
                    guardian_granted=True,
                    guardian_granted_at=datetime.now(timezone.utc),
                    guardian_id="cg_snap",
                    end_user_consent_applicable=False,
                    data_retention_ack=True,
                    safe_zones_managed=False,
                )
            )

    asyncio.run(_seed_live())
    asyncio.run(iso_engine.dispose())

    # Production MUST fail closed if BACKUP_ENCRYPTION_KEY missing or plaintext requested
    with pytest.raises(RuntimeError, match="BACKUP_ENCRYPTION_KEY"):
        create_sqlite_backup(live_db, backup_k1)
    with pytest.raises(RuntimeError, match="forbidden in production"):
        create_sqlite_backup(live_db, tmp_path / "plain.db", allow_plaintext=True)
    assert not (tmp_path / "plain.db").exists()

    # Non-production ALSO refuses silent plaintext without explicit allow_plaintext=True
    monkeypatch.setenv("APP_ENV", "test")
    with pytest.raises(RuntimeError, match="allow_plaintext=False"):
        create_sqlite_backup(live_db, backup_k1)

    # Restore production mode & verify chmod 0o600 invocation while creating WAL-consistent encrypted backup
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", _KEY_1_HEX)
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY_ID", "k1")

    chmod_calls: list[tuple[Path, int]] = []
    real_chmod = os.chmod

    def _spy_chmod(p, mode):
        chmod_calls.append((Path(p), mode))
        return real_chmod(p, mode)

    monkeypatch.setattr("app.services.sqlite_backup.os.chmod", _spy_chmod)

    writer_conn = sqlite3.connect(str(live_db), timeout=5.0)
    try:
        writer_conn.execute("PRAGMA journal_mode = WAL")
        writer_conn.execute("PRAGMA foreign_keys = ON")
        writer_conn.execute(
            "INSERT INTO pdr_states (user_id, tier) VALUES (?, ?)",
            ("pat_snap_1", "INDOOR_PACING"),
        )
        writer_conn.commit()

        with pytest.raises(ValueError, match="live source database"):
            create_sqlite_backup(live_db, live_db)
        with pytest.raises(ValueError, match="WAL/SHM"):
            create_sqlite_backup(live_db, live_db.with_name(f"{live_db.name}-wal"))

        bkp_meta = create_sqlite_backup(live_db, backup_k1, verify_integrity=True)
        assert bkp_meta["encrypted"] is True
        assert bkp_meta["alg"] == "AES-256-GCM"
        assert bkp_meta["key_id"] == "k1"
        assert bkp_meta["inspection"]["integrity_ok"] is True
        assert any(p == backup_k1 and m == 0o600 for p, m in chmod_calls)
        if os.name != "nt":
            assert stat.S_IMODE(backup_k1.stat().st_mode) == 0o600

        # Ensure ciphertext envelope starts with MGSQLBK1 (not SQLite magic) and never exposes key
        raw_enc = backup_k1.read_bytes()
        assert raw_enc.startswith(ENCRYPTED_MAGIC)
        assert b"SQLite format 3" not in raw_enc
        assert _KEY_1_HEX not in json.dumps(bkp_meta)

        # Write post-backup row to live DB -> verify WAL snapshot isolation during restore drill
        writer_conn.execute(
            "INSERT INTO pdr_states (user_id, tier) VALUES (?, ?)",
            ("pat_post_backup", "ACTIVE_OUTDOOR"),
        )
        writer_conn.commit()
    finally:
        writer_conn.close()

    live_before = live_db.read_bytes()

    # Valid encrypted isolated restore drill
    drill = asyncio.run(validate_restore_drill(backup_k1, verify_startup_schema=True))
    assert drill["drill_status"] == "passed"
    assert drill["crypto"]["encrypted"] is True
    assert drill["crypto"]["verified_with_key_id"] == "k1"
    assert drill["live_db_untouched"] is True
    assert drill["integrity_ok"] is True
    assert drill["foreign_key_ok"] is True
    assert drill["startup_checks"]["select_1_ok"] is True
    assert drill["startup_checks"]["foreign_keys_on"] is True
    assert drill["startup_checks"]["journal_mode"] == "wal"
    assert drill["startup_checks"]["table_row_counts"]["consent_records"] == 1
    assert drill["startup_checks"]["table_row_counts"]["pdr_states"] == 1
    assert live_db.read_bytes() == live_before

    # Wrong key fails authentication
    with pytest.raises(RuntimeError, match="authentication failed"):
        asyncio.run(validate_restore_drill(backup_k1, encryption_key=_KEY_2_HEX))

    # Tampered ciphertext fails AES-GCM authentication
    tampered_ct = tmp_path / "tampered_ct.mgbak"
    ct_bytes = bytearray(backup_k1.read_bytes())
    ct_bytes[-5] ^= 0xFF
    tampered_ct.write_bytes(bytes(ct_bytes))
    with pytest.raises(RuntimeError, match="authentication failed"):
        asyncio.run(validate_restore_drill(tampered_ct))

    # Tampered header metadata (AAD) also fails AES-GCM authentication
    tampered_hdr = tmp_path / "tampered_hdr.mgbak"
    hdr_mod = backup_k1.read_bytes().replace(b'"key_id":"k1"', b'"key_id":"k9"')
    tampered_hdr.write_bytes(hdr_mod)
    with pytest.raises(RuntimeError, match="authentication failed"):
        asyncio.run(validate_restore_drill(tampered_hdr))

    # Key rotation: rotate to k2 with base64-padded k1 (`=...`) in BACKUP_ENCRYPTION_PREVIOUS_KEYS -> restores BOTH k1 & k2
    import base64

    key1_b64 = base64.b64encode(bytes.fromhex(_KEY_1_HEX)).decode("ascii")
    assert key1_b64.endswith("=")
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", _KEY_2_HEX)
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY_ID", "k2")
    monkeypatch.setenv("BACKUP_ENCRYPTION_PREVIOUS_KEYS", f"k1:{key1_b64}")
    create_sqlite_backup(live_db, backup_k2, verify_integrity=True)
    assert asyncio.run(validate_restore_drill(backup_k1))["crypto"]["verified_with_key_id"] == "k1"
    assert asyncio.run(validate_restore_drill(backup_k2))["crypto"]["verified_with_key_id"] == "k2"

    # Interrupted write leaves no corrupt target archive and cleans up temp staging files
    monkeypatch.setattr("app.services.sqlite_backup.os.replace", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")))
    interrupted_dst = tmp_path / "backups" / "interrupted.mgbak"
    with pytest.raises(OSError, match="disk full"):
        create_sqlite_backup(live_db, interrupted_dst)
    assert not interrupted_dst.exists()
    assert not list((tmp_path / "backups").glob("*.tmp"))


# ---------------------------------------------------------------------------
# 2. Retention Boundaries, Invalid Config, Rollback & Patient Isolation
# ---------------------------------------------------------------------------

def test_b13_retention_utc_boundaries_invalid_config_and_rollback(monkeypatch):
    # Invalid TTL & boolean configs fail closed in all envs (never silently ignored)
    monkeypatch.setenv("APP_ENV", "test")
    for bad_days in ("0", "-5", "abc"):
        monkeypatch.setenv("RETENTION_TELEMETRY_DAYS", bad_days)
        with pytest.raises(RuntimeError, match="RETENTION_TELEMETRY_DAYS"):
            app_config.get_retention_policy()
    monkeypatch.delenv("RETENTION_TELEMETRY_DAYS", raising=False)

    monkeypatch.setenv("RETENTION_PURGE_ENABLED", "maybe")
    with pytest.raises(RuntimeError, match="RETENTION_PURGE_ENABLED"):
        app_config.get_retention_policy()
    monkeypatch.delenv("RETENTION_PURGE_ENABLED", raising=False)

    # UTC expiry boundaries: normalize non-UTC (+05:30) sweep reference cleanly
    tz_plus_530 = timezone(timedelta(hours=5, minutes=30))
    now_utc = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
    now_local = now_utc.astimezone(tz_plus_530)
    cutoff_30d = now_utc - timedelta(days=30)

    async def _seed():
        async with async_session() as session:
            # Auth boundary: == now_utc (expired), +1s (preserved)
            session.add_all([
                WsTicketRow(
                    ticket_hash=hash_opaque_token("b13_exact_exp"),
                    actor_id="cg_b13_prim",
                    actor_role="caregiver",
                    target_patient_id="pat_b13_ret",
                    stream="alerts",
                    token_version=1,
                    expires_at=now_utc,
                    created_at=now_utc - timedelta(minutes=1),
                ),
                WsTicketRow(
                    ticket_hash=hash_opaque_token("b13_future_1s"),
                    actor_id="cg_b13_prim",
                    actor_role="caregiver",
                    target_patient_id="pat_b13_ret",
                    stream="alerts",
                    token_version=1,
                    expires_at=now_utc + timedelta(seconds=1),
                    created_at=now_utc,
                ),
                RefreshSessionRow(
                    session_id="rf_exact_exp",
                    user_id="pat_b13_ret",
                    token_hash=hash_opaque_token("b13_rf_exact"),
                    expires_at=now_utc,
                    created_at=now_utc - timedelta(days=7),
                ),
                RefreshSessionRow(
                    session_id="rf_future_1s",
                    user_id="pat_b13_ret",
                    token_hash=hash_opaque_token("b13_rf_fut"),
                    expires_at=now_utc + timedelta(seconds=1),
                    created_at=now_utc,
                ),
                # Telemetry boundary: 1ms older purged, == cutoff preserved
                RiskScoreHistoryRow(
                    user_id="pat_b13_ret",
                    timestamp=cutoff_30d - timedelta(seconds=1),
                    risk_tier="LOW",
                    risk_score=10.0,
                    polling_tier=1,
                    grid_cell_id=_TEST_CELL,
                    raw_output_json="{}",
                ),
                RiskScoreHistoryRow(
                    user_id="pat_b13_ret",
                    timestamp=cutoff_30d,
                    risk_tier="LOW",
                    risk_score=20.0,
                    polling_tier=1,
                    grid_cell_id=_TEST_CELL,
                    raw_output_json="{}",
                ),
                WearableReadingRow(
                    user_id="pat_b13_ret",
                    timestamp=cutoff_30d - timedelta(seconds=1),
                    heart_rate_bpm=70,
                    wear_state="ON_WRIST",
                ),
                WearableReadingRow(
                    user_id="pat_b13_ret",
                    timestamp=cutoff_30d,
                    heart_rate_bpm=71,
                    wear_state="ON_WRIST",
                ),
                # Alerts: old PENDING preserved; old DISMISSED_SAFE purged; boundary DISMISSED_SAFE preserved
                AlertRecordRow(
                    alert_id="al_b13_old_pending",
                    user_id="pat_b13_ret",
                    grid_cell_id=_TEST_CELL,
                    timestamp=cutoff_30d - timedelta(days=5),
                    alert_tier=2,
                    status="PENDING",
                    zone_id="telemetry_silence",
                ),
                AlertRecordRow(
                    alert_id="al_b13_old_dismissed",
                    user_id="pat_b13_ret",
                    grid_cell_id=_TEST_CELL,
                    timestamp=cutoff_30d - timedelta(seconds=1),
                    alert_tier=2,
                    status="DISMISSED_SAFE",
                ),
                AlertRecordRow(
                    alert_id="al_b13_edge_dismissed",
                    user_id="pat_b13_ret",
                    grid_cell_id=_TEST_CELL,
                    timestamp=cutoff_30d,
                    alert_tier=2,
                    status="DISMISSED_SAFE",
                ),
            ])
            await session.commit()

    asyncio.run(_seed())

    # 1. Default fail-closed disabled -> 0 deletions & decision gaps documented
    status_info = describe_retention_status()
    assert status_info["policy"]["purge_enabled"] is False
    assert status_info["policy"]["telemetry_days"] is None
    assert len(status_info["decision_gaps"]) == 3
    assert asyncio.run(run_retention_sweep(now=now_local))["status"] == "disabled"

    # 2. Transaction rollback safety: error mid-sweep leaves ALL rows untouched
    monkeypatch.setenv("RETENTION_PURGE_ENABLED", "true")
    monkeypatch.setenv("RETENTION_TELEMETRY_DAYS", "30")
    monkeypatch.setenv("RETENTION_ALERTS_DAYS", "30")

    orig_async_session = dl_mod.async_session

    class _FailingMidSweepSession:
        def __init__(self) -> None:
            self._inner = orig_async_session()
            self._calls = 0

        async def __aenter__(self):
            self._sess = await self._inner.__aenter__()
            orig_exec = self._sess.execute

            async def _exec(stmt, *args, **kwargs):
                self._calls += 1
                if self._calls == 4:
                    raise RuntimeError("Simulated SQL failure mid-retention sweep")
                return await orig_exec(stmt, *args, **kwargs)

            self._sess.execute = _exec
            return self._sess

        async def __aexit__(self, exc_type, exc, tb):
            return await self._inner.__aexit__(exc_type, exc, tb)

    monkeypatch.setattr(dl_mod, "async_session", _FailingMidSweepSession)
    with pytest.raises(RuntimeError, match="Simulated SQL failure"):
        asyncio.run(run_retention_sweep(now=now_local))
    monkeypatch.setattr(dl_mod, "async_session", orig_async_session)

    # Confirm ws_tickets from earlier step inside aborted txn rolled back cleanly
    async def _count_pre_commit():
        async with async_session() as s:
            return len((await s.execute(select(WsTicketRow).where(WsTicketRow.target_patient_id == "pat_b13_ret"))).scalars().all())

    assert asyncio.run(_count_pre_commit()) == 2

    # 3. Clean sweep respects exact UTC boundaries and PENDING alert preservation
    res = asyncio.run(run_retention_sweep(now=now_local))
    assert res["status"] == "completed"

    async def _check_post():
        async with async_session() as s:
            t = (await s.execute(select(WsTicketRow.ticket_hash).where(WsTicketRow.target_patient_id == "pat_b13_ret"))).scalars().all()
            rf = (await s.execute(select(RefreshSessionRow.session_id).where(RefreshSessionRow.user_id == "pat_b13_ret"))).scalars().all()
            rh = (await s.execute(select(RiskScoreHistoryRow.risk_score).where(RiskScoreHistoryRow.user_id == "pat_b13_ret"))).scalars().all()
            wr = (await s.execute(select(WearableReadingRow.heart_rate_bpm).where(WearableReadingRow.user_id == "pat_b13_ret"))).scalars().all()
            al = (await s.execute(select(AlertRecordRow.alert_id).where(AlertRecordRow.user_id == "pat_b13_ret"))).scalars().all()
            return t, rf, rh, wr, sorted(al)

    t, rf, rh, wr, al = asyncio.run(_check_post())
    assert t == [hash_opaque_token("b13_future_1s")]
    assert rf == ["rf_future_1s"]
    assert rh == [20.0]
    assert wr == [71]
    assert al == ["al_b13_edge_dismissed", "al_b13_old_pending"]


# ---------------------------------------------------------------------------
# 3. Erasure Security, Authorization, Transaction Rollback & Concurrency
# ---------------------------------------------------------------------------

def test_b13_erasure_strict_auth_rollback_and_concurrency(monkeypatch):
    now = datetime.now(timezone.utc)
    pw_hash = hash_password("B13StrongPass!")
    admin_secret = "b13_admin_erasure_secret_token_at_least_32_bytes!"
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("ERASURE_ADMIN_TOKEN", admin_secret)

    async def _seed_two_patients():
        async with async_session() as session:
            session.add_all([
                UserRow(user_id="pat_b13_erase", email="erase@example.org", password_hash=pw_hash, role="patient", is_active=True, token_version=1, created_at=now),
                UserRow(user_id="pat_b13_keep", email="keep@example.org", password_hash=pw_hash, role="patient", is_active=True, token_version=1, created_at=now),
                UserRow(user_id="cg_b13_prim", email="prim13@example.org", password_hash=pw_hash, role="caregiver", is_active=True, token_version=1, created_at=now),
                UserRow(user_id="cg_b13_sec", email="sec13@example.org", password_hash=pw_hash, role="caregiver", is_active=True, token_version=1, created_at=now),
                CaregiverPatientLinkRow(caregiver_id="cg_b13_prim", patient_id="pat_b13_erase", access_level="primary_guardian", status="ACTIVE"),
                CaregiverPatientLinkRow(caregiver_id="cg_b13_sec", patient_id="pat_b13_erase", access_level="secondary_caregiver", status="ACTIVE"),
                CaregiverPatientLinkRow(caregiver_id="cg_b13_prim", patient_id="pat_b13_keep", access_level="primary_guardian", status="ACTIVE"),
                PatientDeviceRow(device_id="dev_e", patient_id="pat_b13_erase", device_name="S1", token_hash=hash_opaque_token("mgd_e"), status="ACTIVE"),
                PatientDeviceRow(device_id="dev_k", patient_id="pat_b13_keep", device_name="S2", token_hash=hash_opaque_token("mgd_k"), status="ACTIVE"),
                SafeZoneRow(zone_id="sz_e", user_id="pat_b13_erase", name="Home E", geometry_type="circle", center_lat=37.77, center_lng=-122.41, radius_m=150.0, is_enabled=True),
                SafeZoneRow(zone_id="sz_k", user_id="pat_b13_keep", name="Home K", geometry_type="circle", center_lat=37.78, center_lng=-122.42, radius_m=150.0, is_enabled=True),
                GeofenceStateRow(user_id="pat_b13_erase", zone_id="sz_e", state="INSIDE"),
                GeofenceStateRow(user_id="pat_b13_keep", zone_id="sz_k", state="INSIDE"),
                LoopStateRow(user_id="pat_b13_erase", is_looping=True, active_alert_id="al_e"),
                PDRStateRow(user_id="pat_b13_erase", tier="INDOOR_PACING"),
                GroupSeparationStateRow(patient_id="pat_b13_erase", status="WITH_COMPANION"),
                RiskScoreHistoryRow(user_id="pat_b13_erase", timestamp=now, risk_tier="LOW", risk_score=10.0, polling_tier=1, grid_cell_id=_TEST_CELL, raw_output_json=json.dumps({"location": {"lat": 37.77, "lng": -122.41}})),
                RiskScoreHistoryRow(user_id="pat_b13_keep", timestamp=now, risk_tier="LOW", risk_score=10.0, polling_tier=1, grid_cell_id=_TEST_CELL, raw_output_json=json.dumps({"location": {"lat": 37.78, "lng": -122.42}})),
                WearableReadingRow(user_id="pat_b13_erase", timestamp=now, heart_rate_bpm=78, wear_state="ON_WRIST"),
                WearableReadingRow(user_id="pat_b13_keep", timestamp=now, heart_rate_bpm=68, wear_state="ON_WRIST"),
                AlertRecordRow(alert_id="al_e", user_id="pat_b13_erase", grid_cell_id=_TEST_CELL, timestamp=now, alert_tier=2, status="PENDING", zone_id="telemetry_silence"),
                AlertRecordRow(alert_id="al_k", user_id="pat_b13_keep", grid_cell_id=_TEST_CELL, timestamp=now, alert_tier=2, status="PENDING"),
                CompanionSessionRow(session_id="cs_e", patient_id="pat_b13_erase", caregiver_id="cg_b13_prim", invite_token="tok_e", status="ACTIVE", created_at=now, expires_at=now + timedelta(hours=1), consent_granted=True),
                CompanionSessionRow(session_id="cs_k", patient_id="pat_b13_keep", caregiver_id="cg_b13_prim", invite_token="tok_k", status="ACTIVE", created_at=now, expires_at=now + timedelta(hours=1), consent_granted=True, companion_user_id="pat_b13_erase", last_companion_lat=37.77, last_companion_lng=-122.41, last_companion_timestamp=now),
                RefreshSessionRow(session_id="rf_e", user_id="pat_b13_erase", token_hash=hash_opaque_token("r_e"), expires_at=now + timedelta(days=1), created_at=now),
                WsTicketRow(ticket_hash=hash_opaque_token("w_e"), actor_id="cg_b13_prim", actor_role="caregiver", target_patient_id="pat_b13_erase", stream="alerts", token_version=1, expires_at=now + timedelta(seconds=30), created_at=now),
                CellDismissalStateRow(grid_cell_id=_TEST_CELL, dismissal_timestamps="[]"),
            ])
            await session.commit()

    asyncio.run(_seed_two_patients())

    eng = get_inference_engine()
    eng.point_buffers["pat_b13_erase"] = [{"lat": 37.77, "lng": -122.41, "timestamp": now.isoformat()}]
    eng.set_user_safe_area("pat_b13_erase", {"type": "circle", "center": [37.77, -122.41], "radius_m": 150.0})
    get_or_create_behavioral_state("pat_b13_erase").is_escalated = True

    with TestClient(app) as client:
        # 1. Consent granted & revoked via primary guardian
        app.dependency_overrides[get_current_actor] = lambda: AuthenticatedActor(user_id="cg_b13_prim", role="caregiver")
        assert client.post(
            "/api/consent/record",
            json={
                "user_id": "pat_b13_erase",
                "guardian_consent": {"granted": True, "granted_at": now.isoformat(), "guardian_id": "cg_b13_prim"},
                "end_user_consent_applicable": False,
                "data_retention_ack": True,
            },
        ).status_code == 200
        assert client.post(
            "/api/consent/record",
            json={
                "user_id": "pat_b13_keep",
                "guardian_consent": {"granted": True, "granted_at": now.isoformat(), "guardian_id": "cg_b13_prim"},
                "end_user_consent_applicable": False,
                "data_retention_ack": True,
            },
        ).status_code == 200

        # Primary guardian (even with manage_consent!) MUST be rejected (403) from permanent erasure!
        assert client.delete("/api/consent/pat_b13_erase/data").status_code == 403
        # Secondary caregiver, technical user, other patient, legacy_dev, and wrong admin token ALL get 403!
        app.dependency_overrides[get_current_actor] = lambda: AuthenticatedActor(user_id="cg_b13_sec", role="caregiver")
        assert client.delete("/api/consent/pat_b13_erase/data").status_code == 403
        app.dependency_overrides[get_current_actor] = lambda: AuthenticatedActor(user_id="tech_1", role="technical")
        assert client.delete("/api/consent/pat_b13_erase/data").status_code == 403
        app.dependency_overrides[get_current_actor] = lambda: AuthenticatedActor(user_id="pat_b13_keep", role="patient")
        assert client.delete("/api/consent/pat_b13_erase/data").status_code == 403
        app.dependency_overrides[get_current_actor] = lambda: AuthenticatedActor(user_id="__legacy_dev__", role="legacy_dev", is_legacy_dev=True)
        assert client.delete("/api/consent/pat_b13_erase/data").status_code == 403
        assert client.delete("/api/consent/pat_b13_erase/data", headers={"X-Admin-Erasure-Token": "wrong-token"}).status_code == 403

        # 2. Transaction rollback safety: failure mid-erasure leaves DB AND in-memory state intact!
        orig_sess = dl_mod.async_session

        class _FailingEraseSession:
            def __init__(self) -> None:
                self._inner = orig_sess()
                self._n = 0

            async def __aenter__(self):
                self._s = await self._inner.__aenter__()
                orig_exec = self._s.execute

                async def _exec(stmt, *args, **kwargs):
                    self._n += 1
                    if self._n == 5:
                        raise RuntimeError("Simulated mid-erasure DB crash")
                    return await orig_exec(stmt, *args, **kwargs)

                self._s.execute = _exec
                return self._s

            async def __aexit__(self, exc_type, exc, tb):
                return await self._inner.__aexit__(exc_type, exc, tb)

        monkeypatch.setattr(dl_mod, "async_session", _FailingEraseSession)
        with pytest.raises(RuntimeError, match="Simulated mid-erasure DB crash"):
            client.portal.call(partial(erase_patient_data, "pat_b13_erase", delete_user_account=True))
        monkeypatch.setattr(dl_mod, "async_session", orig_sess)

        # In-memory buffers and DB records preserved after rollback!
        assert "pat_b13_erase" in eng.point_buffers
        assert get_or_create_behavioral_state("pat_b13_erase").is_escalated is True

        async def _check_rollback_intact():
            async with async_session() as s:
                assert (await s.execute(select(RiskScoreHistoryRow).where(RiskScoreHistoryRow.user_id == "pat_b13_erase"))).scalar_one_or_none() is not None
                assert (await s.execute(select(AlertRecordRow).where(AlertRecordRow.user_id == "pat_b13_erase"))).scalar_one_or_none() is not None

        client.portal.call(_check_rollback_intact)

        # 3. Valid patient self-erasure succeeds (while closing open WS)
        app.dependency_overrides[get_current_actor] = lambda: AuthenticatedActor(user_id="pat_b13_erase", role="patient")
        with client.websocket_connect("/ws/alerts/pat_b13_erase") as ws_erased:
            erase_res = client.delete("/api/consent/pat_b13_erase/data", params={"delete_account": True})
            assert erase_res.status_code == 200
            assert erase_res.json()["status"] == "erased"
            with pytest.raises(WebSocketDisconnect) as wd:
                ws_erased.receive_text()
            assert wd.value.code == 1008

    # Confirm complete erasure + companion reference/coords detachment + unrelated preservation
    assert "pat_b13_erase" not in eng.point_buffers
    assert "pat_b13_erase" not in eng.user_safe_areas
    assert get_or_create_behavioral_state("pat_b13_erase").is_escalated is False
    reset_behavioral_state("pat_b13_erase")

    async def _verify_post_erase():
        async with async_session() as session:
            assert (await session.execute(select(ConsentRecordRow).where(ConsentRecordRow.user_id == "pat_b13_erase"))).scalar_one_or_none() is None
            assert (await session.execute(select(UserRow).where(UserRow.user_id == "pat_b13_erase"))).scalar_one_or_none() is None
            assert (await session.execute(select(RiskScoreHistoryRow).where(RiskScoreHistoryRow.user_id == "pat_b13_erase"))).scalar_one_or_none() is None
            assert (await session.execute(select(RiskScoreHistoryRow).where(RiskScoreHistoryRow.user_id == "pat_b13_keep"))).scalar_one_or_none() is not None
            comp_k = (await session.execute(select(CompanionSessionRow).where(CompanionSessionRow.session_id == "cs_k"))).scalar_one()
            assert comp_k.companion_user_id is None
            assert comp_k.last_companion_lat is None
            assert comp_k.last_companion_lng is None
            assert (await session.execute(select(CellDismissalStateRow).where(CellDismissalStateRow.grid_cell_id == _TEST_CELL))).scalar_one_or_none() is not None

    asyncio.run(_verify_post_erase())

    # 4. Explicit X-Admin-Erasure-Token works concurrently with telemetry & consent mutations
    app.dependency_overrides.clear()
    with TestClient(app) as client:
        assert client.post(
            "/api/consent/record",
            json={
                "user_id": "pat_b13_conc",
                "guardian_consent": {"granted": True, "granted_at": now.isoformat(), "guardian_id": "cg_b13_prim"},
                "end_user_consent_applicable": False,
                "data_retention_ack": True,
            },
        ).status_code == 200

        async def _concurrent_race():
            from httpx import ASGITransport, AsyncClient

            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as ac:
                t1 = ac.post(
                    "/api/telemetry/ingest",
                    json={
                        "user_id": "pat_b13_conc",
                        "timestamp": (now + timedelta(seconds=1)).isoformat(),
                        "location": {"lat": 37.775, "lng": -122.419, "altitude_m": 15.0},
                        "sensor_metrics": {"horizontal_accuracy_m": 5.0, "speed_mps": 1.0, "heading_deg": 90.0, "battery_pct": 85},
                        "signal_status": {"state": "VALID"},
                    },
                )
                t2 = ac.delete(
                    "/api/consent/pat_b13_conc/data",
                    headers={"X-Admin-Erasure-Token": admin_secret},
                )
                t3 = ac.post(
                    "/api/consent/record",
                    json={
                        "user_id": "pat_b13_conc",
                        "guardian_consent": {"granted": False, "granted_at": (now + timedelta(seconds=2)).isoformat(), "guardian_id": "cg_b13_prim"},
                        "end_user_consent_applicable": False,
                        "data_retention_ack": True,
                    },
                )
                r1, r2, r3 = await asyncio.gather(t1, t2, t3)
                assert r2.status_code == 200
                assert r1.status_code in (200, 403)
                assert r3.status_code == 200

            # Follow-up erasure without delete_user_account bumps token_version so cached patient JWTs are revoked
            async def _seed_user_row():
                async with async_session() as s:
                    await s.merge(UserRow(user_id="pat_b13_conc", email="conc13@example.org", password_hash=pw_hash, role="patient", is_active=True, token_version=1, created_at=now))
                    await s.commit()

            await _seed_user_row()
            from app.services.auth_service import create_access_token, decode_and_verify_access_token
            cached_jwt, _ = create_access_token(UserRow(user_id="pat_b13_conc", email="conc13@example.org", password_hash=pw_hash, role="patient", is_active=True, token_version=1))
            assert (await decode_and_verify_access_token(cached_jwt)).token_version == 1

            await erase_patient_data("pat_b13_conc", delete_user_account=False, requested_by="test_cleanup")
            with pytest.raises(Exception) as jwt_rev_exc:
                await decode_and_verify_access_token(cached_jwt)
            assert getattr(jwt_rev_exc.value, "status_code", None) == 401

            async with async_session() as s:
                assert (await s.execute(select(ConsentRecordRow).where(ConsentRecordRow.user_id == "pat_b13_conc"))).scalar_one_or_none() is None
                assert (await s.execute(select(RiskScoreHistoryRow).where(RiskScoreHistoryRow.user_id == "pat_b13_conc"))).scalar_one_or_none() is None
                u_after = (await s.execute(select(UserRow).where(UserRow.user_id == "pat_b13_conc"))).scalar_one()
                assert u_after.token_version == 2

        asyncio.run(_concurrent_race())


# ---------------------------------------------------------------------------
# 4. Webhook Reliability: Bounds, Retry/Backoff, Storm Suppression & Shutdown
# ---------------------------------------------------------------------------

def test_b13_webhook_concurrency_retry_storm_suppression_and_shutdown(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", "b13_prod_secret_key_at_least_32_bytes_long!")
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
    monkeypatch.setenv("EXTERNAL_ALERT_WEBHOOK_URL", "http://insecure.example.org/hook")
    with pytest.raises(RuntimeError, match="https://"):
        app_config.validate_startup_config()

    monkeypatch.setenv("EXTERNAL_ALERT_WEBHOOK_URL", "https://ops.example.org/hooks/mg-alerts")
    monkeypatch.setenv("EXTERNAL_ALERT_WEBHOOK_TOKEN", "b13-secret-token")
    summary = app_config.validate_startup_config()
    assert summary["external_alert_webhook_configured"] is True
    assert "b13-secret-token" not in str(summary)

    # 1. Bounded retry/backoff on transient error vs immediate failure on 403
    notifier = ExternalMonitoringNotifier(
        max_concurrent=2,
        max_pending=3,
        max_retries=2,
        backoff_base_sec=0.01,
        dedupe_window_sec=60.0,
    )
    attempts = {"n": 0}
    delivered_payloads: list[dict] = []

    class _FlakyThenPermTransport:
        def __init__(self) -> None:
            self.mode = "transient_twice"

        async def send(self, payload: dict, settings: dict) -> None:
            attempts["n"] += 1
            if self.mode == "transient_twice" and attempts["n"] <= 2:
                raise ConnectionError("Transient TCP reset")
            if self.mode == "perm_403":
                req = httpx.Request("POST", settings["url"])
                resp = httpx.Response(403, request=req)
                raise httpx.HTTPStatusError("Forbidden", request=req, response=resp)
            delivered_payloads.append(payload)

    tr = _FlakyThenPermTransport()
    notifier.set_transport(tr)

    async def _run_retry_and_storm_tests():
        # Transient error retries twice then succeeds; duplicate alerts within dedupe window suppressed!
        assert notifier.notify_safety_alert_nonblocking({
            "alert_id": "al_storm_1",
            "user_id": "pat_b13_mon",
            "alert_tier": 2,
            "status": "PENDING",
            "zone_id": "z_home",
            "location": {"lat": 37.7785, "lng": -122.4194},
        }) is True
        for i in range(5):
            assert notifier.notify_safety_alert_nonblocking({
                "alert_id": f"al_storm_dup_{i}",
                "user_id": "pat_b13_mon",
                "alert_tier": 2,
                "status": "PENDING",
                "zone_id": "z_home",
            }) is False

        await notifier.flush_pending(timeout_sec=2.0)
        snap = notifier.status_snapshot()
        assert snap["dispatched_count"] == 1
        assert snap["retries_total"] == 2
        assert snap["failures_total"] == 0
        assert snap["suppressed_duplicates_total"] == 5
        assert "37.7785" not in json.dumps(delivered_payloads)

        # Permanent HTTP 403 MUST NOT retry
        tr.mode = "perm_403"
        attempts["n"] = 0
        assert notifier.notify_safety_alert_nonblocking({
            "alert_id": "al_perm_403",
            "user_id": "pat_b13_mon",
            "alert_tier": 3,
            "status": "PENDING",
            "zone_id": "z_other",
        }) is True
        await notifier.flush_pending(timeout_sec=2.0)
        assert attempts["n"] == 1
        assert notifier.status_snapshot()["failures_total"] == 1
        assert notifier.status_snapshot()["last_error_type"] == "HTTPStatusError"

    asyncio.run(_run_retry_and_storm_tests())

    # 2. Bounded concurrency (<=2) + pending overflow drop + cancel-safe shutdown
    concurrent_notifier = ExternalMonitoringNotifier(
        max_concurrent=2,
        max_pending=3,
        max_retries=0,
        dedupe_window_sec=0.0,
    )
    in_flight = {"cur": 0, "peak": 0}
    release_event: asyncio.Event | None = None

    class _SlowTransport:
        async def send(self, payload: dict, settings: dict) -> None:
            in_flight["cur"] += 1
            in_flight["peak"] = max(in_flight["peak"], in_flight["cur"])
            try:
                assert release_event is not None
                await release_event.wait()
            finally:
                in_flight["cur"] -= 1

    concurrent_notifier.set_transport(_SlowTransport())

    async def _run_bounds_and_shutdown():
        nonlocal release_event
        release_event = asyncio.Event()
        scheduled = [
            concurrent_notifier.notify_safety_alert_nonblocking({
                "alert_id": f"al_q_{i}",
                "user_id": f"pat_{i}",
                "alert_tier": 2,
                "status": "PENDING",
                "zone_id": f"z_{i}",
            })
            for i in range(6)
        ]
        # Only 3 pending tasks fit in max_pending=3; excess 3 dropped cleanly
        assert sum(1 for x in scheduled if x) == 3
        await asyncio.sleep(0.02)
        assert in_flight["peak"] <= 2
        assert concurrent_notifier.status_snapshot()["dropped_overflow_total"] == 3

        # Shutdown cancels blocked tasks cleanly without hanging
        await concurrent_notifier.flush_pending(timeout_sec=0.05, cancel_on_timeout=True)
        assert concurrent_notifier.status_snapshot()["pending_tasks"] == 0

    asyncio.run(_run_bounds_and_shutdown())


def test_b13_telemetry_ingest_nonblocking_with_failing_webhook(monkeypatch):
    class _FailingTransport:
        async def send(self, payload: dict, settings: dict) -> None:
            raise TimeoutError("Simulated webhook timeout")

    external_notifier.set_transport(_FailingTransport())
    monkeypatch.setenv("EXTERNAL_ALERT_WEBHOOK_URL", "https://ops.example.org/hooks/mg-alerts")

    now = datetime.now(timezone.utc)
    with TestClient(app) as client:
        assert client.post(
            "/api/consent/record",
            json={
                "user_id": "pat_b13_mon",
                "guardian_consent": {"granted": True, "granted_at": now.isoformat(), "guardian_id": "cg_b13_prim"},
                "end_user_consent_applicable": False,
                "data_retention_ack": True,
            },
        ).status_code == 200

        ing_res = client.post(
            "/api/telemetry/ingest",
            json={
                "user_id": "pat_b13_mon",
                "timestamp": now.isoformat(),
                "location": {"lat": 37.775, "lng": -122.419, "altitude_m": 15.0},
                "sensor_metrics": {
                    "horizontal_accuracy_m": 5.0,
                    "speed_mps": 25.0,
                    "heading_deg": 90.0,
                    "battery_pct": 85,
                },
                "signal_status": {"state": "VALID"},
            },
        )
        assert ing_res.status_code == 200
        assert ing_res.json()["risk_score"] >= 65.0
        client.portal.call(external_notifier.flush_pending, 2.0)
        assert external_notifier.status_snapshot()["failures_total"] >= 1
        assert client.get("/ready").status_code == 200
