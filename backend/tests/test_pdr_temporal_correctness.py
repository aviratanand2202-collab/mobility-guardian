"""
Batch 4F Regression Tests — PDR Schema Migration & Temporal Ordering Correctness.

Covers:
1. Existing pre-migration SQLite DB upgrade (`init_db()` adding `pdr_states.last_evaluated_at` safely).
2. Fresh DB schema creation including `pdr_states.last_evaluated_at`.
3. First degraded-signal event initializing tier and timestamp.
4. Strictly newer event advancing PDR tier and timestamp.
5. Duplicate (`==`) and out-of-order (`<`) events preserving state without calling `pdr_state.update()`.
6. Exact boundary timestamps (equal across timezones / naive SQLite vs +1us) and displacement thresholds.
7. Normal VALID GPS telemetry retaining existing behavior and NOT interfering with PDR watermark.
8. Downstream operational risk tier & score remaining consistent after stale PDR packets.
"""
import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import sys

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

import app.db as app_db
from app.db import (
    AlertRecordRow,
    CellDismissalStateRow,
    ConsentRecordRow,
    PDRStateRow,
    RiskScoreHistoryRow,
    dispose_engine,
    init_db,
)
from app.main import app
from app.routers import telemetry as telemetry_router
from app.state_machines import pdr_hysteresis
from app.state_machines.pdr_hysteresis import (
    PDRState,
    PDRTier,
    get_or_create_state,
    save_state,
)


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean_tables():
    async def _clean():
        async with app_db.async_session() as session:
            await session.execute(delete(ConsentRecordRow))
            await session.execute(delete(CellDismissalStateRow))
            await session.execute(delete(PDRStateRow))
            await session.execute(delete(AlertRecordRow))
            await session.execute(delete(RiskScoreHistoryRow))
            await session.execute(text("DELETE FROM loop_states WHERE user_id LIKE 'pdr_%'"))
            await session.commit()

    asyncio.run(_clean())
    yield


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
                "granted_at": "2026-10-04T10:00:00Z",
                "guardian_id": "guardian_pdr_4f",
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    )
    assert resp.status_code == 200


def _degraded_payload(
    user_id: str,
    timestamp: str,
    net_displacement_m: float,
    accuracy_m: float = 28.0,
) -> dict:
    return {
        "user_id": user_id,
        "timestamp": timestamp,
        "location": {"lat": 51.5074, "lng": -0.1278},
        "sensor_metrics": {
            "horizontal_accuracy_m": accuracy_m,
            "speed_mps": 0.2,
            "heading_deg": 90.0,
            "battery_pct": 80,
        },
        "imu_metrics": {
            "step_count_since_last_gps": 40,
            "net_displacement_m": net_displacement_m,
            "pdr_tier_state": "INDOOR_PACING",
        },
        "signal_status": {
            "state": "DEGRADED_SIGNAL",
            "degraded_since": "2026-10-04T11:55:00Z",
        },
    }


def _valid_payload(user_id: str, timestamp: str, speed_mps: float = 0.8) -> dict:
    return {
        "user_id": user_id,
        "timestamp": timestamp,
        "location": {"lat": 51.5074, "lng": -0.1278},
        "sensor_metrics": {
            "horizontal_accuracy_m": 4.0,
            "speed_mps": speed_mps,
            "heading_deg": 90.0,
            "battery_pct": 85,
        },
        "signal_status": {"state": "VALID"},
    }


def test_pdr_fresh_schema_and_existing_db_migration(tmp_path: Path, monkeypatch):
    """Verify both fresh schema creation and idempotent migration of pre-migration SQLite DBs."""
    # 1. Fresh DB creation includes pdr_states.last_evaluated_at
    fresh_db = tmp_path / "fresh_app.db"
    fresh_engine = create_async_engine(f"sqlite+aiosqlite:///{fresh_db}", echo=False)
    fresh_session_maker = async_sessionmaker(fresh_engine, class_=AsyncSession, expire_on_commit=False)

    async def _check_fresh():
        monkeypatch.setattr(app_db, "engine", fresh_engine)
        monkeypatch.setattr(app_db, "async_session", fresh_session_maker)
        await app_db.init_db()
        async with fresh_engine.connect() as conn:
            res = await conn.execute(text("PRAGMA table_info(pdr_states)"))
            cols = {row[1] for row in res.fetchall()}
            assert {"user_id", "tier", "last_evaluated_at"}.issubset(cols)
        await fresh_engine.dispose()

    asyncio.run(_check_fresh())

    # 2. Pre-migration SQLite schema with existing pdr_states rows (no last_evaluated_at column)
    legacy_db = tmp_path / "legacy_app.db"
    with sqlite3.connect(legacy_db) as raw_conn:
        raw_conn.execute(
            "CREATE TABLE pdr_states (user_id VARCHAR PRIMARY KEY, tier VARCHAR NOT NULL)"
        )
        raw_conn.execute(
            "INSERT INTO pdr_states (user_id, tier) VALUES ('legacy_zone_user', 'ZONE_TRANSITION')"
        )
        raw_conn.execute(
            "INSERT INTO pdr_states (user_id, tier) VALUES ('legacy_untracked_user', 'UNTRACKED_DISPLACEMENT')"
        )
        raw_conn.commit()

    legacy_engine = create_async_engine(f"sqlite+aiosqlite:///{legacy_db}", echo=False)
    legacy_session_maker = async_sessionmaker(legacy_engine, class_=AsyncSession, expire_on_commit=False)

    async def _check_migration():
        monkeypatch.setattr(app_db, "engine", legacy_engine)
        monkeypatch.setattr(app_db, "async_session", legacy_session_maker)
        monkeypatch.setattr(pdr_hysteresis, "async_session", legacy_session_maker)

        await app_db.init_db()
        await app_db.init_db()  # Idempotent re-run must succeed cleanly

        async with legacy_engine.connect() as conn:
            res = await conn.execute(text("PRAGMA table_info(pdr_states)"))
            cols = {row[1] for row in res.fetchall()}
            assert "last_evaluated_at" in cols

            rows = (
                await conn.execute(
                    text("SELECT user_id, tier, last_evaluated_at FROM pdr_states ORDER BY user_id")
                )
            ).fetchall()
            assert rows == [
                ("legacy_untracked_user", "UNTRACKED_DISPLACEMENT", None),
                ("legacy_zone_user", "ZONE_TRANSITION", None),
            ]

        # Pre-existing ZONE_TRANSITION row resumes from ZONE_TRANSITION on first timestamped event
        state = await get_or_create_state("legacy_zone_user")
        assert state.tier == PDRTier.ZONE_TRANSITION
        assert state.last_evaluated_at is None

        t1 = datetime(2026, 10, 4, 12, 0, 0, tzinfo=timezone.utc)
        new_tier = state.update(60.0, timestamp=t1)
        assert new_tier == PDRTier.UNTRACKED_DISPLACEMENT
        await save_state("legacy_zone_user", state)

        reloaded = await get_or_create_state("legacy_zone_user")
        assert reloaded.tier == PDRTier.UNTRACKED_DISPLACEMENT
        assert reloaded.last_evaluated_at == t1

        await legacy_engine.dispose()

    asyncio.run(_check_migration())


def test_pdr_telemetry_ordering_duplicate_and_stale_skips_update(
    client: TestClient,
    monkeypatch,
):
    """
    Verify:
    - First degraded event sets tier and last_evaluated_at.
    - Strictly newer event updates tier and last_evaluated_at.
    - Duplicate (==, including non-UTC offset) and older (<) events do NOT call PDRState.update(),
      preserve DB tier/timestamp, and keep downstream operational risk consistent.
    """
    user_id = "pdr_ooo_user"
    _grant_consent(client, user_id)

    update_calls = []
    orig_update = PDRState.update

    def _spy_update(self, net_displacement_m: float, timestamp=None):
        update_calls.append((net_displacement_m, timestamp))
        return orig_update(self, net_displacement_m, timestamp=timestamp)

    monkeypatch.setattr(PDRState, "update", _spy_update)

    t1 = datetime(2026, 10, 4, 12, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 4, 12, 1, 0, tzinfo=timezone.utc)
    t0 = datetime(2026, 10, 4, 11, 59, 0, tzinfo=timezone.utc)

    # 1. First degraded event (> 27m -> ZONE_TRANSITION, NORMAL_TRANSIT 50.0)
    r1 = client.post(
        "/api/telemetry/ingest",
        json=_degraded_payload(user_id, t1.isoformat(), 30.0),
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["pdr_tier"] == "ZONE_TRANSITION"
    assert d1["risk_tier"] == "NORMAL_TRANSIT"
    assert d1["risk_score"] == 50.0
    assert len(update_calls) == 1

    # 2. Newer event (> 52m -> UNTRACKED_DISPLACEMENT, SUSPICIOUS 75.0)
    r2 = client.post(
        "/api/telemetry/ingest",
        json=_degraded_payload(user_id, t2.isoformat(), 60.0),
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["pdr_tier"] == "UNTRACKED_DISPLACEMENT"
    assert d2["risk_tier"] == "SUSPICIOUS"
    assert d2["risk_score"] == 75.0
    assert d2["polling_tier"] == 2
    assert len(update_calls) == 2

    # 3. Exact duplicate timestamp using +05:30 offset for the same UTC instant (t2)
    t2_ist = t2.astimezone(timezone(timedelta(hours=5, minutes=30)))
    r_dup = client.post(
        "/api/telemetry/ingest",
        json=_degraded_payload(user_id, t2_ist.isoformat(), 5.0),
    )
    assert r_dup.status_code == 200
    d_dup = r_dup.json()
    assert len(update_calls) == 2  # PDRState.update MUST NOT be called
    assert d_dup["pdr_tier"] == "UNTRACKED_DISPLACEMENT"
    assert d_dup["risk_tier"] == "SUSPICIOUS"
    assert d_dup["risk_score"] == 75.0

    # 4. Out-of-order older packet (t0 < t2) with small displacement must NOT de-escalate risk
    r_old = client.post(
        "/api/telemetry/ingest",
        json=_degraded_payload(user_id, t0.isoformat(), 5.0),
    )
    assert r_old.status_code == 200
    d_old = r_old.json()
    assert len(update_calls) == 2  # PDRState.update MUST NOT be called
    assert d_old["pdr_tier"] == "UNTRACKED_DISPLACEMENT"
    assert d_old["risk_tier"] == "SUSPICIOUS"
    assert d_old["risk_score"] == 75.0
    assert d_old["polling_tier"] == 2

    # Persisted DB row must still hold UNTRACKED_DISPLACEMENT and watermark t2
    state_after_stale = asyncio.run(get_or_create_state(user_id))
    assert state_after_stale.tier == PDRTier.UNTRACKED_DISPLACEMENT
    assert state_after_stale.last_evaluated_at == t2

    # 5. Strictly newer event (t2 + 1 microsecond) IS accepted and preserves hysteresis
    #    (49.0m is above 48.0m de-escalation bound -> remains UNTRACKED_DISPLACEMENT)
    t3 = t2 + timedelta(microseconds=1)
    r_boundary_ts = client.post(
        "/api/telemetry/ingest",
        json=_degraded_payload(user_id, t3.isoformat(), 49.0),
    )
    assert r_boundary_ts.status_code == 200
    d3 = r_boundary_ts.json()
    assert len(update_calls) == 3
    assert d3["pdr_tier"] == "UNTRACKED_DISPLACEMENT"
    assert d3["risk_tier"] == "SUSPICIOUS"

    state_after_t3 = asyncio.run(get_or_create_state(user_id))
    assert state_after_t3.last_evaluated_at == t3

    # Verify save_state itself refuses to regress an existing watermark
    asyncio.run(
        save_state(
            user_id,
            PDRState(tier=PDRTier.INDOOR_PACING, last_evaluated_at=t0),
        )
    )
    state_still_t3 = asyncio.run(get_or_create_state(user_id))
    assert state_still_t3.tier == PDRTier.UNTRACKED_DISPLACEMENT
    assert state_still_t3.last_evaluated_at == t3


def test_pdr_exact_displacement_thresholds_with_monotonic_timestamps(client: TestClient):
    """Preserve exact Schmitt-trigger bounds (< / >) across strictly increasing timestamps."""
    user_id = "pdr_exact_bounds_user"
    _grant_consent(client, user_id)
    base = datetime(2026, 10, 4, 13, 0, 0, tzinfo=timezone.utc)

    steps = [
        (27.0, "INDOOR_PACING", "QUIESCENT"),
        (27.01, "ZONE_TRANSITION", "NORMAL_TRANSIT"),
        (23.0, "ZONE_TRANSITION", "NORMAL_TRANSIT"),
        (52.0, "ZONE_TRANSITION", "NORMAL_TRANSIT"),
        (52.01, "UNTRACKED_DISPLACEMENT", "SUSPICIOUS"),
        (48.0, "UNTRACKED_DISPLACEMENT", "SUSPICIOUS"),
        (47.99, "ZONE_TRANSITION", "NORMAL_TRANSIT"),
        (22.99, "INDOOR_PACING", "QUIESCENT"),
    ]

    for idx, (disp_m, exp_pdr, exp_risk) in enumerate(steps):
        ts = (base + timedelta(seconds=idx)).isoformat()
        resp = client.post(
            "/api/telemetry/ingest",
            json=_degraded_payload(user_id, ts, disp_m),
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["pdr_tier"] == exp_pdr
        assert body["risk_tier"] == exp_risk


def test_valid_gps_telemetry_preserves_pdr_state_and_independent_watermark(client: TestClient):
    """
    Normal VALID telemetry keeps existing behavior, leaves pdr_states untouched,
    and does NOT cause later degraded packets between t_pdr and t_valid to be suppressed
    (proving PDR ordering does not depend on RiskScoreHistoryRow).
    """
    user_id = "pdr_valid_interleave_user"
    _grant_consent(client, user_id)

    t1 = datetime(2026, 10, 4, 14, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 4, 14, 1, 0, tzinfo=timezone.utc)
    t3 = datetime(2026, 10, 4, 14, 2, 0, tzinfo=timezone.utc)

    # 1. VALID GPS before any degraded packet -> no PDR row created, pdr_tier is None
    r_valid_init = client.post(
        "/api/telemetry/ingest",
        json=_valid_payload(user_id, t1.isoformat(), speed_mps=0.8),
    )
    assert r_valid_init.status_code == 200
    assert r_valid_init.json()["pdr_tier"] is None
    assert r_valid_init.json()["risk_tier"] == "QUIESCENT"

    async def _row_exists() -> PDRStateRow | None:
        async with app_db.async_session() as session:
            return (
                await session.execute(select(PDRStateRow).where(PDRStateRow.user_id == user_id))
            ).scalar_one_or_none()

    assert asyncio.run(_row_exists()) is None

    # 2. Degraded packet at t1 creates PDR state at ZONE_TRANSITION with watermark t1
    r_deg1 = client.post(
        "/api/telemetry/ingest",
        json=_degraded_payload(user_id, t1.isoformat(), 35.0),
    )
    assert r_deg1.status_code == 200
    assert r_deg1.json()["pdr_tier"] == "ZONE_TRANSITION"

    # 3. VALID telemetry arrives with newer timestamp t3 (written to RiskScoreHistoryRow)
    r_valid_later = client.post(
        "/api/telemetry/ingest",
        json=_valid_payload(user_id, t3.isoformat(), speed_mps=1.0),
    )
    assert r_valid_later.status_code == 200
    assert r_valid_later.json()["pdr_tier"] is None
    assert r_valid_later.json()["risk_tier"] == "QUIESCENT"

    # PDR row watermark remains at t1 (untouched by VALID telemetry at t3)
    mid_state = asyncio.run(get_or_create_state(user_id))
    assert mid_state.tier == PDRTier.ZONE_TRANSITION
    assert mid_state.last_evaluated_at == t1

    # 4. Degraded packet at t2 (t1 < t2 < t3) MUST still apply because PDR watermark is t1, not RiskScoreHistory t3
    r_deg2 = client.post(
        "/api/telemetry/ingest",
        json=_degraded_payload(user_id, t2.isoformat(), 60.0),
    )
    assert r_deg2.status_code == 200
    assert r_deg2.json()["pdr_tier"] == "UNTRACKED_DISPLACEMENT"
    assert r_deg2.json()["risk_tier"] == "SUSPICIOUS"

    final_state = asyncio.run(get_or_create_state(user_id))
    assert final_state.tier == PDRTier.UNTRACKED_DISPLACEMENT
    assert final_state.last_evaluated_at == t2


def test_concurrent_pdr_updates_preserve_newer_tier_and_watermark(
    client: TestClient,
    monkeypatch,
):
    """
    Deterministic concurrency check:
    1. Two ingest_telemetry() requests load the same initial PDR state (ZONE_TRANSITION, t0).
    2. Newer request (t2, UNTRACKED_DISPLACEMENT) commits save_state() first.
    3. Older request (t1 < t2, INDOOR_PACING) calls save_state() afterward.
    Verify BOTH tier and last_evaluated_at stay (UNTRACKED_DISPLACEMENT, t2),
    save_state() does not raise IntegrityError on concurrent brand-new user inserts,
    and timestamp-less saves cannot overwrite a watermarked row.
    """
    from app.models import TelemetryPayload

    user_id = "pdr_concurrent_race_user"
    _grant_consent(client, user_id)

    t0 = datetime(2026, 10, 4, 15, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 10, 4, 15, 1, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 4, 15, 2, 0, tzinfo=timezone.utc)

    async def _run_concurrent_ingest():
        # Seed initial state at (ZONE_TRANSITION, t0)
        await save_state(user_id, PDRState(tier=PDRTier.ZONE_TRANSITION, last_evaluated_at=t0))

        older_loaded = asyncio.Event()
        newer_finished = asyncio.Event()

        orig_get = telemetry_router.get_or_create_state

        async def _coordinated_get(uid: str) -> PDRState:
            # First call belongs to the older task; pause it right after reading initial state
            # until the newer request has loaded, updated, and completed ingest_telemetry().
            if not older_loaded.is_set():
                state = await orig_get(uid)
                older_loaded.set()
                await newer_finished.wait()
                return state
            return await orig_get(uid)

        monkeypatch.setattr(telemetry_router, "get_or_create_state", _coordinated_get)

        older_payload = TelemetryPayload(**_degraded_payload(user_id, t1.isoformat(), 10.0))
        newer_payload = TelemetryPayload(**_degraded_payload(user_id, t2.isoformat(), 60.0))

        async def _run_older():
            return await telemetry_router.ingest_telemetry(older_payload)

        async def _run_newer():
            await older_loaded.wait()
            try:
                return await telemetry_router.ingest_telemetry(newer_payload)
            finally:
                newer_finished.set()

        return await asyncio.gather(_run_older(), _run_newer())

    older_out, newer_out = asyncio.run(_run_concurrent_ingest())
    assert newer_out.pdr_tier == "UNTRACKED_DISPLACEMENT"
    assert newer_out.risk_tier == "SUSPICIOUS"
    assert older_out.pdr_tier == "UNTRACKED_DISPLACEMENT"
    assert older_out.risk_tier == "SUSPICIOUS"

    persisted = asyncio.run(get_or_create_state(user_id))
    assert persisted.tier == PDRTier.UNTRACKED_DISPLACEMENT
    assert persisted.last_evaluated_at == t2

    # Concurrent first-time save_state on a brand-new user must not raise IntegrityError
    # and must finish with the newer (UNTRACKED_DISPLACEMENT, t2) row.
    async def _run_first_insert_race():
        uid_new = "pdr_brand_new_race_user"
        s_older = PDRState(tier=PDRTier.INDOOR_PACING, last_evaluated_at=t1)
        s_newer = PDRState(tier=PDRTier.UNTRACKED_DISPLACEMENT, last_evaluated_at=t2)
        await asyncio.gather(
            save_state(uid_new, s_newer),
            save_state(uid_new, s_older),
        )
        # Timestamp-less save cannot clear or overwrite an already watermarked row
        await save_state(uid_new, PDRState(tier=PDRTier.INDOOR_PACING, last_evaluated_at=None))
        return await get_or_create_state(uid_new)

    new_persisted = asyncio.run(_run_first_insert_race())
    assert new_persisted.tier == PDRTier.UNTRACKED_DISPLACEMENT
    assert new_persisted.last_evaluated_at == t2
