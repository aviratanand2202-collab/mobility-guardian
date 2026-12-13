"""
Batch 4G Regression Tests — Loop Lifecycle Temporal/Concurrency Safety,
Alert Dismissal Idempotency, Episode-Aware Suppression, and WebSocket Provenance.
"""
import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import sys
from unittest.mock import AsyncMock, patch

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

import app.db as app_db
from app.db import (
    AlertRecordRow,
    CellDismissalStateRow,
    CompanionSessionRow,
    ConsentRecordRow,
    GroupSeparationStateRow,
    LoopStateRow,
    dispose_engine,
    init_db,
)
from app.main import app
from app.models import AlertStatus
from app.routers import alerts as alerts_router
from app.services.geospatial import location_to_h3_cell
from app.state_machines import loop_lifecycle
from app.state_machines.group_separation import evaluate_group_separation
from app.state_machines.loop_lifecycle import evaluate_loop_alert_lifecycle


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean_tables():
    async def _clean():
        async with app_db.async_session() as session:
            await session.execute(delete(AlertRecordRow))
            await session.execute(delete(CellDismissalStateRow))
            await session.execute(delete(LoopStateRow))
            await session.execute(delete(GroupSeparationStateRow))
            await session.execute(delete(CompanionSessionRow))
            await session.execute(delete(ConsentRecordRow))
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
                "granted_at": "2026-10-15T10:00:00Z",
                "guardian_id": "guardian_4g_test",
            },
            "end_user_consent_applicable": False,
            "data_retention_ack": True,
        },
    )
    assert resp.status_code == 200


def _seed_companion_session(
    patient_id: str,
    comp_lat: float,
    comp_lng: float,
) -> str:
    now = datetime.now(timezone.utc)
    session_id = f"sess_{patient_id}"

    async def _seed():
        async with app_db.async_session() as session:
            session.add(
                CompanionSessionRow(
                    session_id=session_id,
                    patient_id=patient_id,
                    caregiver_id="caregiver_4g",
                    invite_token=f"tok_{patient_id}",
                    status="ACTIVE",
                    created_at=now - timedelta(minutes=5),
                    expires_at=now + timedelta(minutes=60),
                    consent_granted=True,
                    consent_granted_at=now - timedelta(minutes=5),
                    companion_alias="Companion 4G",
                    last_companion_lat=comp_lat,
                    last_companion_lng=comp_lng,
                    last_companion_accuracy_m=5.0,
                    last_companion_timestamp=now,
                )
            )
            await session.commit()

    asyncio.run(_seed())
    return session_id


def test_loop_states_fresh_schema_and_pre_migration_upgrade(tmp_path: Path, monkeypatch):
    """Fresh init_db creates loop_states.last_evaluated_at; legacy upgrade preserves existing rows and is idempotent."""
    fresh_db = tmp_path / "fresh_loop.db"
    fresh_engine = create_async_engine(f"sqlite+aiosqlite:///{fresh_db}", echo=False)
    fresh_maker = async_sessionmaker(fresh_engine, class_=AsyncSession, expire_on_commit=False)

    async def _check_fresh():
        monkeypatch.setattr(app_db, "engine", fresh_engine)
        monkeypatch.setattr(app_db, "async_session", fresh_maker)
        await app_db.init_db()
        async with fresh_engine.connect() as conn:
            cols = {r[1] for r in (await conn.execute(text("PRAGMA table_info(loop_states)"))).fetchall()}
            assert {"user_id", "is_looping", "active_alert_id", "last_evaluated_at"}.issubset(cols)
        await fresh_engine.dispose()

    asyncio.run(_check_fresh())

    legacy_db = tmp_path / "legacy_loop.db"
    with sqlite3.connect(legacy_db) as raw_conn:
        raw_conn.execute(
            """
            CREATE TABLE loop_states (
                user_id VARCHAR PRIMARY KEY,
                is_looping BOOLEAN NOT NULL,
                active_alert_id VARCHAR,
                consecutive_non_looping INTEGER NOT NULL,
                last_pattern VARCHAR,
                alert_tier INTEGER NOT NULL,
                updated_at DATETIME NOT NULL
            )
            """
        )
        raw_conn.execute(
            """
            INSERT INTO loop_states (
                user_id, is_looping, active_alert_id, consecutive_non_looping, last_pattern, alert_tier, updated_at
            ) VALUES ('legacy_loop_user', 1, 'legacy_alert_1', 1, 'PERSISTENT_LOOP', 3, '2026-10-15 12:00:00')
            """
        )
        raw_conn.commit()

    legacy_engine = create_async_engine(f"sqlite+aiosqlite:///{legacy_db}", echo=False)
    legacy_maker = async_sessionmaker(legacy_engine, class_=AsyncSession, expire_on_commit=False)

    async def _check_upgrade():
        monkeypatch.setattr(app_db, "engine", legacy_engine)
        monkeypatch.setattr(app_db, "async_session", legacy_maker)
        await app_db.init_db()
        await app_db.init_db()  # Idempotent repeat call

        async with legacy_engine.connect() as conn:
            cols = {r[1] for r in (await conn.execute(text("PRAGMA table_info(loop_states)"))).fetchall()}
            assert "last_evaluated_at" in cols
            row = (
                await conn.execute(
                    text(
                        "SELECT user_id, is_looping, active_alert_id, consecutive_non_looping, "
                        "last_pattern, alert_tier, last_evaluated_at "
                        "FROM loop_states WHERE user_id = 'legacy_loop_user'"
                    )
                )
            ).one()
            assert row == ("legacy_loop_user", 1, "legacy_alert_1", 1, "PERSISTENT_LOOP", 3, None)

        await legacy_engine.dispose()

    asyncio.run(_check_upgrade())


def test_loop_duplicate_and_out_of_order_events_preserve_state_and_alert():
    """Duplicate (==) non-looping events and older (<) events must not mutate counters, cell, or alert timestamp."""
    user_id = "loop_ooo_dup_user"
    t0 = datetime(2026, 10, 15, 13, 59, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 10, 15, 14, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 15, 14, 1, 0, tzinfo=timezone.utc)

    loop_ev = {"is_looping": True, "pattern": "PERSISTENT_LOOP"}
    non_loop_ev = {"is_looping": False, "pattern": "DWELL"}
    transit_ev = {"is_looping": False, "pattern": "PROGRESSIVE_TRANSIT"}

    async def _run():
        # 1. Trigger active loop alert at t1, then move to new cell at t2
        res1 = await evaluate_loop_alert_lifecycle(
            user_id=user_id, lat=39.9800, lng=116.3100, timestamp=t1, loop_evidence=loop_ev
        )
        assert res1.action == "ALERT_TRIGGERED"
        aid = res1.active_alert_id

        res2 = await evaluate_loop_alert_lifecycle(
            user_id=user_id, lat=39.9950, lng=116.3250, timestamp=t2, loop_evidence=loop_ev
        )
        assert res2.action == "ALERT_UPDATED"
        expected_cell = location_to_h3_cell(39.9950, 116.3250)

        # 2. First non-looping reading at t3 increments consecutive_non_looping -> 1 (pending)
        t3 = datetime(2026, 10, 15, 14, 2, 0, tzinfo=timezone.utc)
        res3 = await evaluate_loop_alert_lifecycle(
            user_id=user_id, lat=39.9950, lng=116.3250, timestamp=t3, loop_evidence=non_loop_ev
        )
        assert res3.action == "NONE"
        assert res3.consecutive_non_looping == 1
        assert res3.active_alert_id == aid

        # 3. Duplicate of t3 (expressed in +05:30 offset) MUST NOT increment consecutive_non_looping to 2
        t3_ist = t3.astimezone(timezone(timedelta(hours=5, minutes=30)))
        res_dup = await evaluate_loop_alert_lifecycle(
            user_id=user_id, lat=39.9950, lng=116.3250, timestamp=t3_ist, loop_evidence=non_loop_ev
        )
        assert res_dup.action == "NONE"
        assert res_dup.consecutive_non_looping == 1
        assert res_dup.active_alert_id == aid

        # 4. Out-of-order stale events (t0 < t3): safe-zone / progressive transit / older cell update
        res_old1 = await evaluate_loop_alert_lifecycle(
            user_id=user_id,
            lat=39.9700,
            lng=116.3000,
            timestamp=t0,
            loop_evidence=loop_ev,
        )
        res_old2 = await evaluate_loop_alert_lifecycle(
            user_id=user_id,
            lat=39.9700,
            lng=116.3000,
            timestamp=t1,
            loop_evidence=transit_ev,
            is_inside_safe_zone=True,
        )
        assert res_old1.action == "NONE"
        assert res_old2.action == "NONE"

        async with app_db.async_session() as session:
            state_row = (
                await session.execute(select(LoopStateRow).where(LoopStateRow.user_id == user_id))
            ).scalar_one()
            alert_row = (
                await session.execute(select(AlertRecordRow).where(AlertRecordRow.alert_id == aid))
            ).scalar_one()
            assert state_row.consecutive_non_looping == 1
            assert state_row.active_alert_id == aid
            assert loop_lifecycle._normalize_utc(state_row.last_evaluated_at) == t3
            assert alert_row.status == AlertStatus.PENDING.value
            assert alert_row.grid_cell_id == expected_cell
            assert loop_lifecycle._normalize_utc(alert_row.timestamp) == t2

    asyncio.run(_run())


def test_loop_concurrent_initialization_and_existing_row_race(monkeypatch):
    """
    Verify both:
    1. Concurrent first-time initialization raises no IntegrityError and finishes with newer state.
    2. Deterministic interleaving on an existing row where both tasks load t0, newer t2 commits first,
       and older t1 commits afterward without overwriting any field of t2's state or creating stale alerts.
    """
    t0 = datetime(2026, 10, 15, 15, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 10, 15, 15, 1, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 10, 15, 15, 2, 0, tzinfo=timezone.utc)

    loop_ev = {"is_looping": True, "pattern": "PERSISTENT_LOOP"}
    non_loop_ev = {"is_looping": False, "pattern": "DWELL"}
    hr_arousal = {"status": "VALID", "is_corroborating_risk": True, "current_hr_bpm": 112}

    async def _run():
        # Part A: Concurrent first-time creation for a brand new user
        uid_new = "loop_concurrent_new_user"
        await asyncio.gather(
            evaluate_loop_alert_lifecycle(
                user_id=uid_new, lat=39.98, lng=116.31, timestamp=t1, loop_evidence=non_loop_ev
            ),
            evaluate_loop_alert_lifecycle(
                user_id=uid_new,
                lat=39.99,
                lng=116.32,
                timestamp=t2,
                loop_evidence=loop_ev,
                hr_evidence=hr_arousal,
            ),
        )
        async with app_db.async_session() as session:
            new_row = (
                await session.execute(select(LoopStateRow).where(LoopStateRow.user_id == uid_new))
            ).scalar_one()
            assert loop_lifecycle._normalize_utc(new_row.last_evaluated_at) == t2
            assert new_row.is_looping is True
            assert new_row.active_alert_id is not None

        # Part B: Two tasks load the same initial state (not looping, active_alert_id=None, watermark=t0);
        # newer (t2: looping outside safe zone -> ALERT_TRIGGERED, Tier 3) persists FIRST;
        # older (t1: non-looping DWELL -> would keep is_looping=False, last_pattern='DWELL') attempts CAS afterward.
        uid_race = "loop_concurrent_cas_user"
        await evaluate_loop_alert_lifecycle(
            user_id=uid_race, lat=39.98, lng=116.31, timestamp=t0, loop_evidence=non_loop_ev
        )

        # Pause older task right before its CAS update until newer commits completely.
        older_before_cas = asyncio.Event()
        newer_committed = asyncio.Event()
        orig_session_cls = loop_lifecycle.async_session

        class _BarrierSessionWrapper:
            def __init__(self, inner_ctx):
                self._ctx = inner_ctx
                self._sess = None
                self._armed_for_older = False

            async def __aenter__(self):
                self._sess = await self._ctx.__aenter__()
                orig_execute = self._sess.execute

                async def _wrapped_execute(stmt, *args, **kwargs):
                    is_loop_update = (
                        getattr(getattr(stmt, "table", None), "name", None) == "loop_states"
                        and getattr(stmt, "is_update", False)
                    )
                    if is_loop_update:
                        compiled_params = stmt.compile().params
                        if t1 in compiled_params.values():
                            older_before_cas.set()
                            await newer_committed.wait()
                    return await orig_execute(stmt, *args, **kwargs)

                self._sess.execute = _wrapped_execute
                return self._sess

            async def __aexit__(self, exc_type, exc, tb):
                return await self._ctx.__aexit__(exc_type, exc, tb)

        def _wrapped_async_session():
            return _BarrierSessionWrapper(orig_session_cls())

        monkeypatch.setattr(loop_lifecycle, "async_session", _wrapped_async_session)

        async def _older_task():
            return await evaluate_loop_alert_lifecycle(
                user_id=uid_race,
                lat=39.9800,
                lng=116.3100,
                timestamp=t1,
                loop_evidence=non_loop_ev,
            )

        async def _newer_task():
            await older_before_cas.wait()
            try:
                return await evaluate_loop_alert_lifecycle(
                    user_id=uid_race,
                    lat=39.9950,
                    lng=116.3250,
                    timestamp=t2,
                    loop_evidence=loop_ev,
                    hr_evidence=hr_arousal,
                )
            finally:
                newer_committed.set()

        older_res, newer_res = await asyncio.gather(_older_task(), _newer_task())
        assert newer_res.action == "ALERT_TRIGGERED"
        assert newer_res.active_alert_id is not None
        assert older_res.action == "NONE"

        async with orig_session_cls() as session:
            final_state = (
                await session.execute(select(LoopStateRow).where(LoopStateRow.user_id == uid_race))
            ).scalar_one()
            alerts = (
                await session.execute(select(AlertRecordRow).where(AlertRecordRow.user_id == uid_race))
            ).scalars().all()
            assert loop_lifecycle._normalize_utc(final_state.last_evaluated_at) == t2
            assert final_state.is_looping is True
            assert final_state.active_alert_id == newer_res.active_alert_id
            assert final_state.last_pattern == "PERSISTENT_LOOP"
            assert final_state.alert_tier == 3
            assert final_state.consecutive_non_looping == 0
            assert len(alerts) == 1
            assert alerts[0].alert_id == newer_res.active_alert_id

    asyncio.run(_run())


def test_alert_dismissal_idempotency_auto_resolved_rejection_and_concurrency(client: TestClient):
    """
    Verify:
    1. Duplicate POST /dismiss on DISMISSED_SAFE alert does not consume extra quota or lower multiplier.
    2. Concurrent duplicate dismiss calls register only 1 dismissal.
    3. AUTO_RESOLVED alert returns 409 and cannot be mutated to DISMISSED_SAFE.
    """
    user_id = "alert_dismiss_4g"
    cell_id = location_to_h3_cell(51.5074, -0.1278)
    now = datetime.now(timezone.utc)

    async def _seed_alerts():
        async with app_db.async_session() as session:
            session.add(
                AlertRecordRow(
                    alert_id="aid_pending_1",
                    user_id=user_id,
                    grid_cell_id=cell_id,
                    timestamp=now,
                    alert_tier=2,
                    status=AlertStatus.PENDING.value,
                )
            )
            session.add(
                AlertRecordRow(
                    alert_id="aid_pending_conc",
                    user_id=user_id,
                    grid_cell_id=location_to_h3_cell(52.0, 0.0),
                    timestamp=now,
                    alert_tier=2,
                    status=AlertStatus.PENDING.value,
                )
            )
            session.add(
                AlertRecordRow(
                    alert_id="aid_auto_resolved",
                    user_id=user_id,
                    grid_cell_id=cell_id,
                    timestamp=now - timedelta(minutes=5),
                    alert_tier=3,
                    status=AlertStatus.AUTO_RESOLVED.value,
                )
            )
            await session.commit()

    asyncio.run(_seed_alerts())

    # 1. Sequential duplicate dismissal
    r1 = client.post("/api/alerts/aid_pending_1/dismiss")
    assert r1.status_code == 200
    assert r1.json()["status"] == "dismissed"
    assert r1.json()["dismissal_count_in_window"] == 1
    assert r1.json()["cell_sensitivity_multiplier"] == 0.90

    for _ in range(3):
        r_dup = client.post("/api/alerts/aid_pending_1/dismiss")
        assert r_dup.status_code == 200
        body = r_dup.json()
        assert body["status"] == "already_dismissed"
        assert body["dismissal_count_in_window"] == 1
        assert body["cell_sensitivity_multiplier"] == 0.90

    # 2. AUTO_RESOLVED alert cannot be dismissed or converted to DISMISSED_SAFE
    r_auto = client.post("/api/alerts/aid_auto_resolved/dismiss")
    assert r_auto.status_code == 409
    r_auto_get = client.get("/api/alerts/aid_auto_resolved")
    assert r_auto_get.status_code == 200
    assert r_auto_get.json()["status"] == "AUTO_RESOLVED"
    assert r_auto_get.json()["dismissal"] is None

    # 3. Concurrent duplicate dismissals on the same PENDING alert
    async def _run_concurrent_dismiss():
        res_a, res_b = await asyncio.gather(
            alerts_router.dismiss_alert("aid_pending_conc"),
            alerts_router.dismiss_alert("aid_pending_conc"),
        )
        return [res_a, res_b]

    conc_results = asyncio.run(_run_concurrent_dismiss())
    statuses = sorted(r["status"] for r in conc_results)
    assert statuses == ["already_dismissed", "dismissed"]
    for res in conc_results:
        assert res["dismissal_count_in_window"] == 1
        assert res["cell_sensitivity_multiplier"] == 0.90


def test_dismissed_loop_alert_not_recreated_until_episode_resolves(client: TestClient):
    """Dismissed loop alert stays suppressed across continued looping and allows a new alert in a fresh episode."""
    user_id = "loop_dismiss_ep_user"
    base = datetime(2026, 10, 15, 16, 0, 0, tzinfo=timezone.utc)
    loop_ev = {"is_looping": True, "pattern": "PERSISTENT_LOOP"}
    transit_ev = {"is_looping": False, "pattern": "PROGRESSIVE_TRANSIT"}

    res1 = asyncio.run(
        evaluate_loop_alert_lifecycle(
            user_id=user_id, lat=39.9800, lng=116.3100, timestamp=base, loop_evidence=loop_ev
        )
    )
    assert res1.action == "ALERT_TRIGGERED"
    alert_1 = res1.active_alert_id

    d1 = client.post(f"/api/alerts/{alert_1}/dismiss")
    assert d1.status_code == 200
    assert d1.json()["status"] == "dismissed"

    # Continued looping in same episode across a new cell -> MUST NOT recreate alert
    with patch("app.state_machines.loop_lifecycle.push_alert_update", new_callable=AsyncMock) as mock_push:
        res2 = asyncio.run(
            evaluate_loop_alert_lifecycle(
                user_id=user_id,
                lat=39.9920,
                lng=116.3220,
                timestamp=base + timedelta(seconds=20),
                loop_evidence=loop_ev,
            )
        )
        assert res2.action == "NONE"
        assert res2.active_alert_id == alert_1
        mock_push.assert_not_awaited()

    # Episode genuinely resolves via progressive transit -> preserves DISMISSED_SAFE and closes episode
    with patch("app.state_machines.loop_lifecycle.push_alert_update", new_callable=AsyncMock) as mock_push:
        res3 = asyncio.run(
            evaluate_loop_alert_lifecycle(
                user_id=user_id,
                lat=39.9980,
                lng=116.3280,
                timestamp=base + timedelta(seconds=40),
                loop_evidence=transit_ev,
            )
        )
        assert res3.action == "NONE"
        assert res3.active_alert_id is None
        mock_push.assert_not_awaited()

    # Brand new loop episode starts later -> eligible to trigger a new PENDING alert
    res4 = asyncio.run(
        evaluate_loop_alert_lifecycle(
            user_id=user_id,
            lat=39.9990,
            lng=116.3290,
            timestamp=base + timedelta(seconds=80),
            loop_evidence=loop_ev,
        )
    )
    assert res4.action == "ALERT_TRIGGERED"
    assert res4.active_alert_id is not None
    assert res4.active_alert_id != alert_1

    alerts = client.get(f"/api/alerts/user/{user_id}").json()
    assert len(alerts) == 2
    by_id = {a["alert_id"]: a for a in alerts}
    assert by_id[alert_1]["status"] == "DISMISSED_SAFE"
    assert by_id[res4.active_alert_id]["status"] == "PENDING"


def test_dismissed_group_separation_alert_not_recreated_until_reunification(client: TestClient):
    """Dismissed group-separation alert stays suppressed until reunification, then allows a new episode."""
    patient_id = "sep_dismiss_ep_patient"
    _grant_consent(client, patient_id)
    _seed_companion_session(patient_id, 12.9716, 77.5946)
    base = datetime.now(timezone.utc) - timedelta(seconds=30)

    # Confirm separation (2 readings > 50m away)
    asyncio.run(
        evaluate_group_separation(
            patient_id=patient_id,
            patient_lat=12.9740,
            patient_lng=77.5946,
            patient_accuracy_m=5.0,
            patient_timestamp=base,
        )
    )
    res2 = asyncio.run(
        evaluate_group_separation(
            patient_id=patient_id,
            patient_lat=12.9742,
            patient_lng=77.5946,
            patient_accuracy_m=5.0,
            patient_timestamp=base + timedelta(seconds=2),
        )
    )
    assert res2.action == "ALERT_TRIGGERED"
    alert_1 = res2.alert_id

    d1 = client.post(f"/api/alerts/{alert_1}/dismiss")
    assert d1.status_code == 200
    assert d1.json()["status"] == "dismissed"

    # Continued separation in same episode MUST NOT recreate alert
    with patch("app.state_machines.group_separation.push_alert_update", new_callable=AsyncMock) as mock_push:
        res3 = asyncio.run(
            evaluate_group_separation(
                patient_id=patient_id,
                patient_lat=12.9748,
                patient_lng=77.5946,
                patient_accuracy_m=5.0,
                patient_timestamp=base + timedelta(seconds=4),
            )
        )
        assert res3.status == "SEPARATED"
        assert res3.action == "NONE"
        assert res3.alert_id == alert_1
        mock_push.assert_not_awaited()

    # Genuine reunification (2 united readings) ends episode without overwriting DISMISSED_SAFE
    asyncio.run(
        evaluate_group_separation(
            patient_id=patient_id,
            patient_lat=12.9716,
            patient_lng=77.5946,
            patient_accuracy_m=5.0,
            patient_timestamp=base + timedelta(seconds=6),
        )
    )
    res_uni2 = asyncio.run(
        evaluate_group_separation(
            patient_id=patient_id,
            patient_lat=12.9716,
            patient_lng=77.5946,
            patient_accuracy_m=5.0,
            patient_timestamp=base + timedelta(seconds=8),
        )
    )
    assert res_uni2.status == "WITH_COMPANION"
    assert res_uni2.action == "NONE"

    # New separation episode -> creates a fresh alert
    asyncio.run(
        evaluate_group_separation(
            patient_id=patient_id,
            patient_lat=12.9745,
            patient_lng=77.5946,
            patient_accuracy_m=5.0,
            patient_timestamp=base + timedelta(seconds=10),
        )
    )
    res_new = asyncio.run(
        evaluate_group_separation(
            patient_id=patient_id,
            patient_lat=12.9749,
            patient_lng=77.5946,
            patient_accuracy_m=5.0,
            patient_timestamp=base + timedelta(seconds=12),
        )
    )
    assert res_new.status == "SEPARATED"
    assert res_new.action == "ALERT_TRIGGERED"
    assert res_new.alert_id is not None
    assert res_new.alert_id != alert_1

    alerts = client.get(f"/api/alerts/user/{patient_id}").json()
    assert len(alerts) == 2
    by_id = {a["alert_id"]: a for a in alerts}
    assert by_id[alert_1]["status"] == "DISMISSED_SAFE"
    assert by_id[res_new.alert_id]["status"] == "PENDING"


def test_loop_auto_resolved_websocket_preserves_authoritative_zone_id():
    """General loop ALERT_RESOLVED WebSocket payload must preserve original zone_id without masking."""
    user_id = "loop_ws_zone_user"
    t1 = datetime(2026, 10, 15, 17, 0, 0, tzinfo=timezone.utc)
    t2 = t1 + timedelta(seconds=20)
    loop_ev = {"is_looping": True, "pattern": "PERSISTENT_LOOP"}
    transit_ev = {"is_looping": False, "pattern": "PROGRESSIVE_TRANSIT"}

    async def _run():
        with patch("app.state_machines.loop_lifecycle.push_alert_update", new_callable=AsyncMock) as mock_push:
            r1 = await evaluate_loop_alert_lifecycle(
                user_id=user_id, lat=39.98, lng=116.31, timestamp=t1, loop_evidence=loop_ev
            )
            assert r1.action == "ALERT_TRIGGERED"
            assert mock_push.await_args_list[0].args[1]["zone_id"] == "loop_detection"

            r2 = await evaluate_loop_alert_lifecycle(
                user_id=user_id, lat=39.99, lng=116.32, timestamp=t2, loop_evidence=transit_ev
            )
            assert r2.action == "ALERT_RESOLVED"
            resolved_ws = mock_push.await_args_list[1].args[1]
            assert resolved_ws["status"] == "AUTO_RESOLVED"
            assert resolved_ws["zone_id"] == "loop_detection"

    asyncio.run(_run())
