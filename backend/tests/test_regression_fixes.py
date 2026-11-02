"""
Comprehensive Regression Test Suite for Mobility Guardian Demo Pipeline Fixes.

Validates the 10 specific safety and behavioral regression criteria:
1. Fresh timestamp generation when historical telemetry > 300s old.
2. Timestamp continuity when previous scenario ended recently (<= 300s).
3. Scenario 1 trajectory does NOT classify as LAPPING (classifies as NORMAL; loop_metric < 0.05).
4. Operational risk scoring across 2-minute epoch boundary yields identical scores (zero jump).
5. Looping inside safe zone produces action == "LOOP_SUPPRESSED" and creates zero alerts.
6. Looping outside safe zone creates alert with zone_id == "loop_detection".
7. Scenario 3 exercise (v = 1.45 m/s, HR 125 BPM) is EXERTION_CONCORDANT and does not corroborate risk.
8. Scenario 5 persistence gate holds on Window 1 (consecutive_windows = 1 < 2, un-escalated).
9. Scenario 6 dual escalation to CRITICAL 85.0 on Window 2 with physiological corroboration.
10. Scenario 4 geofence breach (BREACHED) triggers Tier 3 CRITICAL alert after 2 fixes past 215m.

Strictly Isolated: All database interactions use in-memory SQLite (sqlite+aiosqlite:///:memory:).
No changes to test_app.db, no external network calls, no model artifact modifications.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone, timedelta
import math
from unittest.mock import patch
import pytest

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.db import Base, SafeZoneRow, AlertRecordRow
from app.models import (
    Location,
    PDRTierState,
    RiskTier,
    SensorMetrics,
    SignalState,
    SignalStatus,
    TelemetryPayload,
    WearableMetrics,
)
from app.services.mock_risk_engine import compute_risk
from app.state_machines import geofence_boundary, loop_lifecycle
from app.state_machines.behavioral_escalation import (
    evaluate_behavioral_escalation,
    get_or_create_behavioral_state,
    reset_behavioral_state,
)
from ml.src.behavior import BehaviorConfig, classify_behavior_dataframe
from ml.src.features import FeatureConfig, compute_window_features_dict
from ml.src.heart_rate import evaluate_heart_rate
from ml.src.loop_detection import LoopDetectorConfig, PersistentLoopDetector
from scripts.demo_runner import (
    HOME_A_CENTER_LAT,
    HOME_A_CENTER_LNG,
    HOME_A_RADIUS_M,
    SCENARIOS,
    calculate_scenario_start_time,
    distance_between_m,
    generate_scenario_1_normal,
    generate_scenario_3_exercise,
    lat_lng_offset,
)


# ==============================================================================
# Helper for Ephemeral In-Memory Database
# ==============================================================================

async def _create_in_memory_sessionmaker():
    """Create a pristine, in-memory SQLite sessionmaker bound to the active event loop."""
    test_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)


# ==============================================================================
# 1. Fresh Timestamp Generation (> 300s Gap)
# ==============================================================================

def test_01_stale_telemetry_initiates_fresh_session():
    """Historical telemetry older than 300s (e.g. 68 hours ago) must initiate a fresh session anchored ~5s before transmission."""
    now_utc = datetime(2026, 11, 2, 12, 0, 0, tzinfo=timezone.utc)
    stale_ts = now_utc - timedelta(hours=68)

    with patch("scripts.demo_runner.fetch_latest_timestamp", return_value=stale_ts):
        spec = SCENARIOS[1]  # 65 points, 1.9s step -> 121.6s
        start_time = calculate_scenario_start_time("http://mock-backend", spec, now_utc)

        expected_start = now_utc - timedelta(seconds=5.0)

        assert start_time == expected_start, "Start time must be anchored ~5s before transmission, ignoring stale timestamp"
        assert start_time < now_utc, "Starting telemetry fix must remain in the past"


# ==============================================================================
# 2. Timestamp Continuity (<= 300s Gap)
# ==============================================================================

def test_02_recent_telemetry_maintains_continuity():
    """Recent telemetry within 300s must chain sequentially at latest_ts + 2.0s."""
    now_utc = datetime(2026, 11, 2, 12, 0, 0, tzinfo=timezone.utc)
    recent_ts = now_utc - timedelta(seconds=150.0)

    with patch("scripts.demo_runner.fetch_latest_timestamp", return_value=recent_ts):
        spec = SCENARIOS[1]  # duration 121.6s
        start_time = calculate_scenario_start_time("http://mock-backend", spec, now_utc)

        assert start_time == recent_ts + timedelta(seconds=2.0)
        final_fix = start_time + timedelta(seconds=(spec.num_points - 1) * spec.step_seconds)
        assert final_fix < now_utc, "Continuity run must finish strictly before now_utc"


# ==============================================================================
# 3. Scenario 1 Directed Walk ML Classification (NORMAL, Not LAPPING)
# ==============================================================================

def test_03_scenario_1_trajectory_normal_classification():
    """Scenario 1 trajectory must stay comfortably inside Home A (< 130m) and classify as NORMAL (not LAPPING)."""
    pts = generate_scenario_1_normal()
    assert len(pts) == 65

    # 1. Geodesic distance verification
    for idx, pt in enumerate(pts):
        dist = distance_between_m(HOME_A_CENTER_LAT, HOME_A_CENTER_LNG, pt.lat, pt.lng)
        assert dist < HOME_A_RADIUS_M, f"Point {idx} exited Home A: {dist:.1f}m >= 200m"
        assert dist < 130.0, f"Point {idx} unexpectedly far from home center: {dist:.1f}m"

    # 2. Spatial feature extraction & loop metric verification
    base_ts = pd.to_datetime("2026-11-02T10:00:00Z")
    df_points = []
    for i, pt in enumerate(pts):
        df_points.append({
            "latitude": pt.lat,
            "longitude": pt.lng,
            "timestamp": base_ts + pd.Timedelta(seconds=i * 1.9),
            "speed_mps": pt.speed_mps,
            "heading_deg": pt.heading_deg,
        })
    df = pd.DataFrame(df_points)
    dt_series = (df["timestamp"] - df["timestamp"].shift(1)).dt.total_seconds().fillna(0.0)

    feats = compute_window_features_dict(
        "win-scen-1", "patient_A", "traj-1", "seg-1", 0, True,
        df["latitude"].to_numpy(dtype=np.float64),
        df["longitude"].to_numpy(dtype=np.float64),
        df["timestamp"].to_numpy(),
        dt_series.to_numpy(dtype=np.float64),
        FeatureConfig(),
    )

    loop_metric = feats.get("loop_metric", 1.0)
    assert loop_metric < 0.05, f"Scenario 1 loop_metric ({loop_metric}) exceeds 0.05 threshold"

    # 3. Behavioral classification: must be NORMAL (not LAPPING, not PACING)
    bdf = classify_behavior_dataframe(pd.DataFrame([feats]), BehaviorConfig())
    behavior_class = bdf["behavior_class"].iloc[0]
    assert behavior_class == "NORMAL", f"Scenario 1 misclassified as {behavior_class}"

    # 4. Persistent loop detector verification
    ld = PersistentLoopDetector(LoopDetectorConfig())
    loop_ev = ld.evaluate_points(df_points)
    assert loop_ev.is_looping is False, "Scenario 1 falsely flagged as is_looping=True"


# ==============================================================================
# 4. Mock Risk Engine 2-Minute Epoch Invariance (Zero Score Jump)
# ==============================================================================

def test_04_mock_risk_engine_epoch_boundary_invariance():
    """Operational risk score must depend only on speed and accuracy, with zero jump across 2-min epoch boundaries."""
    # Speed 0.95 m/s, accuracy 3.8m -> expected deterministic score: 10.0 + (0.95 * 8.0) = 17.6 (QUIESCENT)
    ts_before_rollover = datetime(2026, 11, 2, 8, 59, 58, tzinfo=timezone.utc)
    ts_after_rollover = datetime(2026, 11, 2, 9, 0, 2, tzinfo=timezone.utc)

    payload_before = TelemetryPayload(
        user_id="patient_A",
        timestamp=ts_before_rollover,
        location=Location(lat=HOME_A_CENTER_LAT, lng=HOME_A_CENTER_LNG),
        sensor_metrics=SensorMetrics(speed_mps=0.95, horizontal_accuracy_m=3.8, heading_deg=55.0, battery_pct=90),
        signal_status=SignalStatus(state=SignalState.VALID),
    )
    payload_after = TelemetryPayload(
        user_id="patient_A",
        timestamp=ts_after_rollover,
        location=Location(lat=HOME_A_CENTER_LAT, lng=HOME_A_CENTER_LNG),
        sensor_metrics=SensorMetrics(speed_mps=0.95, horizontal_accuracy_m=3.8, heading_deg=55.0, battery_pct=90),
        signal_status=SignalStatus(state=SignalState.VALID),
    )

    out_before = compute_risk(payload_before)
    out_after = compute_risk(payload_after)

    assert out_before.risk_score == 17.6
    assert out_after.risk_score == 17.6
    assert out_before.risk_score == out_after.risk_score, "Score jump detected across epoch boundary!"
    assert out_before.risk_tier == RiskTier.QUIESCENT
    assert out_after.risk_tier == RiskTier.QUIESCENT


# ==============================================================================
# 5. Safe-Zone Loop Alert Suppression
# ==============================================================================

def test_05_looping_inside_safe_zone_suppressed():
    """Looping inside designated safe zone must be suppressed (action == 'LOOP_SUPPRESSED', 0 alerts)."""
    async def _run():
        sessionmaker = await _create_in_memory_sessionmaker()
        with patch.object(loop_lifecycle, "async_session", sessionmaker):
            now_utc = datetime(2026, 11, 2, 12, 0, 0, tzinfo=timezone.utc)
            result = await loop_lifecycle.evaluate_loop_alert_lifecycle(
                user_id="patient_A",
                lat=HOME_A_CENTER_LAT,
                lng=HOME_A_CENTER_LNG,
                timestamp=now_utc,
                loop_evidence={"is_looping": True, "pattern": "CIRCULAR_GARDEN"},
                is_inside_safe_zone=True,
            )

            assert result.action == "LOOP_SUPPRESSED"
            assert result.active_alert_id is None
            assert "suppressed inside designated safe zone" in result.message

    asyncio.run(_run())


# ==============================================================================
# 6. Out-of-Bounds Loop Alert Tagging
# ==============================================================================

def test_06_looping_outside_safe_zone_triggers_tagged_alert():
    """Looping outside safe zone must trigger an alert tagged with zone_id == 'loop_detection'."""
    async def _run():
        sessionmaker = await _create_in_memory_sessionmaker()
        with patch.object(loop_lifecycle, "async_session", sessionmaker):
            now_utc = datetime(2026, 11, 2, 12, 0, 0, tzinfo=timezone.utc)
            result = await loop_lifecycle.evaluate_loop_alert_lifecycle(
                user_id="patient_B",
                lat=39.95,
                lng=116.45,
                timestamp=now_utc,
                loop_evidence={"is_looping": True, "pattern": "PACING"},
                is_inside_safe_zone=False,
            )

            assert result.action == "ALERT_TRIGGERED"
            assert result.active_alert_id is not None

            # Verify DB record has zone_id = 'loop_detection'
            async with sessionmaker() as session:
                stmt = select(AlertRecordRow).where(AlertRecordRow.alert_id == result.active_alert_id)
                alert_row = (await session.execute(stmt)).scalar_one()
                assert alert_row.zone_id == "loop_detection"

    asyncio.run(_run())


# ==============================================================================
# 7. Scenario 3 Exercise Negative Control (Exertion Concordant)
# ==============================================================================

def test_07_scenario_3_exercise_exertion_concordance():
    """Exercise with elevated speed (1.45 m/s) and tachycardia (125 BPM) is EXERTION_CONCORDANT (no corroboration)."""
    now_utc = datetime(2026, 11, 2, 12, 0, 0, tzinfo=timezone.utc)
    reading = {
        "heart_rate_bpm": 125,
        "wear_state": "ON_WRIST",
        "sensor_status": "SIMULATED_EXERTION",
        "timestamp": now_utc,
    }
    baseline = (72.0, 4.0, 100)  # Mean 72 BPM, std 4 BPM

    ev = evaluate_heart_rate(
        reading=reading,
        current_speed_mps=1.45,
        baseline=baseline,
        current_timestamp=now_utc,
    )

    assert ev.response_pattern == "EXERTION_CONCORDANT"
    assert ev.is_corroborating_risk is False, "Exercise tachycardia must NOT corroborate suspicious risk"
    assert "Expected cardiovascular exertion response" in ev.reason


# ==============================================================================
# 8. Scenario 5 Persistence Gate Holds on Window 1
# ==============================================================================

def test_08_scenario_5_persistence_gate_holds_window_1():
    """Window 1 pacing without prior anomaly increments counter to 1 but remains un-escalated."""
    user_id = "patient_B_test_gate"
    reset_behavioral_state(user_id)

    now_utc = datetime(2026, 11, 2, 12, 0, 0, tzinfo=timezone.utc)
    payload = TelemetryPayload(
        user_id=user_id,
        timestamp=now_utc,
        location=Location(lat=39.95, lng=116.45),
        sensor_metrics=SensorMetrics(speed_mps=0.40, horizontal_accuracy_m=3.5, heading_deg=90.0, battery_pct=90),
        signal_status=SignalStatus(state=SignalState.VALID),
    )

    ml_eval_win1 = {
        "engine_status": "ACTIVE",
        "evidence_status": "WINDOW_EVALUATED",
        "window_id": "window-1-pacing",
        "safe_area_state": "OUTSIDE_SAFE_AREA",
        "behavioral_indicator": "PACING",
        "behavioral_confidence": 0.88,
        "heart_rate_evidence": {
            "is_corroborating_risk": False,
            "current_hr_bpm": 74,
            "z_score": 0.5,
        },
    }

    is_escalated, explanation = evaluate_behavioral_escalation(payload, ml_eval_win1)

    assert is_escalated is False, "Single window of pacing must NOT escalate operational risk"
    assert explanation is None

    state = get_or_create_behavioral_state(user_id)
    assert state.consecutive_anomalous_windows == 1
    assert state.is_escalated is False


# ==============================================================================
# 9. Scenario 6 Dual Escalation on Window 2 with HR Corroboration
# ==============================================================================

def test_09_scenario_6_dual_escalation_window_2_hr_corroboration():
    """Window 2 pacing sustained with physiological corroboration (HR 108, z=+11.33) triggers CRITICAL 85.0."""
    user_id = "patient_B_test_dual"
    reset_behavioral_state(user_id)

    # Window 1: Pacing without HR elevation
    t1 = datetime(2026, 11, 2, 12, 0, 0, tzinfo=timezone.utc)
    p1 = TelemetryPayload(
        user_id=user_id,
        timestamp=t1,
        location=Location(lat=39.95, lng=116.45),
        sensor_metrics=SensorMetrics(speed_mps=0.40, horizontal_accuracy_m=3.5, heading_deg=90.0, battery_pct=90),
        signal_status=SignalStatus(state=SignalState.VALID),
    )
    evaluate_behavioral_escalation(p1, {
        "engine_status": "ACTIVE",
        "evidence_status": "WINDOW_EVALUATED",
        "window_id": "win-1",
        "safe_area_state": "OUTSIDE_SAFE_AREA",
        "behavioral_indicator": "PACING",
        "behavioral_confidence": 0.88,
        "heart_rate_evidence": {"is_corroborating_risk": False},
    })

    # Window 2: Pacing sustained with physiological corroboration
    t2 = t1 + timedelta(seconds=122.0)
    p2 = TelemetryPayload(
        user_id=user_id,
        timestamp=t2,
        location=Location(lat=39.95, lng=116.45),
        sensor_metrics=SensorMetrics(speed_mps=0.40, horizontal_accuracy_m=3.5, heading_deg=90.0, battery_pct=90),
        signal_status=SignalStatus(state=SignalState.VALID),
    )
    is_escalated, explanation = evaluate_behavioral_escalation(p2, {
        "engine_status": "ACTIVE",
        "evidence_status": "WINDOW_EVALUATED",
        "window_id": "win-2",
        "safe_area_state": "OUTSIDE_SAFE_AREA",
        "behavioral_indicator": "PACING",
        "behavioral_confidence": 0.90,
        "heart_rate_evidence": {
            "is_corroborating_risk": True,
            "current_hr_bpm": 108,
            "z_score": 11.33,
        },
    })

    assert is_escalated is True, "Sustained pacing + HR corroboration must escalate"
    state = get_or_create_behavioral_state(user_id)
    assert state.consecutive_anomalous_windows == 2
    assert state.target_tier == RiskTier.CRITICAL
    assert state.target_score == 85.0
    assert "persistent physiological arousal (108 bpm" in explanation


# ==============================================================================
# 10. Scenario 4 Geofence Breach Debouncing & Alert Generation
# ==============================================================================

def test_10_scenario_4_geofence_breach_debouncing_and_alert():
    """Geofence boundary exit requires 2 consecutive fixes past 215m (radius 200m + 15m buffer) to confirm BREACHED."""
    async def _run():
        sessionmaker = await _create_in_memory_sessionmaker()
        with patch.object(geofence_boundary, "async_session", sessionmaker):
            # Configure Home A circular safe zone (radius 200m)
            async with sessionmaker() as session:
                session.add(SafeZoneRow(
                    zone_id="home_a_zone",
                    user_id="patient_A",
                    name="Home A",
                    geometry_type="circle",
                    center_lat=HOME_A_CENTER_LAT,
                    center_lng=HOME_A_CENTER_LNG,
                    radius_m=HOME_A_RADIUS_M,
                    is_enabled=True,
                    created_at=datetime.now(timezone.utc),
                    updated_at=datetime.now(timezone.utc),
                ))
                await session.commit()

            t0 = datetime(2026, 11, 2, 12, 0, 0, tzinfo=timezone.utc)

            # Fix 1: Inside Home A (100m from center)
            lat1, lng1 = lat_lng_offset(HOME_A_CENTER_LAT, HOME_A_CENTER_LNG, 100.0, 0.0)
            res1 = await geofence_boundary.evaluate_patient_geofence_boundaries("patient_A", lat1, lng1, 4.0, t0)
            assert res1.zone_states[0]["state"] == "INSIDE"
            assert len(res1.alerts_triggered) == 0

            # Fix 2: First outside fix past buffer (220m > 215m) -> Debouncing held at EXIT_PENDING
            t1 = t0 + timedelta(seconds=1.9)
            lat2, lng2 = lat_lng_offset(HOME_A_CENTER_LAT, HOME_A_CENTER_LNG, 220.0, 0.0)
            res2 = await geofence_boundary.evaluate_patient_geofence_boundaries("patient_A", lat2, lng2, 4.0, t1)
            assert res2.zone_states[0]["state"] == "EXIT_PENDING", "1st fix outside must be held in EXIT_PENDING"
            assert len(res2.alerts_triggered) == 0, "No alert triggered during debouncing"

            # Fix 3: Second consecutive outside fix past buffer (225m > 215m) -> Confirmed BREACHED, triggers Tier 3 alert
            t2 = t1 + timedelta(seconds=1.9)
            lat3, lng3 = lat_lng_offset(HOME_A_CENTER_LAT, HOME_A_CENTER_LNG, 225.0, 0.0)
            res3 = await geofence_boundary.evaluate_patient_geofence_boundaries("patient_A", lat3, lng3, 4.0, t2)
            assert res3.zone_states[0]["state"] == "BREACHED", "2nd consecutive fix must confirm BREACHED"
            assert len(res3.alerts_triggered) == 1, "Must trigger exactly 1 breach alert"
            assert res3.alerts_triggered[0].alert_tier == 3, "Breach alert must be Tier 3 (CRITICAL)"

    asyncio.run(_run())
