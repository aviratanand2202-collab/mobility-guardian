"""Batch 1 regression tests for inference safety, loop detection guards, and JSON finiteness."""

import json
import math

import numpy as np
import pytest

from ml.src.inference import RiskInferenceEngine
from ml.src.loop_detection import LoopDetectorConfig, PersistentLoopDetector


@pytest.fixture(scope="module")
def engine():
    return RiskInferenceEngine()


def _valid_point(lat: float, lng: float, ts: str, acc: float = 5.0, speed: float = 1.0) -> dict:
    return {
        "latitude": lat,
        "longitude": lng,
        "timestamp": ts,
        "horizontal_accuracy_m": acc,
        "speed_mps": speed,
    }


def _stream_reading(
    user_id: str,
    ts: str,
    lat: float,
    lng: float,
    speed: float = 1.2,
    acc: float = 5.0,
) -> dict:
    return {
        "user_id": user_id,
        "timestamp": ts,
        "location": {"lat": lat, "lng": lng, "altitude_m": 40.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": acc,
            "speed_mps": speed,
            "heading_deg": 90.0,
            "battery_pct": 85,
        },
        "signal_status": {"state": "VALID"},
    }


def _reset_user(engine: RiskInferenceEngine, user_id: str) -> None:
    engine.point_buffers.pop(user_id, None)
    engine.window_histories.pop(user_id, None)
    engine.last_risk_outputs.pop(user_id, None)
    engine.trajectory_history_buffers.pop(user_id, None)
    engine.user_segment_indices.pop(user_id, None)
    engine.segment_start_timestamps.pop(user_id, None)
    engine.last_valid_timestamps.pop(user_id, None)


# --- 1. Loop detector accuracy, range, UTC, and ordering guards ---


def test_loop_detector_filters_negative_and_non_finite_accuracy():
    detector = PersistentLoopDetector(LoopDetectorConfig(min_points=3))
    pts = [
        _valid_point(39.9800, 116.3100, "2026-10-11T12:00:00Z", acc=-5.0),
        _valid_point(39.9802, 116.3102, "2026-10-11T12:01:00Z", acc=math.nan),
        _valid_point(39.9804, 116.3104, "2026-10-11T12:02:00Z", acc=math.inf),
        _valid_point(39.9800, 116.3100, "2026-10-11T12:03:00Z", acc=5.0),
        _valid_point(39.9801, 116.3101, "2026-10-11T12:04:00Z", acc=5.0),
    ]
    ev = detector.evaluate_points(pts)
    assert ev.pattern == "INSUFFICIENT_HISTORY"
    assert "(2 < 3)" in ev.reason
    assert ev.is_looping is False


def test_loop_detector_handles_mixed_timezones_duplicates_and_out_of_order():
    detector = PersistentLoopDetector(LoopDetectorConfig(min_points=3))
    mixed_pts = [
        _valid_point(39.9800, 116.3100, "2026-10-11T12:00:00"),
        _valid_point(39.9800, 116.3100, "2026-10-11T17:30:00+05:30"),  # duplicate instant of 12:00:00Z
        _valid_point(39.9802, 116.3102, "2026-10-11T12:01:00Z"),
        _valid_point(39.9804, 116.3104, "2026-10-11T08:02:00-04:00"),  # 12:02:00Z
    ]
    ev_ok = detector.evaluate_points(mixed_pts)
    assert ev_ok.pattern != "INSUFFICIENT_HISTORY"
    assert ev_ok.duration_sec == 120.0

    out_of_order_pts = mixed_pts + [
        _valid_point(39.9805, 116.3105, "2026-10-11T11:59:00Z"),
    ]
    ev_ooo = detector.evaluate_points(out_of_order_pts)
    assert ev_ooo.pattern == "INSUFFICIENT_HISTORY"
    assert "Out-of-order" in ev_ooo.reason
    assert ev_ooo.is_looping is False


# --- 2. Non-finite probability & tier mapping guards ---


@pytest.mark.parametrize("bad_prob", [math.nan, math.inf, -math.inf, np.nan, -0.01, 1.01, None, True])
def test_map_score_to_tiers_never_returns_critical_on_invalid_prob(engine, bad_prob):
    score, risk_tier, polling_tier = engine.map_score_to_tiers(bad_prob, horizon_sec=120)
    assert score is None
    assert risk_tier == "INSUFFICIENT_EVIDENCE"
    assert polling_tier == 0


@pytest.mark.parametrize("bad_prob", [math.nan, math.inf, -math.inf, -0.01, 1.01])
def test_compute_calibrated_probability_rejects_invalid_probs(engine, bad_prob):
    with pytest.raises(ValueError):
        engine.compute_calibrated_probability(bad_prob, horizon_sec=120)


# --- 3. Non-evaluable window gating & JSON finiteness ---


def test_predict_window_gates_non_evaluable_window_and_sanitizes_nan(engine):
    non_eval_win = {
        "window_id": "non_eval_w0",
        "user_id": "non_eval_user",
        "segment_id": "non_eval_seg0",
        "window_index": 0,
        "start_time": "2026-10-11T12:00:00Z",
        "end_time": "2026-10-11T12:02:00Z",
        "mean_speed_mps": 0.0,
        "tortuosity_index": float("nan"),
        "entropy_directional": float("inf"),
        "straight_line_displacement_m": 0.0,
        "path_distance_m": 0.0,
        "bbox_diagonal_m": 0.0,
        "max_mad_z_score": float("nan"),
        "is_kinematically_evaluable": False,
        "is_full_window": True,
    }
    out = engine.predict_window(non_eval_win, horizon_sec=120)
    assert out["risk_tier"] not in ("SUSPICIOUS", "CRITICAL")
    assert out["risk_tier"] == "QUIESCENT"
    assert out["risk_score"] == 0.0
    assert out["decision_state"] == "INSUFFICIENT_EVIDENCE"
    assert out["trigger_state"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert out["trigger_state"]["calibrated_probability"] is None
    assert out["trigger_state"]["raw_probability"] is None
    assert out["kinematic_features"]["tortuosity_index"] is None
    assert out["kinematic_features"]["entropy_directional"] is None
    assert out["kinematic_features"]["max_mad_z_score"] is None
    json.dumps(out, allow_nan=False)


def test_stationary_streaming_window_stays_insufficient_evidence_and_json_safe(engine):
    uid = "batch1_stationary_user"
    _reset_user(engine, uid)

    engine.predict_telemetry_reading(_stream_reading(uid, "2026-10-11T12:00:00Z", 39.98, 116.31, speed=0.0))
    engine.predict_telemetry_reading(_stream_reading(uid, "2026-10-11T12:00:40Z", 39.98, 116.31, speed=0.0))
    engine.predict_telemetry_reading(_stream_reading(uid, "2026-10-11T12:01:20Z", 39.98, 116.31, speed=0.0))
    out = engine.predict_telemetry_reading(
        _stream_reading(uid, "2026-10-11T12:02:00Z", 39.98, 116.31, speed=0.0)
    )

    assert out["decision_state"] == "INSUFFICIENT_EVIDENCE"
    assert out["risk_tier"] == "QUIESCENT"
    assert out["risk_score"] == 0.0
    assert out["trigger_state"]["calibrated_probability"] is None
    assert len(engine.window_histories[uid]) == 1
    assert engine.window_histories[uid][0]["is_kinematically_evaluable"] is False
    json.dumps(out, allow_nan=False)


# --- 4. Streaming mixed timezone normalization, duplicates, and out-of-order protection ---


def test_streaming_mixed_timezones_and_duplicate_out_of_order_protection(engine):
    uid = "batch1_stream_tz_user"
    _reset_user(engine, uid)

    # Naive UTC, offset UTC+05:30 (=12:01:00Z), and explicit Z (=12:01:30Z, 12:02:10Z)
    r1 = _stream_reading(uid, "2026-10-11T12:00:00", 39.9800, 116.3100)
    out1 = engine.predict_telemetry_reading(r1)
    assert out1["decision_state"] == "INSUFFICIENT_EVIDENCE"

    # Duplicate timestamp expressed in +05:30 (same instant as 12:00:00Z) must be ignored
    r_dup = _stream_reading(uid, "2026-10-11T17:30:00+05:30", 39.9850, 116.3150)
    out_dup = engine.predict_telemetry_reading(r_dup)
    assert out_dup["trigger_state"]["status"] == "IGNORED_DUPLICATE_TIMESTAMP"
    assert out_dup["decision_state"] == "INSUFFICIENT_EVIDENCE"
    assert len(engine.point_buffers[uid]) == 1

    # Out-of-order earlier timestamp must be ignored without corrupting buffer or segment index
    r_ooo = _stream_reading(uid, "2026-10-11T11:50:00Z", 39.9900, 116.3200)
    out_ooo = engine.predict_telemetry_reading(r_ooo)
    assert out_ooo["trigger_state"]["status"] == "IGNORED_OUT_OF_ORDER_TIMESTAMP"
    assert out_ooo["decision_state"] == "INSUFFICIENT_EVIDENCE"
    assert len(engine.point_buffers[uid]) == 1
    assert engine.user_segment_indices.get(uid, 0) == 0

    # Continuing valid chronological readings within bucket 0 + boundary trigger closes bucket 0
    out2 = engine.predict_telemetry_reading(
        _stream_reading(uid, "2026-10-11T17:31:00+05:30", 39.9810, 116.3110)
    )
    assert out2["decision_state"] == "INSUFFICIENT_EVIDENCE"
    engine.predict_telemetry_reading(
        _stream_reading(uid, "2026-10-11T12:01:30Z", 39.9815, 116.3115)
    )
    out3 = engine.predict_telemetry_reading(
        _stream_reading(uid, "2026-10-11T12:02:10Z", 39.9820, 116.3120)
    )
    assert out3["trigger_state"]["calibrated_probability"] is not None
    assert 0.0 <= out3["risk_score"] <= 100.0
    json.dumps(out3, allow_nan=False)


def test_streaming_rejects_nan_location_and_negative_imu_without_fabricating_zero_zero(engine):
    uid = "batch1_invalid_coords"
    _reset_user(engine, uid)

    bad_coord = _stream_reading(uid, "2026-10-11T12:00:00Z", float("nan"), 116.31)
    out_bad = engine.predict_telemetry_reading(bad_coord)
    assert out_bad["decision_state"] == "INSUFFICIENT_EVIDENCE"
    assert out_bad["location"] is None
    assert not engine.point_buffers.get(uid)
    json.dumps(out_bad, allow_nan=False)

    bad_imu = {
        "user_id": uid,
        "timestamp": "2026-10-11T12:01:00Z",
        "location": {"lat": 39.98, "lng": 116.31},
        "sensor_metrics": {"horizontal_accuracy_m": 15.0, "speed_mps": 0.5, "heading_deg": 0.0},
        "signal_status": {"state": "DEGRADED_SIGNAL"},
        "imu_metrics": {"step_count_since_last_gps": 5, "net_displacement_m": -10.0},
    }
    out_imu = engine.predict_telemetry_reading(bad_imu)
    assert out_imu["decision_state"] == "INSUFFICIENT_EVIDENCE"
    assert out_imu["trigger_state"]["status"] == "INVALID_IMU_METRICS"
    json.dumps(out_imu, allow_nan=False)


# --- 5. Fix 1: Rejected vs accepted packets during active persistent looping ---


def _seed_active_loop_user(engine: RiskInferenceEngine, uid: str) -> dict:
    """Send 7 chronological circular points closing Window 0 at 12:02:00Z with active loop evidence."""
    _reset_user(engine, uid)
    coords = [
        (39.9800, 116.3100),
        (39.9804, 116.3100),
        (39.9804, 116.3104),
        (39.9800, 116.3104),
        (39.9800, 116.3100),
        (39.9804, 116.3100),
        (39.9804, 116.3104),
    ]
    last_out = None
    for idx, (la, ln) in enumerate(coords):
        last_out = engine.predict_telemetry_reading(
            _stream_reading(
                uid,
                f"2026-10-11T12:{(idx * 20) // 60:02d}:{(idx * 20) % 60:02d}Z",
                la,
                ln,
                speed=1.2,
                acc=5.0,
            )
        )
    assert last_out is not None
    assert last_out["loop_evidence"]["is_looping"] is True
    return last_out


def test_rejected_packets_during_active_loop_keep_insufficient_evidence_and_no_state_mutation(engine):
    uid = "batch1_fix1_rejected_loop"
    _seed_active_loop_user(engine, uid)

    snap_hist = len(engine.trajectory_history_buffers[uid])
    snap_buf = list(engine.point_buffers[uid])
    snap_win_hist = len(engine.window_histories[uid])
    snap_seg = engine.user_segment_indices.get(uid, 0)
    snap_ts = engine.last_valid_timestamps[uid]
    snap_last_out = engine.last_risk_outputs[uid]

    # 1. Out-of-order packet must stay INSUFFICIENT_EVIDENCE (not inherit PERSISTENT_LOOPING)
    out_ooo = engine.predict_telemetry_reading(
        _stream_reading(uid, "2026-10-11T12:01:00Z", 39.9800, 116.3100)
    )
    assert out_ooo["trigger_state"]["status"] == "IGNORED_OUT_OF_ORDER_TIMESTAMP"
    assert out_ooo["decision_state"] == "INSUFFICIENT_EVIDENCE"
    assert out_ooo["risk_tier"] == "QUIESCENT"
    assert out_ooo["risk_score"] == 0.0

    # 2. Duplicate packet must also stay INSUFFICIENT_EVIDENCE
    out_dup = engine.predict_telemetry_reading(
        _stream_reading(uid, "2026-10-11T12:02:00Z", 39.9804, 116.3104)
    )
    assert out_dup["trigger_state"]["status"] == "IGNORED_DUPLICATE_TIMESTAMP"
    assert out_dup["decision_state"] == "INSUFFICIENT_EVIDENCE"
    assert out_dup["risk_tier"] == "QUIESCENT"
    assert out_dup["risk_score"] == 0.0

    # State invariants unchanged across both rejected readings
    assert len(engine.trajectory_history_buffers[uid]) == snap_hist
    assert engine.point_buffers[uid] == snap_buf
    assert len(engine.window_histories[uid]) == snap_win_hist
    assert engine.user_segment_indices.get(uid, 0) == snap_seg
    assert engine.last_valid_timestamps[uid] == snap_ts
    assert engine.last_risk_outputs[uid] is snap_last_out


def test_accepted_accumulating_and_non_evaluable_window_preserve_valid_loop_detection(engine):
    # 3. Accepted accumulating reading (no prior window risk output in segment) with active loop
    uid_accum = "batch1_fix1_accum_loop"
    _seed_active_loop_user(engine, uid_accum)
    engine.last_risk_outputs.pop(uid_accum, None)
    out_accum = engine.predict_telemetry_reading(
        _stream_reading(uid_accum, "2026-10-11T12:02:20Z", 39.9800, 116.3104, speed=1.2)
    )
    assert out_accum["trigger_state"]["status"] == "ACCUMULATING_WINDOW"
    assert out_accum["loop_evidence"]["is_looping"] is True
    assert out_accum["decision_state"] == "PERSISTENT_LOOPING"

    # 4. Completed stationary non-evaluable window with active loop history (3 points inside [12:02, 12:04))
    uid_noneval = "batch1_fix1_noneval_loop"
    _seed_active_loop_user(engine, uid_noneval)
    engine.predict_telemetry_reading(
        _stream_reading(uid_noneval, "2026-10-11T12:03:00Z", 39.9804, 116.3104, speed=0.0)
    )
    engine.predict_telemetry_reading(
        _stream_reading(uid_noneval, "2026-10-11T12:03:30Z", 39.9804, 116.3104, speed=0.0)
    )
    out_noneval = engine.predict_telemetry_reading(
        _stream_reading(uid_noneval, "2026-10-11T12:04:10Z", 39.9804, 116.3104, speed=0.0)
    )
    assert out_noneval["risk_tier"] == "QUIESCENT"
    assert out_noneval["risk_score"] == 0.0
    assert out_noneval["trigger_state"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert out_noneval["trigger_state"]["calibrated_probability"] is None
    assert out_noneval["metadata"]["evidence_status"] == "INSUFFICIENT_EVIDENCE"
    assert out_noneval["loop_evidence"]["is_looping"] is True
    assert out_noneval["decision_state"] == "PERSISTENT_LOOPING"
    json.dumps(out_noneval, allow_nan=False)


# --- 6. Fix 2: Evaluability normalization & behavioral classifier alignment ---


@pytest.mark.parametrize(
    "raw_eval,expected_evaluable",
    [
        (float("nan"), False),
        (float("inf"), False),
        (float("-inf"), False),
        (None, False),
        (False, False),
        (True, True),
    ],
)
def test_predict_window_normalizes_evaluability_across_ml_and_behavior(
    engine, raw_eval, expected_evaluable
):
    pacing_window = {
        "window_id": "fix2_eval_win",
        "user_id": "fix2_eval_user",
        "segment_id": "fix2_seg_0",
        "window_index": 0,
        "start_time": "2026-10-11T12:00:00Z",
        "end_time": "2026-10-11T12:02:00Z",
        "mean_speed_mps": 1.5,
        "speed_std_dev": 0.25,
        "path_distance_m": 200.0,
        "straight_line_displacement_m": 20.0,
        "bbox_diagonal_m": 50.0,
        "bbox_width_m": 50.0,
        "bbox_height_m": 5.0,
        "path_closure_ratio": 0.9,
        "backtracking_tendency": 0.3,
        "pacing_tendency": 0.4,
        "loop_metric": 0.0,
        "entropy_directional": 0.5,
        "heading_variability": 0.4,
        "turn_frequency": 0.1,
        "heading_change_mean": 1.0,
        "point_count": 30,
        "temporal_span_sec": 120.0,
        "is_kinematically_evaluable": raw_eval,
        "is_full_window": True,
    }
    out = engine.predict_window(pacing_window, horizon_sec=120)
    json.dumps(out, allow_nan=False)

    if expected_evaluable:
        assert out["trigger_state"]["calibrated_probability"] is not None
        assert out["trigger_state"].get("status") != "INSUFFICIENT_EVIDENCE"
        assert out["kinematic_features"]["behavioral_indicator"] == "PACING"
        assert out["kinematic_features"]["behavioral_confidence"] > 0.0
    else:
        assert out["risk_tier"] == "QUIESCENT"
        assert out["risk_score"] == 0.0
        assert out["decision_state"] == "INSUFFICIENT_EVIDENCE"
        assert out["trigger_state"]["status"] == "INSUFFICIENT_EVIDENCE"
        assert out["trigger_state"]["calibrated_probability"] is None
        assert out["kinematic_features"]["behavioral_indicator"] == "INSUFFICIENT_EVIDENCE"
        assert out["kinematic_features"]["behavioral_confidence"] == 0.0


# --- 7. Fix 3 & cleanup: Degraded-signal GPS accuracy vs absent GPS, and no empty state leak ---


@pytest.mark.parametrize("bad_acc", [-5.0, math.nan, math.inf, -math.inf])
def test_degraded_signal_rejects_invalid_accuracy_without_breaking_pdr_or_fabricating_5m(
    engine, bad_acc
):
    uid = f"batch1_fix3_bad_acc_{repr(bad_acc)}"
    _reset_user(engine, uid)

    payload = {
        "user_id": uid,
        "timestamp": "2026-10-11T12:00:00Z",
        "location": {"lat": 39.98, "lng": 116.31},
        "sensor_metrics": {"horizontal_accuracy_m": bad_acc, "speed_mps": 0.5, "heading_deg": 90.0},
        "signal_status": {"state": "DEGRADED_SIGNAL"},
        "imu_metrics": {"step_count_since_last_gps": 80, "net_displacement_m": 55.0},
    }
    out = engine.predict_telemetry_reading(payload)
    assert out["risk_tier"] == "CRITICAL"
    assert out["polling_tier"] == 3
    assert out["trigger_state"]["frozen_reason"] == "DEGRADED_SIGNAL_PDR_FALLBACK"
    assert out["location"] is None
    assert out["kinematic_features"]["gps_status"] == "INVALID_ACCURACY"
    assert not engine.trajectory_history_buffers.get(uid)
    json.dumps(out, allow_nan=False)


def test_degraded_signal_absent_coords_vs_valid_coarse_accuracy_and_rejected_cleanup(engine):
    # Absent GPS coordinates with valid IMU displacement must preserve PDR fallback
    uid_absent = "batch1_fix3_absent_coords"
    _reset_user(engine, uid_absent)
    out_absent = engine.predict_telemetry_reading(
        {
            "user_id": uid_absent,
            "timestamp": "2026-10-11T12:00:00Z",
            "location": {},
            "signal_status": {"state": "DEGRADED_SIGNAL"},
            "imu_metrics": {"step_count_since_last_gps": 80, "net_displacement_m": 55.0},
        }
    )
    assert out_absent["risk_tier"] == "CRITICAL"
    assert out_absent["polling_tier"] == 3
    assert out_absent["trigger_state"]["frozen_reason"] == "DEGRADED_SIGNAL_PDR_FALLBACK"
    assert out_absent["location"] is None
    assert out_absent["kinematic_features"]["gps_status"] == "UNAVAILABLE"
    assert not engine.trajectory_history_buffers.get(uid_absent)

    # Valid coords + valid coarse accuracy (35.0m) preserves actual accuracy in trajectory history
    uid_coarse = "batch1_fix3_valid_coarse"
    _reset_user(engine, uid_coarse)
    out_coarse = engine.predict_telemetry_reading(
        {
            "user_id": uid_coarse,
            "timestamp": "2026-10-11T12:00:00Z",
            "location": {"lat": 39.98, "lng": 116.31},
            "sensor_metrics": {"horizontal_accuracy_m": 35.0, "speed_mps": 0.8, "heading_deg": 180.0},
            "signal_status": {"state": "DEGRADED_SIGNAL"},
            "imu_metrics": {"step_count_since_last_gps": 40, "net_displacement_m": 30.0},
        }
    )
    assert out_coarse["risk_tier"] == "SUSPICIOUS"
    assert out_coarse["polling_tier"] == 2
    assert out_coarse["location"] == {"lat": 39.98, "lng": 116.31}
    assert out_coarse["kinematic_features"]["gps_status"] == "AVAILABLE"
    assert len(engine.trajectory_history_buffers[uid_coarse]) == 1
    assert engine.trajectory_history_buffers[uid_coarse][0]["horizontal_accuracy_m"] == 35.0

    # Rejected reading for unseen user_id must not create empty trajectory_history_buffers entry
    uid_unseen = "batch1_cleanup_unseen_rejected"
    _reset_user(engine, uid_unseen)
    engine.predict_telemetry_reading(
        {
            "user_id": uid_unseen,
            "timestamp": "not-a-timestamp",
            "location": {"lat": 39.98, "lng": 116.31},
            "signal_status": {"state": "VALID"},
        }
    )
    assert uid_unseen not in engine.trajectory_history_buffers
    assert uid_unseen not in engine.point_buffers
    assert uid_unseen not in engine.last_valid_timestamps


# --- 8. Final Batch 1 Fixes: Timestamp monotonicity without auto-reset & no 5m fabrication ---


def test_degraded_absent_gps_preserves_timestamp_monotonicity_with_empty_buffers(engine):
    uid = "batch1_final_fix1_degraded_ts"
    _reset_user(engine, uid)

    # 1. Degraded reading with absent GPS coordinates succeeds and records timestamp
    # while leaving point_buffers, window_histories, last_risk_outputs, trajectory_history_buffers empty
    out_deg = engine.predict_telemetry_reading(
        {
            "user_id": uid,
            "timestamp": "2026-10-11T12:05:00Z",
            "location": {},
            "signal_status": {"state": "DEGRADED_SIGNAL"},
            "imu_metrics": {"step_count_since_last_gps": 50, "net_displacement_m": 30.0},
        }
    )
    assert out_deg["risk_tier"] == "SUSPICIOUS"
    assert out_deg["polling_tier"] == 2
    assert uid in engine.last_valid_timestamps
    assert not engine.point_buffers.get(uid)
    assert not engine.window_histories.get(uid)
    assert not engine.last_risk_outputs.get(uid)
    assert not engine.trajectory_history_buffers.get(uid)

    # 2. Subsequent duplicate reading is rejected despite all other buffers being empty
    out_dup = engine.predict_telemetry_reading(
        _stream_reading(uid, "2026-10-11T17:35:00+05:30", 39.9800, 116.3100)
    )
    assert out_dup["trigger_state"]["status"] == "IGNORED_DUPLICATE_TIMESTAMP"
    assert out_dup["decision_state"] == "INSUFFICIENT_EVIDENCE"

    # 3. Subsequent older reading is rejected despite all other buffers being empty
    out_ooo = engine.predict_telemetry_reading(
        _stream_reading(uid, "2026-10-11T12:00:00Z", 39.9800, 116.3100)
    )
    assert out_ooo["trigger_state"]["status"] == "IGNORED_OUT_OF_ORDER_TIMESTAMP"
    assert out_ooo["decision_state"] == "INSUFFICIENT_EVIDENCE"

    # 4. Subsequent chronological readings still work normally and evaluate a 3-point bucket
    engine.predict_telemetry_reading(_stream_reading(uid, "2026-10-11T12:06:00Z", 39.9800, 116.3100))
    engine.predict_telemetry_reading(_stream_reading(uid, "2026-10-11T12:06:40Z", 39.9805, 116.3105))
    engine.predict_telemetry_reading(_stream_reading(uid, "2026-10-11T12:07:20Z", 39.9810, 116.3110))
    out_eval = engine.predict_telemetry_reading(
        _stream_reading(uid, "2026-10-11T12:08:05Z", 39.9820, 116.3120)
    )
    assert out_eval["trigger_state"]["calibrated_probability"] is not None
    assert 0.0 <= out_eval["risk_score"] <= 100.0

    # 5. Explicit state reset permits a new earlier timestamp
    _reset_user(engine, uid)
    out_new = engine.predict_telemetry_reading(
        _stream_reading(uid, "2026-10-11T11:00:00Z", 39.9800, 116.3100)
    )
    assert out_new["trigger_state"]["status"] == "ACCUMULATING_WINDOW"
    assert out_new["timestamp"] == "2026-10-11T11:00:00+00:00"


def test_degraded_signal_missing_or_none_accuracy_does_not_fabricate_5m_and_preserves_pdr(engine):
    # 1. Missing horizontal_accuracy_m key on DEGRADED_SIGNAL must not fabricate 5.0m
    uid_missing = "batch1_final_fix2_missing_acc_key"
    _reset_user(engine, uid_missing)
    out_missing = engine.predict_telemetry_reading(
        {
            "user_id": uid_missing,
            "timestamp": "2026-10-11T12:00:00Z",
            "location": {"lat": 39.98, "lng": 116.31},
            "sensor_metrics": {"speed_mps": 0.5, "heading_deg": 90.0},
            "signal_status": {"state": "DEGRADED_SIGNAL"},
            "imu_metrics": {"step_count_since_last_gps": 80, "net_displacement_m": 55.0},
        }
    )
    assert out_missing["risk_tier"] == "CRITICAL"
    assert out_missing["polling_tier"] == 3
    assert out_missing["trigger_state"]["frozen_reason"] == "DEGRADED_SIGNAL_PDR_FALLBACK"
    assert out_missing["location"] is None
    assert out_missing["safe_area_state"] == "SAFE_AREA_UNAVAILABLE"
    assert out_missing["familiarity_state"] == "INSUFFICIENT_EVIDENCE"
    assert out_missing["kinematic_features"]["gps_status"] == "MISSING_ACCURACY"
    assert uid_missing not in engine.trajectory_history_buffers
    json.dumps(out_missing, allow_nan=False)

    # 2. Explicit horizontal_accuracy_m: None on DEGRADED_SIGNAL behaves consistently
    uid_none = "batch1_final_fix2_none_acc"
    _reset_user(engine, uid_none)
    out_none = engine.predict_telemetry_reading(
        {
            "user_id": uid_none,
            "timestamp": "2026-10-11T12:00:00Z",
            "location": {"lat": 39.98, "lng": 116.31},
            "sensor_metrics": {"horizontal_accuracy_m": None, "speed_mps": 0.5, "heading_deg": 90.0},
            "signal_status": {"state": "DEGRADED_SIGNAL"},
            "imu_metrics": {"step_count_since_last_gps": 40, "net_displacement_m": 30.0},
        }
    )
    assert out_none["risk_tier"] == "SUSPICIOUS"
    assert out_none["polling_tier"] == 2
    assert out_none["location"] is None
    assert out_none["kinematic_features"]["gps_status"] == "MISSING_ACCURACY"
    assert uid_none not in engine.trajectory_history_buffers
    json.dumps(out_none, allow_nan=False)

    # 3. VALID signal preserves intentional 5.0m default when horizontal_accuracy_m is omitted
    uid_valid = "batch1_final_fix2_valid_default_acc"
    _reset_user(engine, uid_valid)
    out_valid = engine.predict_telemetry_reading(
        {
            "user_id": uid_valid,
            "timestamp": "2026-10-11T12:00:00Z",
            "location": {"lat": 39.98, "lng": 116.31},
            "sensor_metrics": {"speed_mps": 1.2, "heading_deg": 90.0},
            "signal_status": {"state": "VALID"},
        }
    )
    assert out_valid["trigger_state"]["status"] == "ACCUMULATING_WINDOW"
    assert len(engine.trajectory_history_buffers[uid_valid]) == 1
    assert engine.trajectory_history_buffers[uid_valid][0]["horizontal_accuracy_m"] == 5.0
