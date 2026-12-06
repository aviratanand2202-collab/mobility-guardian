"""Batch 3 regression tests verifying live streaming window parity with training."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from ml.src.features import FeatureConfig, extract_features_from_dataframe
from ml.src.inference import RiskInferenceEngine
from ml.src.risk import RiskConfig, extract_prediction_features
from ml.src.run_risk_pipeline import process_trajectory_windows
from ml.src.trajectory import SegmentationConfig, segment_and_window_dataframe


@pytest.fixture(scope="module")
def engine():
    return RiskInferenceEngine()


def _reset_stream(engine: RiskInferenceEngine, uid: str) -> None:
    for d in (
        engine.point_buffers,
        engine.window_histories,
        engine.prediction_histories,
        engine.last_risk_outputs,
        engine.trajectory_history_buffers,
        engine.user_segment_indices,
        engine.segment_start_timestamps,
        engine.last_valid_timestamps,
    ):
        d.pop(uid, None)


def _write_synthetic_plt(tmp_path, name: str, pts: list[tuple[str, float, float]]):
    plt_path = tmp_path / f"{name}.plt"
    header = [
        "Geolife trajectory",
        "WGS 84",
        "Altitude is in Feet",
        "Reserved 3",
        "0,2,255,MyTrack,0,0,2,8421376",
        "0",
    ]
    rows = []
    for ts, lat, lng in pts:
        t = pd.Timestamp(ts).tz_convert("UTC")
        rows.append(f"{lat:.6f},{lng:.6f},0,100,0.0,{t.strftime('%Y-%m-%d')},{t.strftime('%H:%M:%S')}")
    plt_path.write_text("\n".join(header + rows) + "\n", encoding="utf-8")
    return plt_path


def _pkt(
    uid: str,
    ts: str,
    lat: float,
    lng: float,
    speed: float = 1.2,
    acc: float = 4.0,
) -> dict:
    return {
        "user_id": uid,
        "timestamp": ts,
        "location": {"lat": lat, "lng": lng, "altitude_m": 40.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": acc,
            "speed_mps": speed,
            "heading_deg": 45.0,
            "battery_pct": 85,
        },
        "signal_status": {"state": "VALID"},
    }


def _train_windows_and_model_features(
    uid: str,
    pts: list[tuple[str, float, float]],
    engine: RiskInferenceEngine,
) -> tuple[pd.DataFrame, list[dict]]:
    df = pd.DataFrame(
        [
            {
                "user_id": uid,
                "trajectory_id": f"{uid}_traj",
                "timestamp": pd.Timestamp(ts),
                "subsecond_seq": 0,
                "latitude": lat,
                "longitude": lng,
            }
            for ts, lat, lng in pts
        ]
    )
    seg_win_df, _, _, _ = segment_and_window_dataframe(df, SegmentationConfig())
    feat_df = extract_features_from_dataframe(seg_win_df, FeatureConfig())
    recs = process_trajectory_windows(
        feat_df,
        engine.population_baseline,
        {"trip_count": 0, "cold_start_status": "COLD_START"},
        engine.risk_cfg,
    )
    return feat_df, recs


# --- 1. Exact 120s boundaries, no boundary duplication, and full numerical parity ---


def test_live_exact_120s_boundaries_no_duplication_and_feature_parity(engine):
    uid = "batch3_exact_120_parity"
    _reset_stream(engine, uid)

    t0 = pd.Timestamp("2026-10-11T12:00:00Z")
    pts = [
        ((t0 + pd.Timedelta(seconds=i * 30)).isoformat(), 39.9800 + i * 0.0005, 116.3100 + i * 0.0005)
        for i in range(9)  # t = 0, 30, 60, 90, 120, 150, 180, 210, 240
    ]

    train_feat_df, train_recs = _train_windows_and_model_features(uid, pts, engine)
    # Training produces k=0 [0,30,60,90], k=1 [120,150,180,210], and open trailing k=2 [240]
    train_closed = train_feat_df[train_feat_df["point_count"] >= 3].reset_index(drop=True)
    assert len(train_closed) == 2

    live_outputs = [engine.predict_telemetry_reading(_pkt(uid, ts, la, ln)) for ts, la, ln in pts]

    # First 4 points (0..90s) accumulate inside k=0 before any window is closed;
    # t=120s closes k=0 (w_0); t=150..210s carry forward w_0 while accumulating k=1;
    # t=240s closes k=1 (w_1).
    for i in (0, 1, 2, 3):
        assert live_outputs[i]["trigger_state"]["calibrated_probability"] is None
    assert live_outputs[4]["trigger_state"]["calibrated_probability"] is not None
    assert live_outputs[4]["metadata"]["window_id"] == f"{uid}_w_0"
    for i in (5, 6, 7):
        assert live_outputs[i]["metadata"]["window_id"] == f"{uid}_w_0"
    assert live_outputs[8]["trigger_state"]["calibrated_probability"] is not None
    assert live_outputs[8]["metadata"]["window_id"] == f"{uid}_w_1"

    hist = engine.window_histories[uid]
    assert len(hist) == 2

    for idx in (0, 1):
        lw = hist[idx]
        tr = train_closed.iloc[idx]
        assert lw["window_index"] == int(tr["window_index"]) == idx
        assert lw["point_count"] == int(tr["point_count"]) == 4  # No boundary point duplication
        assert lw["temporal_span_sec"] == pytest.approx(float(tr["temporal_span_sec"]), abs=1e-9)
        assert lw["temporal_span_sec"] == pytest.approx(90.0)
        assert pd.Timestamp(lw["start_time"]) == pd.Timestamp(tr["start_time"])
        assert pd.Timestamp(lw["end_time"]) == pd.Timestamp(tr["end_time"])

        # Compare all extracted model features in exact model schema order
        prev_lw = hist[idx - 1] if idx > 0 else None
        live_feats = extract_prediction_features(
            curr_window=lw,
            prev_window=prev_lw,
            baselines=engine.population_baseline,
            user_context={"trip_count": 0, "cold_start_status": "COLD_START"},
            config=engine.risk_cfg,
        )
        train_row = train_recs[idx]
        for fname in engine.feature_names:
            lv = live_feats[fname]
            tv = train_row[fname]
            if pd.isna(tv):
                assert pd.isna(lv), f"Feature {fname} mismatch at w{idx}: live={lv} vs train=NaN"
            else:
                assert float(lv) == pytest.approx(float(tv), abs=1e-12), (
                    f"Feature {fname} mismatch at w{idx}: live={lv} vs train={tv}"
                )


# --- 2. 600s sparse telemetry sequence & irregular sampling ---


def test_live_sparse_600s_sequence_does_not_form_giant_window(engine):
    uid = "batch3_sparse_600s"
    _reset_stream(engine, uid)

    t0 = pd.Timestamp("2026-10-11T12:00:00Z")
    for idx, sec in enumerate([0, 250, 500]):
        out = engine.predict_telemetry_reading(
            _pkt(
                uid,
                (t0 + pd.Timedelta(seconds=sec)).isoformat(),
                39.9800 + idx * 0.001,
                116.3100 + idx * 0.001,
            )
        )
        assert out["decision_state"] == "INSUFFICIENT_EVIDENCE"
        assert out["trigger_state"]["status"] == "ACCUMULATING_WINDOW"
        assert out["trigger_state"]["calibrated_probability"] is None
        assert out["kinematic_features"]["points_accumulated"] == 1
        assert out["kinematic_features"]["buffer_duration_sec"] == 0.0

    assert len(engine.window_histories.get(uid, [])) == 0


def test_live_irregular_sampling_follows_segment_grid_and_resets_stale_lag(engine):
    uid = "batch3_irregular_grid"
    _reset_stream(engine, uid)

    t0 = pd.Timestamp("2026-10-11T12:00:00Z")
    # k=0: [0, 15, 70, 110] (4 pts -> closes at 145s with window_index=0)
    # k=1: [145] (1 pt -> sparse, retires at 250s without emitting)
    # k=2: [250, 290, 340] (3 pts -> closes at 360s with window_index=2; lag skipped cleanly)
    offsets = [0, 15, 70, 110, 145, 250, 290, 340, 360]
    pts = [
        ((t0 + pd.Timedelta(seconds=s)).isoformat(), 39.9800 + i * 0.0005, 116.3100 + i * 0.0005)
        for i, s in enumerate(offsets)
    ]

    train_feat_df, _ = _train_windows_and_model_features(uid, pts, engine)
    train_eval = train_feat_df[train_feat_df["point_count"] >= 3].reset_index(drop=True)
    assert train_eval["window_index"].tolist() == [0, 2]

    outs = [engine.predict_telemetry_reading(_pkt(uid, ts, la, ln)) for ts, la, ln in pts]
    assert outs[4]["trigger_state"]["calibrated_probability"] is not None  # closes k=0 at 145s
    assert outs[5]["trigger_state"]["calibrated_probability"] is None      # retires sparse k=1 at 250s
    assert outs[8]["trigger_state"]["calibrated_probability"] is not None  # closes k=2 at 360s

    hist = engine.window_histories[uid]
    assert [w["window_index"] for w in hist] == [0, 2]
    assert [w["point_count"] for w in hist] == [4, 3]
    assert hist[0]["temporal_span_sec"] == pytest.approx(float(train_eval.iloc[0]["temporal_span_sec"]))
    assert hist[1]["temporal_span_sec"] == pytest.approx(float(train_eval.iloc[1]["temporal_span_sec"]))

    # Missing k=1 means k=2 uses prev_window=None in live streaming (no cross-gap lag delta)
    feats_k2 = extract_prediction_features(
        curr_window=hist[1],
        prev_window=None,
        baselines=engine.population_baseline,
        user_context={"trip_count": 0, "cold_start_status": "COLD_START"},
        config=engine.risk_cfg,
    )
    assert math.isnan(feats_k2["delta_mean_speed_mps"])


# --- 3. Gaps below, equal to, and above 300s & segment resets ---


@pytest.mark.parametrize(
    "gap_sec,expect_new_segment",
    [
        (299, False),
        (300, False),
        (301, True),
    ],
)
def test_live_300s_gap_boundary_matches_segmentation_config(engine, gap_sec, expect_new_segment):
    uid = f"batch3_gap_{gap_sec}"
    _reset_stream(engine, uid)

    t0 = pd.Timestamp("2026-10-11T12:00:00Z")
    # Three points at 0s, 20s, 40s in bucket k=0, then jump by gap_sec after t=40s
    t_jump = t0 + pd.Timedelta(seconds=40 + gap_sec)
    pts = [
        (t0.isoformat(), 39.9800, 116.3100),
        ((t0 + pd.Timedelta(seconds=20)).isoformat(), 39.9803, 116.3103),
        ((t0 + pd.Timedelta(seconds=40)).isoformat(), 39.9806, 116.3106),
        (t_jump.isoformat(), 39.9820, 116.3120),
    ]
    out_jump = [engine.predict_telemetry_reading(_pkt(uid, ts, la, ln)) for ts, la, ln in pts][-1]

    if expect_new_segment:
        assert engine.user_segment_indices.get(uid, 0) == 1
        assert engine.segment_start_timestamps[uid] == t_jump
        assert out_jump["decision_state"] == "INSUFFICIENT_EVIDENCE"
        assert out_jump["trigger_state"]["status"] == "ACCUMULATING_WINDOW"
        assert out_jump["trigger_state"]["calibrated_probability"] is None
        assert out_jump["kinematic_features"]["points_accumulated"] == 1
        assert engine.last_risk_outputs.get(uid) is None
        # Evaluable outgoing trailing bucket k=0 [0, 20, 40] is flushed cleanly on gap split
        assert len(engine.window_histories.get(uid, [])) == 1
        assert engine.window_histories[uid][0]["segment_id"] == f"{uid}_stream_s0"
        assert engine.window_histories[uid][0]["window_index"] == 0
        assert engine.window_histories[uid][0]["is_full_window"] is False
        assert engine.window_histories[uid][0]["point_count"] == 3
        assert engine.window_histories[uid][0]["latitude"] == pytest.approx(39.9806)
        assert engine.window_histories[uid][0]["longitude"] == pytest.approx(116.3106)
        assert len(engine.prediction_histories.get(uid, [])) == 1
        assert engine.prediction_histories[uid][0]["trigger_state"]["calibrated_probability"] is not None
    else:
        assert engine.user_segment_indices.get(uid, 0) == 0
        # t_jump (339s or 340s -> k=2) closes same-segment bucket k=0 [0, 20, 40]
        assert len(engine.window_histories[uid]) == 1
        assert engine.window_histories[uid][0]["window_index"] == 0
        assert engine.window_histories[uid][0]["is_full_window"] is True
        assert engine.window_histories[uid][0]["point_count"] == 3
        assert out_jump["metadata"]["segment_id"] == f"{uid}_stream_s0"
        assert out_jump["trigger_state"]["calibrated_probability"] is not None


def test_live_segment_reset_restarts_window_index_and_lag_history(engine):
    uid = "batch3_seg_reset_parity"
    _reset_stream(engine, uid)

    t0 = pd.Timestamp("2026-10-11T12:00:00Z")
    # Segment 0: k=0 [0, 30, 60, 90] closed at 120s
    for i in range(5):
        engine.predict_telemetry_reading(
            _pkt(uid, (t0 + pd.Timedelta(seconds=i * 30)).isoformat(), 39.98 + i * 0.0005, 116.31 + i * 0.0005)
        )
    assert len(engine.window_histories[uid]) == 1
    assert engine.window_histories[uid][0]["window_index"] == 0

    # Gap > 300s starts Segment 1 at 12:10:00Z (t=600s); send 2 full windows [0..90], [120..210] closed at 240s
    t1 = t0 + pd.Timedelta(seconds=600)
    seg1_outs = []
    for i in range(9):
        seg1_outs.append(
            engine.predict_telemetry_reading(
                _pkt(uid, (t1 + pd.Timedelta(seconds=i * 30)).isoformat(), 40.00 + i * 0.001, 116.35 + i * 0.001)
            )
        )

    assert seg1_outs[0]["decision_state"] == "INSUFFICIENT_EVIDENCE"
    assert engine.user_segment_indices[uid] == 1
    hist = engine.window_histories[uid]
    assert len(hist) == 3
    assert [(w["segment_id"], w["window_index"]) for w in hist] == [
        (f"{uid}_stream_s0", 0),
        (f"{uid}_stream_s1", 0),
        (f"{uid}_stream_s1", 1),
    ]
    assert len({w["window_id"] for w in hist}) == 3


# --- 4. Missing/degraded GPS isolation alongside 120s windowing ---


def test_live_missing_and_degraded_gps_never_pollute_120s_window_buffers(engine):
    uid = "batch3_missing_degraded_isolation"
    _reset_stream(engine, uid)

    t0 = pd.Timestamp("2026-10-11T12:00:00Z")
    # Valid pt 0 at 0s, invalid NaN pt at 20s, degraded absent-GPS pt at 40s, valid pts at 60s, 80s, 120s
    engine.predict_telemetry_reading(_pkt(uid, t0.isoformat(), 39.9800, 116.3100))
    out_nan = engine.predict_telemetry_reading(_pkt(uid, (t0 + pd.Timedelta(seconds=20)).isoformat(), math.nan, 116.31))
    assert out_nan["decision_state"] == "INSUFFICIENT_EVIDENCE"
    assert len(engine.point_buffers[uid]) == 1

    out_deg = engine.predict_telemetry_reading(
        {
            "user_id": uid,
            "timestamp": (t0 + pd.Timedelta(seconds=40)).isoformat(),
            "location": {},
            "signal_status": {"state": "DEGRADED_SIGNAL"},
            "imu_metrics": {"step_count_since_last_gps": 80, "net_displacement_m": 55.0},
        }
    )
    assert out_deg["risk_tier"] == "CRITICAL"
    assert out_deg["polling_tier"] == 3
    assert out_deg["location"] is None
    assert len(engine.point_buffers[uid]) == 1  # Degraded absent-GPS did not enter VALID point buffer

    engine.predict_telemetry_reading(_pkt(uid, (t0 + pd.Timedelta(seconds=60)).isoformat(), 39.9805, 116.3105))
    engine.predict_telemetry_reading(_pkt(uid, (t0 + pd.Timedelta(seconds=80)).isoformat(), 39.9810, 116.3110))
    out_close = engine.predict_telemetry_reading(_pkt(uid, (t0 + pd.Timedelta(seconds=120)).isoformat(), 39.9815, 116.3115))

    assert out_close["trigger_state"]["calibrated_probability"] is not None
    assert engine.window_histories[uid][0]["point_count"] == 3
    assert engine.window_histories[uid][0]["window_index"] == 0
    json.dumps(out_close, allow_nan=False)


# --- 5. Gap-triggered previous-segment trailing bucket finalization (Scenarios A-H) ---


@pytest.mark.parametrize(
    "case_id,times_sec,expected_pts,expected_span",
    [
        ("A_3pts_t0_30_60", [0, 30, 60, 400], 3, 60.0),
        ("B_4pts_t0_30_60_90", [0, 30, 60, 90, 400], 4, 90.0),
    ],
)
def test_live_gap_flushes_evaluable_trailing_bucket_with_offline_and_plt_parity(
    engine, tmp_path, case_id, times_sec, expected_pts, expected_span
):
    """Scenarios A & B: 3- and 4-point evaluable trailing buckets are finalized on >300s gap
    with exact 49-feature parity against training extraction and predict_plt_trajectory()."""
    uid = f"batch3_flush_{case_id}"
    _reset_stream(engine, uid)

    t0 = pd.Timestamp("2026-10-11T12:00:00Z")
    pts = [
        ((t0 + pd.Timedelta(seconds=s)).isoformat(), 39.9800 + i * 0.0005, 116.3100 + i * 0.0005)
        for i, s in enumerate(times_sec)
    ]

    train_feat_df, train_recs = _train_windows_and_model_features(uid, pts, engine)
    s0_train = train_feat_df[train_feat_df["segment_id"].str.endswith("_s000")].iloc[0]
    assert int(s0_train["point_count"]) == expected_pts
    assert bool(s0_train["is_kinematically_evaluable"]) is True

    plt_path = _write_synthetic_plt(tmp_path, uid, pts)
    plt_preds = engine.predict_plt_trajectory(plt_path, user_id=uid, user_context={"trip_count": 0, "cold_start_status": "COLD_START"})
    assert len(plt_preds) == 1  # s0 trailing bucket is evaluated; s1 has only 1 point

    live_outs = [engine.predict_telemetry_reading(_pkt(uid, ts, la, ln)) for ts, la, ln in pts]
    gap_out = live_outs[-1]

    # Public contract: gap-triggering packet starts new segment s1 cleanly as ACCUMULATING_WINDOW
    assert gap_out["decision_state"] == "INSUFFICIENT_EVIDENCE"
    assert gap_out["trigger_state"]["status"] == "ACCUMULATING_WINDOW"
    assert gap_out["trigger_state"]["calibrated_probability"] is None
    assert gap_out["kinematic_features"]["points_accumulated"] == 1
    assert engine.last_risk_outputs.get(uid) is None
    assert engine.user_segment_indices[uid] == 1

    # Flushed outgoing bucket is persisted with exact old-segment identity and metadata
    hist = engine.window_histories[uid]
    preds = engine.prediction_histories[uid]
    assert len(hist) == 1
    assert len(preds) == 1
    lw = hist[0]
    lp = preds[0]
    assert lw["segment_id"] == f"{uid}_stream_s0"
    assert lw["window_index"] == int(s0_train["window_index"]) == 0
    assert lw["is_full_window"] is False
    assert lw["point_count"] == expected_pts
    assert lw["temporal_span_sec"] == pytest.approx(expected_span)
    assert pd.Timestamp(lw["start_time"]) == pd.Timestamp(s0_train["start_time"])
    assert pd.Timestamp(lw["end_time"]) == pd.Timestamp(s0_train["end_time"])

    # Exact 49-feature parity vs training
    live_feats = extract_prediction_features(
        curr_window=lw,
        prev_window=None,
        baselines=engine.population_baseline,
        user_context={"trip_count": 0, "cold_start_status": "COLD_START"},
        config=engine.risk_cfg,
    )
    for fname in engine.feature_names:
        lv = live_feats[fname]
        tv = train_recs[0][fname]
        if pd.isna(tv):
            assert pd.isna(lv), f"{case_id} feature {fname} mismatch"
        else:
            assert float(lv) == pytest.approx(float(tv), abs=1e-12), f"{case_id} feature {fname} mismatch"

    # Exact score/probability parity vs predict_plt_trajectory()
    assert lp["metadata"]["window_index"] == 0
    assert lp["metadata"]["segment_id"] == f"{uid}_stream_s0"
    assert lp["trigger_state"]["raw_probability"] == pytest.approx(
        plt_preds[0]["trigger_state"]["raw_probability"], abs=1e-12
    )
    assert lp["trigger_state"]["calibrated_probability"] == pytest.approx(
        plt_preds[0]["trigger_state"]["calibrated_probability"], abs=1e-12
    )
    assert lp["risk_score"] == pytest.approx(plt_preds[0]["risk_score"], abs=1e-12)
    assert lp["risk_tier"] == plt_preds[0]["risk_tier"]


@pytest.mark.parametrize(
    "case_id,times_sec,same_coords",
    [
        ("C_2pts_t0_30_gap400", [0, 30, 400], False),
        ("E_3pts_stationary_t0_3_6_gap400", [0, 3, 6, 400], True),
    ],
)
def test_live_gap_retires_insufficient_or_nonevaluable_trailing_bucket_without_ml_prediction(
    engine, case_id, times_sec, same_coords
):
    """Scenarios C & E: 2-point sparse and 3-point non-evaluable stationary tails emit no ML prediction
    and start the new segment cleanly on gap > 300s."""
    uid = f"batch3_noflush_{case_id}"
    _reset_stream(engine, uid)

    t0 = pd.Timestamp("2026-10-11T12:00:00Z")
    n_pre = len(times_sec) - 1
    pts = []
    for i, s in enumerate(times_sec):
        if same_coords and i < n_pre:
            lat, lng = 39.9800, 116.3100
        else:
            lat, lng = 39.9800 + i * 0.0005, 116.3100 + i * 0.0005
        pts.append(((t0 + pd.Timedelta(seconds=s)).isoformat(), lat, lng))

    live_outs = [engine.predict_telemetry_reading(_pkt(uid, ts, la, ln)) for ts, la, ln in pts]
    gap_out = live_outs[-1]

    assert gap_out["decision_state"] == "INSUFFICIENT_EVIDENCE"
    assert gap_out["trigger_state"]["status"] == "ACCUMULATING_WINDOW"
    assert gap_out["trigger_state"]["calibrated_probability"] is None
    assert engine.user_segment_indices[uid] == 1
    assert engine.last_risk_outputs.get(uid) is None
    assert len(engine.window_histories.get(uid, [])) == 0
    assert len(engine.prediction_histories.get(uid, [])) == 0


def test_live_gap_flushes_partial_w1_after_closed_w0_preserving_lag_and_isolating_new_segment(
    engine, tmp_path
):
    """Scenarios D & F: closed w0 + partial evaluable w1 flushed on >300s gap preserves w0->w1 lag,
    matches offline/PLT features & predictions, and isolates new segment s1 at window_index 0."""
    uid = "batch3_scenario_df"
    _reset_stream(engine, uid)

    t0 = pd.Timestamp("2026-10-11T12:00:00Z")
    # Segment 0: w0 [0,30,60,90], w1 [120,150,180]
    # Segment 1 (>300s gap): [520,550,580,610] closed at 640s -> s1_w0
    times_sec = [0, 30, 60, 90, 120, 150, 180, 520, 550, 580, 610, 640]
    pts = []
    for i, s in enumerate(times_sec):
        if s < 500:
            pts.append(((t0 + pd.Timedelta(seconds=s)).isoformat(), 39.9800 + i * 0.0004, 116.3100 + i * 0.0004))
        else:
            j = i - 7
            pts.append(((t0 + pd.Timedelta(seconds=s)).isoformat(), 40.0200 + j * 0.0012, 116.3600 + j * 0.0012))

    train_feat_df, train_recs = _train_windows_and_model_features(uid, pts, engine)
    eval_train = train_feat_df[train_feat_df["point_count"] >= 3].reset_index(drop=True)
    eval_recs = [r for r in train_recs if r["point_count"] >= 3]
    assert len(eval_train) == 3  # s0_w0, s0_w1, s1_w0

    plt_path = _write_synthetic_plt(tmp_path, uid, pts)
    plt_preds = engine.predict_plt_trajectory(
        plt_path, user_id=uid, user_context={"trip_count": 0, "cold_start_status": "COLD_START"}
    )
    assert len(plt_preds) == 3

    outs = [engine.predict_telemetry_reading(_pkt(uid, ts, la, ln)) for ts, la, ln in pts]

    # At incoming gap tick t=520 (index 7): s1 accumulates cleanly with cleared last_risk_outputs
    gap_out = outs[7]
    assert gap_out["decision_state"] == "INSUFFICIENT_EVIDENCE"
    assert gap_out["trigger_state"]["status"] == "ACCUMULATING_WINDOW"
    assert engine.last_risk_outputs.get(uid) is not None  # set only later at t=640 (s1_w0 close)

    # Check intermediate s1 ticks (indices 8, 9, 10) BEFORE s1_w0 closes do NOT carry s0 risk:
    for idx in (8, 9, 10):
        assert outs[idx]["decision_state"] == "INSUFFICIENT_EVIDENCE"
        assert outs[idx]["trigger_state"]["status"] == "ACCUMULATING_WINDOW"
        assert outs[idx]["trigger_state"]["calibrated_probability"] is None

    hist = engine.window_histories[uid]
    preds = engine.prediction_histories[uid]
    assert len(hist) == 3
    assert len(preds) == 3
    assert [(w["segment_id"], w["window_index"], w["is_full_window"]) for w in hist] == [
        (f"{uid}_stream_s0", 0, True),
        (f"{uid}_stream_s0", 1, False),
        (f"{uid}_stream_s1", 0, True),
    ]

    # Exact 49-feature & calibrated probability parity across s0_w0, gap-flushed s0_w1 (with lag!), and s1_w0
    for idx in range(3):
        lw = hist[idx]
        tr = eval_recs[idx]
        prev_lw = hist[idx - 1] if (idx == 1) else None
        live_feats = extract_prediction_features(
            curr_window=lw,
            prev_window=prev_lw,
            baselines=engine.population_baseline,
            user_context={"trip_count": 0, "cold_start_status": "COLD_START"},
            config=engine.risk_cfg,
        )
        if idx == 1:
            assert not pd.isna(live_feats["delta_mean_speed_mps"])  # s0_w1 keeps w0->w1 lag
        if idx == 2:
            assert pd.isna(live_feats["delta_mean_speed_mps"])  # s1_w0 has NO cross-segment lag

        for fname in engine.feature_names:
            lv = live_feats[fname]
            tv = tr[fname]
            if pd.isna(tv):
                assert pd.isna(lv), f"Window {idx} feature {fname} mismatch"
            else:
                assert float(lv) == pytest.approx(float(tv), abs=1e-12), f"Window {idx} feature {fname} mismatch"

        assert preds[idx]["trigger_state"]["calibrated_probability"] == pytest.approx(
            plt_preds[idx]["trigger_state"]["calibrated_probability"], abs=1e-12
        )
        assert preds[idx]["risk_score"] == pytest.approx(plt_preds[idx]["risk_score"], abs=1e-12)


def test_live_gap_flush_uses_old_bucket_final_coordinates_and_safe_area_not_gap_packet(engine):
    """Scenario G: flushed old-segment features, location, and geospatial context use ONLY
    the old bucket's final observation, never the incoming gap packet."""
    uid = "batch3_scenario_g_coords"
    _reset_stream(engine, uid)

    t0 = pd.Timestamp("2026-10-11T12:00:00Z")
    # Safe area centered strictly on s0's location (39.98, 116.31), radius 200m
    safe_area = {"type": "circle", "name": "Old Segment Zone", "center": [39.9800, 116.3100], "radius_m": 200.0}

    old_pts = [
        (t0.isoformat(), 39.9800, 116.3100),
        ((t0 + pd.Timedelta(seconds=30)).isoformat(), 39.9802, 116.3102),
        ((t0 + pd.Timedelta(seconds=60)).isoformat(), 39.9805, 116.3105),
    ]
    for ts, la, ln in old_pts:
        engine.predict_telemetry_reading(_pkt(uid, ts, la, ln), safe_area=safe_area)

    # Gap packet lands kilometers away (OUTSIDE safe area) at t=400s
    gap_out = engine.predict_telemetry_reading(
        _pkt(uid, (t0 + pd.Timedelta(seconds=400)).isoformat(), 40.0500, 116.4000),
        safe_area=safe_area,
    )

    assert gap_out["location"] == {"lat": pytest.approx(40.0500), "lng": pytest.approx(116.4000)}
    assert gap_out["safe_area_state"] == "OUTSIDE_SAFE_AREA"

    flushed_win = engine.window_histories[uid][0]
    flushed_pred = engine.prediction_histories[uid][0]
    assert flushed_win["latitude"] == pytest.approx(39.9805)
    assert flushed_win["longitude"] == pytest.approx(116.3105)
    assert flushed_pred["location"] == {"lat": pytest.approx(39.9805), "lng": pytest.approx(116.3105)}
    assert flushed_pred["timestamp"] == (t0 + pd.Timedelta(seconds=60)).isoformat()
    assert flushed_pred["safe_area_state"] == "INSIDE_SAFE_AREA"
