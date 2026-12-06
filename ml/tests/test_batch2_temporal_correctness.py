"""Batch 2 regression tests for segment-isolated, chronological dataset construction."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ml.src.risk import RiskConfig
from ml.src.run_risk_pipeline import (
    build_known_cohort_splits,
    process_trajectory_windows,
)


def _baseline_fixture() -> dict:
    return {
        "mean_speed_mps": {"median": 2.0, "robust_scale": 0.5, "p95": 4.0},
        "tortuosity_index": {"median": 1.1, "robust_scale": 0.2, "p95": 2.0},
        "entropy_directional": {"median": 1.5, "robust_scale": 0.3, "p95": 2.5},
        "turn_frequency": {"median": 0.05, "robust_scale": 0.02, "p95": 0.15},
        "loop_metric": {"median": 0.1, "robust_scale": 0.05, "p95": 0.5},
        "pacing_tendency": {"median": 0.05, "robust_scale": 0.02, "p95": 0.2},
        "straight_line_displacement_m": {"median": 200.0, "robust_scale": 50.0, "p95": 400.0},
        "path_distance_m": {"median": 240.0, "robust_scale": 50.0, "p95": 450.0},
    }


def _make_window_row(
    *,
    user_id: str,
    trajectory_id: str,
    segment_id: str,
    window_index: int,
    start_time: str,
    end_time: str,
    mean_speed_mps: float = 2.0,
    entropy_directional: float = 1.5,
) -> dict:
    return {
        "window_id": f"{segment_id}_w{window_index:04d}",
        "user_id": user_id,
        "trajectory_id": trajectory_id,
        "segment_id": segment_id,
        "window_index": window_index,
        "start_time": pd.Timestamp(start_time),
        "end_time": pd.Timestamp(end_time),
        "mean_speed_mps": mean_speed_mps,
        "speed_std_dev": 0.3,
        "path_distance_m": 240.0,
        "straight_line_displacement_m": 200.0,
        "tortuosity_index": 1.1,
        "entropy_directional": entropy_directional,
        "turn_frequency": 0.05,
        "loop_metric": 0.1,
        "pacing_tendency": 0.05,
        "heading_variability": 0.2,
        "point_count": 20,
        "temporal_span_sec": 120.0,
        "is_kinematically_evaluable": True,
    }


def _assert_records_equal(recs_a: list[dict], recs_b: list[dict]) -> None:
    assert len(recs_a) == len(recs_b)
    for ra, rb in zip(recs_a, recs_b):
        assert ra.keys() == rb.keys()
        for k in ra:
            va, vb = ra[k], rb[k]
            if isinstance(va, float) and math.isnan(va):
                assert isinstance(vb, float) and math.isnan(vb), f"Mismatch NaN for {k}: {va} vs {vb}"
            else:
                assert va == vb, f"Mismatch for {k}: {va} vs {vb}"


def test_multi_segment_interleaved_nonlexical_order_isolates_lags_and_targets():
    """Verify that multi-segment trajectories order segments chronologically (not lexically),
    reset lag features at every segment boundary, and never leak future targets across segments.
    """
    cfg = RiskConfig(horizons_sec=(120, 360))
    baseline = _baseline_fixture()
    u_ctx = {"trip_count": 5, "cold_start_status": "WARM"}

    # Earlier segment has lexically LARGER segment_id ("s_zeta" > "s_alpha")
    # Later segment ("s_alpha") has extreme outliers in w0 and w1 that previously leaked into s_zeta.
    rows = [
        # Earlier segment: 08:00 -> 08:06 (3 windows, all normal)
        _make_window_row(
            user_id="u1",
            trajectory_id="traj_multi",
            segment_id="traj_multi_s_zeta",
            window_index=0,
            start_time="2008-10-23T08:00:00Z",
            end_time="2008-10-23T08:02:00Z",
            mean_speed_mps=1.5,
        ),
        _make_window_row(
            user_id="u1",
            trajectory_id="traj_multi",
            segment_id="traj_multi_s_zeta",
            window_index=1,
            start_time="2008-10-23T08:02:00Z",
            end_time="2008-10-23T08:04:00Z",
            mean_speed_mps=2.0,
        ),
        _make_window_row(
            user_id="u1",
            trajectory_id="traj_multi",
            segment_id="traj_multi_s_zeta",
            window_index=2,
            start_time="2008-10-23T08:04:00Z",
            end_time="2008-10-23T08:06:00Z",
            mean_speed_mps=2.5,
        ),
        # Later segment: 09:00 -> 09:06 (3 windows; w0 & w1 are extreme speed outliers)
        _make_window_row(
            user_id="u1",
            trajectory_id="traj_multi",
            segment_id="traj_multi_s_alpha",
            window_index=0,
            start_time="2008-10-23T09:00:00Z",
            end_time="2008-10-23T09:02:00Z",
            mean_speed_mps=20.0,
        ),
        _make_window_row(
            user_id="u1",
            trajectory_id="traj_multi",
            segment_id="traj_multi_s_alpha",
            window_index=1,
            start_time="2008-10-23T09:02:00Z",
            end_time="2008-10-23T09:04:00Z",
            mean_speed_mps=30.0,
        ),
        _make_window_row(
            user_id="u1",
            trajectory_id="traj_multi",
            segment_id="traj_multi_s_alpha",
            window_index=2,
            start_time="2008-10-23T09:04:00Z",
            end_time="2008-10-23T09:06:00Z",
            mean_speed_mps=2.2,
        ),
    ]

    # Interleave rows from both segments in reverse chronological order
    interleaved_df = pd.DataFrame([rows[4], rows[2], rows[3], rows[0], rows[5], rows[1]])
    records = process_trajectory_windows(interleaved_df, baseline, u_ctx, cfg)

    assert [(r["segment_id"], r["window_index"]) for r in records] == [
        ("traj_multi_s_zeta", 0),
        ("traj_multi_s_zeta", 1),
        ("traj_multi_s_zeta", 2),
        ("traj_multi_s_alpha", 0),
        ("traj_multi_s_alpha", 1),
        ("traj_multi_s_alpha", 2),
    ]

    # Exact intra-segment lag assertions (boundary w0s must have NaN lags)
    assert math.isnan(records[0]["delta_mean_speed_mps"])
    assert records[1]["delta_mean_speed_mps"] == pytest.approx(0.5)   # 2.0 - 1.5
    assert records[2]["delta_mean_speed_mps"] == pytest.approx(0.5)   # 2.5 - 2.0
    assert math.isnan(records[3]["delta_mean_speed_mps"])             # s_alpha w0 must NOT see s_zeta!
    assert records[4]["delta_mean_speed_mps"] == pytest.approx(10.0)  # 30.0 - 20.0
    assert records[5]["delta_mean_speed_mps"] == pytest.approx(-27.8) # 2.2 - 30.0

    # Exact intra-segment future target assertions:
    # Earlier s_zeta must NOT see later s_alpha outliers, and missing-horizon tails stay NaN.
    assert records[0]["target_120s"] == 0.0   # s_zeta w1 is normal (2.0), NOT s_alpha w1 (30.0)
    assert math.isnan(records[0]["target_360s"])  # s_zeta ends after 240s post-w0
    assert records[1]["target_120s"] == 0.0   # s_zeta w2 is normal (2.5)
    assert math.isnan(records[1]["target_360s"])
    assert math.isnan(records[2]["target_120s"])  # s_zeta terminates at w2 -> must NOT see s_alpha w0/w1
    assert math.isnan(records[2]["target_360s"])

    # Later s_alpha targets stay self-contained
    assert records[3]["target_120s"] == 1.0   # s_alpha w1 is outlier (30.0)
    assert math.isnan(records[3]["target_360s"])  # s_alpha ends after 240s post-w0
    assert records[4]["target_120s"] == 0.0   # s_alpha w2 is normal (2.2)
    assert math.isnan(records[4]["target_360s"])
    assert math.isnan(records[5]["target_120s"])
    assert math.isnan(records[5]["target_360s"])


def test_multiple_trajectories_and_shuffled_row_determinism():
    """Verify multi-trajectory isolation and bit-identical determinism across shuffled input row orders."""
    cfg = RiskConfig(horizons_sec=(120,))
    baseline = _baseline_fixture()
    u_ctx = {"trip_count": 3, "cold_start_status": "WARM"}

    rows = [
        _make_window_row(
            user_id="u1",
            trajectory_id="traj_late",
            segment_id="traj_late_s000",
            window_index=0,
            start_time="2008-10-23T12:00:00Z",
            end_time="2008-10-23T12:02:00Z",
            mean_speed_mps=15.0,
        ),
        _make_window_row(
            user_id="u1",
            trajectory_id="traj_early",
            segment_id="traj_early_s000",
            window_index=0,
            start_time="2008-10-23T07:00:00Z",
            end_time="2008-10-23T07:02:00Z",
            mean_speed_mps=2.0,
        ),
        _make_window_row(
            user_id="u1",
            trajectory_id="traj_early",
            segment_id="traj_early_s000",
            window_index=1,
            start_time="2008-10-23T07:02:00Z",
            end_time="2008-10-23T07:04:00Z",
            mean_speed_mps=2.1,
        ),
    ]

    canonical_df = pd.DataFrame([rows[1], rows[2], rows[0]])
    expected = process_trajectory_windows(canonical_df, baseline, u_ctx, cfg)

    assert [r["trajectory_id"] for r in expected] == ["traj_early", "traj_early", "traj_late"]
    assert math.isnan(expected[0]["delta_mean_speed_mps"])
    assert expected[0]["target_120s"] == 0.0
    assert math.isnan(expected[1]["target_120s"])
    assert math.isnan(expected[2]["delta_mean_speed_mps"])  # Must NOT lag from traj_early

    for seed in (7, 42, 99):
        shuffled_df = canonical_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        got = process_trajectory_windows(shuffled_df, baseline, u_ctx, cfg)
        _assert_records_equal(expected, got)


def test_single_segment_trajectory_preserves_existing_behavior():
    """Verify single-segment trajectories produce exact expected lags and horizon targets."""
    cfg = RiskConfig(horizons_sec=(120, 360, 600, 840))
    baseline = _baseline_fixture()
    u_ctx = {"trip_count": 4, "cold_start_status": "WARM"}

    speeds = [2.0, 2.5, 2.2, 12.0, 2.0]  # w3 is speed outlier
    rows = [
        _make_window_row(
            user_id="u_single",
            trajectory_id="traj_single",
            segment_id="traj_single_s000",
            window_index=idx,
            start_time=f"2008-10-23T08:{idx * 2:02d}:00Z",
            end_time=f"2008-10-23T08:{(idx + 1) * 2:02d}:00Z",
            mean_speed_mps=sp,
        )
        for idx, sp in enumerate(speeds)
    ]
    records = process_trajectory_windows(pd.DataFrame(rows), baseline, u_ctx, cfg)
    assert len(records) == 5

    # Lags
    assert math.isnan(records[0]["delta_mean_speed_mps"])
    assert records[1]["delta_mean_speed_mps"] == pytest.approx(0.5)
    assert records[2]["delta_mean_speed_mps"] == pytest.approx(-0.3)
    assert records[3]["delta_mean_speed_mps"] == pytest.approx(9.8)
    assert records[4]["delta_mean_speed_mps"] == pytest.approx(-10.0)

    # 120s & 360s targets
    assert [records[i]["target_120s"] for i in range(4)] == [0.0, 0.0, 1.0, 0.0]
    assert math.isnan(records[4]["target_120s"])
    assert records[0]["target_360s"] == 1.0  # covers w1, w2, w3 (outlier)
    assert records[1]["target_360s"] == 1.0  # covers w2, w3 (outlier), w4
    for i in (2, 3, 4):
        assert math.isnan(records[i]["target_360s"])
    for r in records:
        assert math.isnan(r["target_600s"])
        assert math.isnan(r["target_840s"])


def test_explicit_errors_for_missing_duplicate_or_inconsistent_timestamps():
    """Verify missing, reversed, duplicate, and overlapping segment timestamps fail loudly."""
    cfg = RiskConfig(horizons_sec=(120,))
    baseline = _baseline_fixture()
    u_ctx = {"trip_count": 2, "cold_start_status": "WARM"}

    valid_row = _make_window_row(
        user_id="u_err",
        trajectory_id="t_err",
        segment_id="t_err_s0",
        window_index=0,
        start_time="2008-10-23T08:00:00Z",
        end_time="2008-10-23T08:02:00Z",
    )

    # 1. Missing / NaT start_time
    bad_missing = dict(valid_row, start_time=pd.NaT)
    with pytest.raises(ValueError, match="Missing timestamp"):
        process_trajectory_windows(pd.DataFrame([bad_missing]), baseline, u_ctx, cfg)

    # 2. end_time < start_time
    bad_reversed = dict(valid_row, end_time=pd.Timestamp("2008-10-23T07:59:00Z"))
    with pytest.raises(ValueError, match="end_time < start_time"):
        process_trajectory_windows(pd.DataFrame([bad_reversed]), baseline, u_ctx, cfg)

    # 3. Duplicate start_time within same segment
    dup_ts_row = _make_window_row(
        user_id="u_err",
        trajectory_id="t_err",
        segment_id="t_err_s0",
        window_index=1,
        start_time="2008-10-23T08:00:00Z",
        end_time="2008-10-23T08:02:00Z",
    )
    with pytest.raises(ValueError, match="Duplicate start_time"):
        process_trajectory_windows(pd.DataFrame([valid_row, dup_ts_row]), baseline, u_ctx, cfg)

    # 4. Timestamp order contradicts window_index order within same segment
    inconsistent_idx_row = _make_window_row(
        user_id="u_err",
        trajectory_id="t_err",
        segment_id="t_err_s0",
        window_index=0,
        start_time="2008-10-23T08:02:00Z",
        end_time="2008-10-23T08:04:00Z",
    )
    first_with_higher_idx = dict(valid_row, window_index=1)
    with pytest.raises(ValueError, match="Inconsistent or duplicate window_index"):
        process_trajectory_windows(pd.DataFrame([first_with_higher_idx, inconsistent_idx_row]), baseline, u_ctx, cfg)

    # 5. Overlapping segments inside same trajectory
    seg_overlap = _make_window_row(
        user_id="u_err",
        trajectory_id="t_err",
        segment_id="t_err_s1",
        window_index=0,
        start_time="2008-10-23T08:01:00Z",
        end_time="2008-10-23T08:03:00Z",
    )
    with pytest.raises(ValueError, match="Overlapping or duplicate segment timestamps"):
        process_trajectory_windows(pd.DataFrame([valid_row, seg_overlap]), baseline, u_ctx, cfg)


def test_build_known_cohort_splits_preserves_split_boundaries_and_segment_isolation():
    """Verify cohort split construction preserves user/trajectory splits and isolates segments."""
    cfg = RiskConfig(min_warmup_trips=1, horizons_sec=(120,))
    rows = []
    # Build 4 chronological trajectories for user u1; trajectory 1 (train) has 2 segments.
    for t_idx in range(4):
        day = 20 + t_idx
        traj_id = f"u1_t{t_idx}"
        rows.append(
            _make_window_row(
                user_id="u1",
                trajectory_id=traj_id,
                segment_id=f"{traj_id}_s0",
                window_index=0,
                start_time=f"2008-10-{day}T08:00:00Z",
                end_time=f"2008-10-{day}T08:02:00Z",
                mean_speed_mps=2.0,
            )
        )
        rows.append(
            _make_window_row(
                user_id="u1",
                trajectory_id=traj_id,
                segment_id=f"{traj_id}_s0",
                window_index=1,
                start_time=f"2008-10-{day}T08:02:00Z",
                end_time=f"2008-10-{day}T08:04:00Z",
                mean_speed_mps=2.5,
            )
        )
        if t_idx == 1:
            rows.append(
                _make_window_row(
                    user_id="u1",
                    trajectory_id=traj_id,
                    segment_id=f"{traj_id}_s1",
                    window_index=0,
                    start_time=f"2008-10-{day}T10:00:00Z",
                    end_time=f"2008-10-{day}T10:02:00Z",
                    mean_speed_mps=3.0,
                )
            )

    train_df, val_df, test_df, _ = build_known_cohort_splits(pd.DataFrame(rows), ["u1"], cfg)

    assert set(train_df["trajectory_id"]) == {"u1_t1"}
    assert set(val_df["trajectory_id"]) == {"u1_t2"}
    assert set(test_df["trajectory_id"]) == {"u1_t3"}

    # Segment s1 w0 in u1_t1 must have NaN delta_mean_speed_mps
    s1_rows = train_df[train_df["segment_id"] == "u1_t1_s1"]
    assert len(s1_rows) == 1
    assert math.isnan(s1_rows.iloc[0]["delta_mean_speed_mps"])
