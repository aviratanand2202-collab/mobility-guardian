"""Batch 4A regression tests for probability, threshold-space, and risk-tier consistency."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from ml.src.decision import EvaluationStatus
from ml.src.inference import InferenceConfig, RiskInferenceEngine
from ml.src.risk import RiskConfig
from ml.src.train_and_serialize_models import train_and_serialize_models


MODEL_FAMILIES = [
    ("xgboost", "xgboost", "ml/models/xgboost"),
    ("xgboost_improved", "xgboost", "ml/models/xgboost_improved"),
    ("lightgbm", "lightgbm", "ml/models/lightgbm"),
    ("random_forest", "random_forest", "ml/models/random_forest"),
]


@pytest.fixture(scope="module")
def engines() -> dict[str, RiskInferenceEngine]:
    return {
        name: RiskInferenceEngine(InferenceConfig(model_dir=mdir, model_type=mtype))
        for name, mtype, mdir in MODEL_FAMILIES
    }


def _sample_window(uid: str = "b4a_user") -> dict:
    return {
        "window_id": f"{uid}_w0",
        "user_id": uid,
        "trajectory_id": f"{uid}_traj",
        "segment_id": f"{uid}_traj_s0",
        "window_index": 0,
        "is_full_window": True,
        "start_time": "2026-10-11T12:00:00Z",
        "end_time": "2026-10-11T12:02:00Z",
        "mean_speed_mps": 1.25,
        "speed_std_dev": 0.2,
        "path_distance_m": 150.0,
        "straight_line_displacement_m": 140.0,
        "tortuosity_index": 1.12,
        "entropy_directional": 1.0,
        "turn_frequency": 0.02,
        "loop_metric": 0.01,
        "pacing_tendency": 0.0,
        "backtracking_tendency": 0.0,
        "heading_variability": 0.1,
        "point_count": 15,
        "temporal_span_sec": 120.0,
        "is_kinematically_evaluable": True,
        "latitude": 39.9800,
        "longitude": 116.3100,
    }


# --- A. Exact tier-boundary tests ---


@pytest.mark.parametrize(
    "score,expected_tier,expected_polling",
    [
        (0.0, "QUIESCENT", 0),
        (34.999, "QUIESCENT", 0),
        (35.0, "NORMAL_TRANSIT", 1),
        (64.999, "NORMAL_TRANSIT", 1),
        (65.0, "SUSPICIOUS", 2),
        (84.999, "SUSPICIOUS", 2),
        (85.0, "CRITICAL", 3),
        (100.0, "CRITICAL", 3),
    ],
)
def test_exact_risk_tier_boundaries(engines, score, expected_tier, expected_polling):
    """Verify exact shared tier boundaries [0,35), [35,65), [65,85), [85,100] across all families."""
    prob = score / 100.0
    for name, eng in engines.items():
        r_score, r_tier, p_tier = eng.map_score_to_tiers(prob, horizon_sec=120)
        assert r_score == pytest.approx(score, abs=1e-4), f"{name} altered score {score}"
        assert r_tier == expected_tier, f"{name} returned {r_tier} at score {score}"
        assert p_tier == expected_polling, f"{name} returned polling {p_tier} at score {score}"


# --- B. Threshold independence tests ---


@pytest.mark.parametrize("threshold", [0.20, 0.34, 0.50, 0.70, 0.88])
def test_tier_assignment_never_depends_on_binary_threshold(engines, threshold):
    """Verify risk_tier and polling_tier depend strictly on shared score boundaries, never threshold."""
    eng = engines["xgboost"]
    orig_thresh = eng.thresholds[120]
    try:
        eng.thresholds[120] = threshold
        for score, exp_tier, exp_poll in [
            (25.0, "QUIESCENT", 0),
            (50.0, "NORMAL_TRANSIT", 1),
            (75.0, "SUSPICIOUS", 2),
            (90.0, "CRITICAL", 3),
        ]:
            rs, rt, pt = eng.map_score_to_tiers(score / 100.0, horizon_sec=120)
            assert rt == exp_tier
            assert pt == exp_poll
            assert rs == pytest.approx(score, abs=1e-4)
    finally:
        eng.thresholds[120] = orig_thresh


# --- C. Binary prediction independence tests ---


@pytest.mark.parametrize(
    "cal_prob,threshold,exp_binary,exp_tier,exp_polling",
    [
        # Low threshold -> binary_alert=True even inside QUIESCENT / NORMAL_TRANSIT
        (0.25, 0.20, True, "QUIESCENT", 0),
        (0.45, 0.30, True, "NORMAL_TRANSIT", 1),
        # High threshold -> binary_alert=False even inside SUSPICIOUS / CRITICAL
        (0.72, 0.75, False, "SUSPICIOUS", 2),
        (0.87, 0.90, False, "CRITICAL", 3),
    ],
)
def test_binary_prediction_independent_of_risk_tier(
    engines, cal_prob, threshold, exp_binary, exp_tier, exp_polling
):
    """Verify binary_alert follows calibrated threshold independently of risk_tier."""
    eng = engines["xgboost"]
    orig_thresh = eng.thresholds[120]
    orig_cal = eng.calibrators[120]
    try:
        eng.thresholds[120] = threshold
        # Force calibrated probability to exact target via zero slope + logit(cal_prob) intercept
        logit_p = math.log(cal_prob / (1.0 - cal_prob))
        eng.calibrators[120] = {"coef": [[0.0]], "intercept": [logit_p], "classes": [0, 1]}

        out = eng.predict_window(_sample_window(), horizon_sec=120)
        assert out["risk_score"] == pytest.approx(cal_prob * 100.0, abs=1e-2)
        assert out["risk_tier"] == exp_tier
        assert out["polling_tier"] == exp_polling
        assert out["trigger_state"]["calibrated_probability"] == pytest.approx(cal_prob, abs=1e-4)
        assert out["trigger_state"]["decision_threshold"] == pytest.approx(threshold, abs=1e-9)
        assert out["trigger_state"]["binary_alert"] is exp_binary
        if exp_binary:
            assert out["predicted_lead_time_sec"] == 120.0
        else:
            assert out["predicted_lead_time_sec"] is None
    finally:
        eng.thresholds[120] = orig_thresh
        eng.calibrators[120] = orig_cal


# --- D. Calibration / threshold-space tests ---


def test_legacy_raw_thresholds_transformed_per_horizon_without_double_calibration(engines):
    """Legacy baseline XGBoost transforms raw thresholds through each horizon's Platt calibrator;
    improved XGBoost, LightGBM, and RF already have calibrated thresholds and must not re-transform."""
    base = engines["xgboost"]
    with open("ml/models/xgboost/model_metadata.json", "r", encoding="utf-8") as f:
        base_meta = json.load(f)

    for h in (120, 360, 600, 840):
        raw_th = float(base_meta["horizons"][f"{h}s"]["optimal_threshold"])
        expected_cal_th = base.compute_calibrated_probability(raw_th, h)
        assert base.threshold_spaces[h] == "raw"
        assert base.raw_thresholds[h] == pytest.approx(raw_th, abs=1e-12)
        assert base.thresholds[h] == pytest.approx(expected_cal_th, abs=1e-12)
        assert base.thresholds[h] != pytest.approx(raw_th, abs=1e-2)

    # Routine walking sample has raw < 0.38 (~0.317) and cal < 0.6612 (~0.595) -> must NOT alert
    walk_out = base.predict_window(_sample_window(), horizon_sec=120)
    assert walk_out["trigger_state"]["raw_probability"] < 0.38
    assert walk_out["trigger_state"]["calibrated_probability"] < base.thresholds[120]
    assert walk_out["trigger_state"]["binary_alert"] is False
    assert walk_out["risk_tier"] == "NORMAL_TRANSIT"

    # Audited 72-feature families preserve already-calibrated thresholds untouched
    for fam in ("xgboost_improved", "lightgbm", "random_forest"):
        eng = engines[fam]
        with open(f"ml/models/{fam}/model_metadata.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        for h in (120, 360, 600, 840):
            meta_th = float(meta["horizons"][f"{h}s"]["optimal_threshold"])
            assert eng.threshold_spaces[h] == "calibrated"
            assert h not in eng.raw_thresholds
            assert eng.thresholds[h] == pytest.approx(meta_th, abs=1e-12)


def test_horizon_specific_calibrators_transform_distinct_thresholds(tmp_path):
    """Synthetic explicit raw thresholds on two horizons must each use that horizon's own calibrator."""
    model_120 = Path("ml/models/xgboost/xgb_horizon_120s.json").resolve()
    model_360 = Path("ml/models/xgboost/xgb_horizon_360s.json").resolve()
    base_meta = json.loads(Path("ml/models/xgboost/model_metadata.json").read_text(encoding="utf-8"))

    # Copy horizon 120s and 360s artifacts into tmp_path with explicit raw space & identical optimal_threshold=0.4
    (tmp_path / "xgb_horizon_120s.json").write_bytes(model_120.read_bytes())
    (tmp_path / "xgb_horizon_360s.json").write_bytes(model_360.read_bytes())
    (tmp_path / "population_baseline.json").write_bytes(
        Path("ml/models/xgboost/population_baseline.json").read_bytes()
    )

    custom_meta = {
        "schema_version": "1.2.0",
        "model_version": "1.2.0",
        "threshold_space": "raw",
        "feature_names": base_meta["feature_names"],
        "horizons": {
            "120s": {
                "horizon_sec": 120,
                "model_file": "xgb_horizon_120s.json",
                "optimal_threshold": 0.40,
                "best_iteration": base_meta["horizons"]["120s"]["best_iteration"],
                "calibrator": {"coef": [[4.0]], "intercept": [-2.0], "classes": [0, 1]},
            },
            "360s": {
                "horizon_sec": 360,
                "model_file": "xgb_horizon_360s.json",
                "optimal_threshold": 0.40,
                "best_iteration": base_meta["horizons"]["360s"]["best_iteration"],
                "calibrator": {"coef": [[6.0]], "intercept": [0.5], "classes": [0, 1]},
            },
        },
    }
    (tmp_path / "model_metadata.json").write_text(json.dumps(custom_meta), encoding="utf-8")

    eng = RiskInferenceEngine(
        InferenceConfig(model_dir=str(tmp_path), profiles_dir=str(tmp_path / "profiles"))
    )
    exp_120 = 1.0 / (1.0 + math.exp(-(4.0 * 0.40 - 2.0)))
    exp_360 = 1.0 / (1.0 + math.exp(-(6.0 * 0.40 + 0.5)))
    assert eng.thresholds[120] == pytest.approx(exp_120, abs=1e-12)
    assert eng.thresholds[360] == pytest.approx(exp_360, abs=1e-12)
    assert eng.thresholds[120] != pytest.approx(eng.thresholds[360], abs=1e-2)


@pytest.mark.parametrize(
    "meta_patch,horizon_patch",
    [
        # Unrecognized schema without threshold_space: even numeric threshold 0.25 or 0.85 must NOT be guessed
        ({"schema_version": "9.9.9", "model_version": "custom"}, {"optimal_threshold": 0.25}),
        ({"schema_version": "9.9.9", "model_version": "custom"}, {"optimal_threshold": 0.85}),
        # Malformed explicit threshold_space values
        ({"threshold_space": "invalid"}, {}),
        ({"threshold_space": None}, {}),
        ({}, {"threshold_space": 123}),
        # Conflicting root vs horizon threshold_space
        ({"threshold_space": "calibrated"}, {"threshold_space": "raw"}),
        # Raw space missing calibrator parameters
        ({"threshold_space": "raw"}, {"calibrator": {}}),
    ],
)
def test_missing_or_malformed_threshold_space_fails_explicitly(tmp_path, meta_patch, horizon_patch):
    """Missing provenance or malformed threshold_space must raise ValueError rather than guessing."""
    (tmp_path / "xgb_horizon_120s.json").write_bytes(
        Path("ml/models/xgboost/xgb_horizon_120s.json").read_bytes()
    )
    (tmp_path / "population_baseline.json").write_bytes(
        Path("ml/models/xgboost/population_baseline.json").read_bytes()
    )
    base_meta = json.loads(Path("ml/models/xgboost/model_metadata.json").read_text(encoding="utf-8"))
    h120 = {
        "horizon_sec": 120,
        "model_file": "xgb_horizon_120s.json",
        "optimal_threshold": 0.40,
        "best_iteration": base_meta["horizons"]["120s"]["best_iteration"],
        "calibrator": {"coef": [[4.0]], "intercept": [-1.0], "classes": [0, 1]},
        **horizon_patch,
    }
    meta = {
        "schema_version": "1.2.0",
        "model_version": "1.2.0",
        "feature_names": base_meta["feature_names"],
        **meta_patch,
        "horizons": {"120s": h120},
    }
    (tmp_path / "model_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError):
        RiskInferenceEngine(
            InferenceConfig(
                model_dir=str(tmp_path),
                profiles_dir=str(tmp_path / "profiles"),
                supported_horizons=(120,),
            )
        )


def test_new_training_tunes_thresholds_in_calibrated_space_and_records_metadata(tmp_path, monkeypatch):
    """New training runs in train_and_serialize_models must tune optimal_threshold in calibrated
    validation space after fitting Platt scaling, and explicitly emit threshold_space='calibrated'."""
    rng = np.random.RandomState(7)
    base_meta = json.loads(Path("ml/models/xgboost/model_metadata.json").read_text(encoding="utf-8"))
    feature_cols = base_meta["feature_names"]

    def _make_split(n_rows: int) -> pd.DataFrame:
        data = {col: rng.normal(size=n_rows) for col in feature_cols}
        # Give feature 0 signal so model separates classes cleanly
        y = (rng.rand(n_rows) < 0.75).astype(float)
        data[feature_cols[0]] = np.where(y == 1.0, rng.normal(1.2, 0.6, n_rows), rng.normal(-1.0, 0.6, n_rows))
        for i in range(n_rows):
            pass
        df = pd.DataFrame(data)
        df["window_id"] = [f"w_{i}" for i in range(n_rows)]
        df["user_id"] = "u0"
        df["trajectory_id"] = "t0"
        df["segment_id"] = "t0_s0"
        df["window_index"] = np.arange(n_rows)
        df["start_time"] = "2026-10-11T12:00:00Z"
        df["end_time"] = "2026-10-11T12:02:00Z"
        df["target_120s"] = y
        return df

    tr_df = _make_split(120)
    va_df = _make_split(80)
    te_df = _make_split(60)
    pop_base = {tf: {"median": 0.0, "mad": 1.0, "robust_scale": 1.4826, "p95": 1.5} for tf in base_meta["target_features"]}

    cfg = RiskConfig(
        horizons_sec=(120,),
        xgb_n_estimators=12,
        xgb_early_stopping_rounds=5,
    )

    class _FakeBooster:
        best_iteration = 5

        def predict(self, dmat, iteration_range=None):
            # Generate predictable validation raw probabilities where raw vs calibrated optima differ
            n = dmat.num_row()
            # Deterministic gradient from 0.1 to 0.9
            return np.linspace(0.05, 0.95, n)

        def save_model(self, path):
            Path(path).write_bytes(Path("ml/models/xgboost/xgb_horizon_120s.json").read_bytes())

    # Use skewed labels on va_df matching np.linspace(0.05, 0.95, 80) with raw transition at 0.25
    va_df["target_120s"] = np.where(np.linspace(0.05, 0.95, len(va_df)) >= 0.25, 1.0, 0.0)
    canon_preds = pd.DataFrame({
        "horizon_sec": [120] * len(te_df),
        "y_prob_xgb": np.linspace(0.05, 0.95, len(te_df)),
        "y_pred_xgb": (np.linspace(0.05, 0.95, len(te_df)) >= 0.25).astype(int),
    })
    canon_report = {
        "horizons": {
            "horizon_120s": {
                "optimal_parameters": {
                    "xgb_best_threshold": 0.25,
                    "mad_best_kappa": 1.9,
                    "pct_best_p95_count": 1,
                }
            }
        }
    }

    out_dir = tmp_path / "xgb_trained"
    import os
    cwd_bak = os.getcwd()
    try:
        (tmp_path / "ml/data/processed").mkdir(parents=True)
        tr_df.to_parquet(tmp_path / "ml/data/processed/trajectory_features.parquet", index=False)
        canon_preds.to_parquet(tmp_path / "ml/data/processed/risk_predictions.parquet", index=False)
        (tmp_path / "predictive_risk_report.json").write_text(json.dumps(canon_report), encoding="utf-8")
        (tmp_path / "predictive_risk_report.md").write_text("ok", encoding="utf-8")

        real_xgb_bytes = Path("ml/models/xgboost/xgb_horizon_120s.json").read_bytes()

        class _SavedBooster(_FakeBooster):
            best_iteration = 10

            def save_model(self, path):
                Path(path).write_bytes(real_xgb_bytes)

        os.chdir(tmp_path)
        with patch("ml.src.train_and_serialize_models.RiskConfig", return_value=cfg), \
             patch("ml.src.train_and_serialize_models.build_cohort_data", return_value=(tr_df, va_df, te_df, pop_base)), \
             patch("ml.src.train_and_serialize_models.xgb.train", return_value=_SavedBooster()), \
             patch("ml.src.train_and_serialize_models.hashlib.sha256") as mock_sha:
            mock_sha.side_effect = [
                type("H", (), {"hexdigest": lambda s: "d716f7a268a7e96c874fb89c0e3311ebb343fb4c8fa7557f5eaa26c98b4a204f"})(),
                type("H", (), {"hexdigest": lambda s: "c7b57bdff9c126c382f5e535b376df101d432daa0da2a3c064c424f95bafced1"})(),
                type("H", (), {"hexdigest": lambda s: "181c2b108b1f4f8fc044e63f4cdd70e0447726925bf120da6818c9db945df0da"})(),
            ]
            meta = train_and_serialize_models(output_dir=str(out_dir))
    finally:
        os.chdir(cwd_bak)

    assert meta["threshold_space"] == "calibrated"
    h120 = meta["horizons"]["120s"]
    assert h120["threshold_space"] == "calibrated"
    assert h120["raw_threshold"] == pytest.approx(0.25, abs=1e-6)
    # Raw optimum 0.25 transforms through Platt calibrator to > 0.50; threshold must be calibrated, not 0.25
    assert h120["optimal_threshold"] > 0.35

    reloaded = RiskInferenceEngine(
        InferenceConfig(model_dir=str(out_dir), profiles_dir=str(tmp_path / "prof"), supported_horizons=(120,))
    )
    assert reloaded.threshold_spaces[120] == "calibrated"
    assert 120 not in reloaded.raw_thresholds
    assert reloaded.thresholds[120] == pytest.approx(h120["optimal_threshold"], abs=1e-12)


# --- E. All four model families and all four horizons regression tests ---


def test_all_model_families_and_horizons_share_consistent_tier_and_binary_contracts(engines):
    """Across XGBoost baseline, Improved XGBoost, LightGBM, and Random Forest and horizons 120..840s,
    risk_tier must follow shared boundaries and binary_alert must match cal_prob >= threshold."""
    win = _sample_window()
    for name, eng in engines.items():
        for h in (120, 360, 600, 840):
            out = eng.predict_window(win, horizon_sec=h)
            ts = out["trigger_state"]
            cal_p = ts["calibrated_probability"]
            thresh = ts["decision_threshold"]
            score = out["risk_score"]
            tier = out["risk_tier"]
            poll = out["polling_tier"]

            assert 0.0 <= cal_p <= 1.0
            assert 0.0 <= score <= 100.0
            assert score == pytest.approx(cal_p * 100.0, abs=0.02)
            assert thresh == pytest.approx(eng.thresholds[h], abs=1e-9)

            if score < 35.0:
                assert (tier, poll) == ("QUIESCENT", 0)
            elif score < 65.0:
                assert (tier, poll) == ("NORMAL_TRANSIT", 1)
            elif score < 85.0:
                assert (tier, poll) == ("SUSPICIOUS", 2)
            else:
                assert (tier, poll) == ("CRITICAL", 3)

            if ts["binary_alert"]:
                assert out["predicted_lead_time_sec"] == float(h)
            else:
                assert out["predicted_lead_time_sec"] is None


# --- F. Existing behavior preservation ---


def test_batch4a_preserves_best_iteration_insufficient_evidence_and_degraded_signal(engines):
    """Preserve XGBoost best_iteration enforcement, non-evaluable gating, and DEGRADED_SIGNAL fallback."""
    for xgb_name in ("xgboost", "xgboost_improved"):
        eng = engines[xgb_name]
        for h in (120, 360, 600, 840):
            assert isinstance(eng.best_iterations[h], int)
            assert 0 <= eng.best_iterations[h] < eng.models[h].num_boosted_rounds()

    # Non-evaluable window must stay INSUFFICIENT_EVIDENCE across all model families
    non_eval_win = {**_sample_window("b4a_noneval"), "is_kinematically_evaluable": False, "point_count": 2}
    for eng in engines.values():
        out = eng.predict_window(non_eval_win, horizon_sec=120)
        assert out["decision_state"] == "INSUFFICIENT_EVIDENCE"
        assert out["trigger_state"]["calibrated_probability"] is None
        assert out["trigger_state"]["binary_alert"] is False
        assert out["risk_score"] == 0.0
        assert out["risk_tier"] == "QUIESCENT"
        assert out["predicted_lead_time_sec"] is None

    # Degraded signal PDR fallback must remain intact
    deg_out = engines["xgboost"].predict_telemetry_reading(
        {
            "user_id": "b4a_deg",
            "timestamp": "2026-10-11T12:00:00Z",
            "location": {},
            "signal_status": {"state": "DEGRADED_SIGNAL"},
            "imu_metrics": {"step_count_since_last_gps": 80, "net_displacement_m": 55.0},
        }
    )
    assert deg_out["risk_tier"] == "CRITICAL"
    assert deg_out["polling_tier"] == 3
    assert deg_out["location"] is None


# --- G. Calibrator parameter & class-ordering validation ---


def _stage_single_horizon_dir(
    tmp_path: Path,
    *,
    threshold_space: str,
    calibrator: object,
    optimal_threshold: float = 0.40,
) -> Path:
    (tmp_path / "xgb_horizon_120s.json").write_bytes(
        Path("ml/models/xgboost/xgb_horizon_120s.json").read_bytes()
    )
    (tmp_path / "population_baseline.json").write_bytes(
        Path("ml/models/xgboost/population_baseline.json").read_bytes()
    )
    base_meta = json.loads(
        Path("ml/models/xgboost/model_metadata.json").read_text(encoding="utf-8")
    )
    meta = {
        "schema_version": "1.2.0",
        "model_version": "1.2.0",
        "threshold_space": threshold_space,
        "feature_names": base_meta["feature_names"],
        "horizons": {
            "120s": {
                "horizon_sec": 120,
                "model_file": "xgb_horizon_120s.json",
                "optimal_threshold": optimal_threshold,
                "best_iteration": base_meta["horizons"]["120s"]["best_iteration"],
                "calibrator": calibrator,
            }
        },
    }
    (tmp_path / "model_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(
    "bad_calibrator",
    [
        {},
        {"coef": [], "intercept": [-1.0], "classes": [0, 1]},
        {"coef": [[]], "intercept": [-1.0], "classes": [0, 1]},
        {"coef": [[4.0, 1.0]], "intercept": [-1.0], "classes": [0, 1]},
        {"intercept": [-1.0], "classes": [0, 1]},
        {"coef": [[4.0]], "intercept": [], "classes": [0, 1]},
        {"coef": [[4.0]], "classes": [0, 1]},
        {"coef": [[float("nan")]], "intercept": [-1.0], "classes": [0, 1]},
        {"coef": [[float("inf")]], "intercept": [-1.0], "classes": [0, 1]},
        {"coef": [[float("-inf")]], "intercept": [-1.0], "classes": [0, 1]},
        {"coef": [[4.0]], "intercept": [float("nan")], "classes": [0, 1]},
        {"coef": [[4.0]], "intercept": [float("inf")], "classes": [0, 1]},
        {"coef": [[4.0]], "intercept": [-1.0], "classes": [1, 0]},
        {"coef": [[4.0]], "intercept": [-1.0], "classes": [0]},
        {"coef": [[4.0]], "intercept": [-1.0], "classes": ["0", "1"]},
        {"coef": [[4.0]], "intercept": [-1.0], "classes": [False, True]},
        {"coef": [[4.0]], "intercept": [-1.0], "classes": None},
    ],
)
def test_malformed_calibrator_rejected_cleanly_at_load_and_runtime(tmp_path, engines, bad_calibrator):
    """Invalid calibrator arrays, non-finite params, and unsupported classes must raise ValueError."""
    eng = engines["xgboost"]
    orig_cal = eng.calibrators[120]
    try:
        eng.calibrators[120] = bad_calibrator
        with pytest.raises(ValueError):
            eng.compute_calibrated_probability(0.4, horizon_sec=120)
    finally:
        eng.calibrators[120] = orig_cal

    _stage_single_horizon_dir(
        tmp_path, threshold_space="calibrated", calibrator=bad_calibrator
    )
    with pytest.raises(ValueError):
        RiskInferenceEngine(
            InferenceConfig(
                model_dir=str(tmp_path),
                profiles_dir=str(tmp_path / "profiles"),
                supported_horizons=(120,),
            )
        )


@pytest.mark.parametrize("bad_slope", [0.0, -4.5])
def test_legacy_raw_threshold_rejects_non_positive_platt_slope(tmp_path, bad_slope):
    """Legacy 'raw' threshold_space conversion requires strictly positive Platt slope (w > 0)."""
    _stage_single_horizon_dir(
        tmp_path,
        threshold_space="raw",
        calibrator={"coef": [[bad_slope]], "intercept": [-0.5], "classes": [0, 1]},
        optimal_threshold=0.35,
    )
    with pytest.raises(ValueError, match="strictly positive"):
        RiskInferenceEngine(
            InferenceConfig(
                model_dir=str(tmp_path),
                profiles_dir=str(tmp_path / "profiles"),
                supported_horizons=(120,),
            )
        )


def test_all_deployed_calibrators_have_positive_slopes_and_binary_classes(engines):
    """All 16 deployed (family, horizon) calibrators must pass strict validation with w > 0 and [0, 1]."""
    for name, eng in engines.items():
        for h in (120, 360, 600, 840):
            cal = eng.calibrators[h]
            w, b = eng._validate_calibrator(cal, h, require_positive_slope=True)
            assert w > 0.0, f"{name}[{h}] slope {w} must be > 0"
            assert math.isfinite(b)
            assert cal.get("classes") == [0, 1]
            p0 = eng.compute_calibrated_probability(0.0, h)
            p1 = eng.compute_calibrated_probability(1.0, h)
            assert 0.0 <= p0 < p1 <= 1.0


# --- H. Full predict_window() probability and risk-score precision contract ---


@pytest.mark.parametrize(
    "target_prob,expected_tier,expected_polling",
    [
        (0.34999, "QUIESCENT", 0),
        (0.3499999, "QUIESCENT", 0),
        (0.35, "NORMAL_TRANSIT", 1),
        (0.64999, "NORMAL_TRANSIT", 1),
        (0.65, "SUSPICIOUS", 2),
        (0.84999, "SUSPICIOUS", 2),
        (0.85, "CRITICAL", 3),
    ],
)
def test_predict_window_precision_contract_around_boundaries(
    engines, monkeypatch, target_prob, expected_tier, expected_polling
):
    """Verify full predict_window() keeps calibrated_probability, risk_score, risk_tier,
    binary_alert, and predicted_lead_time_sec mutually consistent around all tier boundaries."""
    eng = engines["xgboost"]
    win = _sample_window("b4a_precision")
    monkeypatch.setattr(
        eng, "compute_calibrated_probability", lambda raw_p, horizon_sec=120: target_prob
    )

    orig_thresh = eng.thresholds[120]
    try:
        # Case 1: unrounded threshold strictly equal to target_prob -> binary_alert must be True
        # Case 2: threshold strictly above target_prob by 1e-6 -> binary_alert must be False
        for thresh, exp_alert in [(target_prob, True), (target_prob + 1e-6, False)]:
            eng.thresholds[120] = thresh
            out = eng.predict_window(win, horizon_sec=120)
            ts = out["trigger_state"]

            cal_out = ts["calibrated_probability"]
            score_out = out["risk_score"]
            assert cal_out == target_prob
            assert score_out == pytest.approx(cal_out * 100.0, abs=1e-12)
            assert out["risk_tier"] == expected_tier
            assert out["polling_tier"] == expected_polling
            assert ts["binary_alert"] is exp_alert
            assert out["predicted_lead_time_sec"] == (120.0 if exp_alert else None)

            # Exposed risk_score and calibrated_probability must satisfy exact tier inequalities
            if expected_tier == "QUIESCENT":
                assert cal_out < 0.35
                assert score_out < 35.0
            elif expected_tier == "NORMAL_TRANSIT":
                assert 0.35 <= cal_out < 0.65
                assert 35.0 <= score_out < 65.0
            elif expected_tier == "SUSPICIOUS":
                assert 0.65 <= cal_out < 0.85
                assert 65.0 <= score_out < 85.0
            else:
                assert 0.85 <= cal_out <= 1.0
                assert 85.0 <= score_out <= 100.0
    finally:
        eng.thresholds[120] = orig_thresh


# --- I. Batch 4B: Streaming output freshness, carry-forward provenance, and insufficient evidence ---


def _b4b_pkt(uid: str, ts_iso: str, lat: float, lng: float, speed: float = 1.3) -> dict:
    return {
        "user_id": uid,
        "timestamp": ts_iso,
        "location": {"lat": lat, "lng": lng, "altitude_m": 40.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": 5.0,
            "speed_mps": speed,
            "heading_deg": 45.0,
            "battery_pct": 90,
        },
        "signal_status": {"state": "VALID"},
    }


def _reset_stream_user(eng: RiskInferenceEngine, uid: str) -> None:
    eng.point_buffers.pop(uid, None)
    eng.window_histories.pop(uid, None)
    eng.prediction_histories.pop(uid, None)
    eng.last_risk_outputs.pop(uid, None)
    eng.user_segment_indices.pop(uid, None)
    eng.segment_start_timestamps.pop(uid, None)
    eng.trajectory_history_buffers.pop(uid, None)
    eng.last_valid_timestamps.pop(uid, None)


def test_streaming_freshness_carried_forward_gap_non_evaluable_and_rejected(engines):
    """Verify live inference clearly distinguishes:
    1. Accumulating window with no prior prediction (ACCUMULATING_WINDOW)
    2. Newly evaluated window (WINDOW_EVALUATED, is_fresh_evaluation=True)
    3. Carried-forward continuity (CARRIED_FORWARD, is_carried_forward=True, original evaluation_timestamp)
    4. Segment gap reset back to ACCUMULATING_WINDOW
    5. Non-evaluable closed window & rejected inputs (INSUFFICIENT_EVIDENCE, no stale carry-forward)
    """
    eng = engines["xgboost"]
    uid = "b4b_stream_freshness"
    _reset_stream_user(eng, uid)
    t0 = pd.Timestamp("2026-10-11T12:00:00Z")

    try:
        # 1. Initial accumulating packets (0, 30, 60, 90s)
        for idx, s in enumerate((0, 30, 60, 90)):
            out = eng.predict_telemetry_reading(
                _b4b_pkt(uid, (t0 + pd.Timedelta(seconds=s)).isoformat(), 39.98 + idx * 0.0005, 116.31 + idx * 0.0005)
            )
            assert out["evaluation_status"] == EvaluationStatus.ACCUMULATING_WINDOW.value
            assert out["trigger_state"]["status"] == EvaluationStatus.ACCUMULATING_WINDOW.value
            assert out["metadata"]["evidence_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
            assert out["is_fresh_evaluation"] is False
            assert out["is_carried_forward"] is False
            assert out["evaluation_timestamp"] is None
            assert out["source_window_id"] is None
            assert out["trigger_state"]["calibrated_probability"] is None

        # 2. Packet at 120s closes Window 0 -> newly evaluated
        w0_out = eng.predict_telemetry_reading(
            _b4b_pkt(uid, (t0 + pd.Timedelta(seconds=120)).isoformat(), 39.9820, 116.3120)
        )
        assert w0_out["evaluation_status"] == EvaluationStatus.WINDOW_EVALUATED.value
        assert w0_out["trigger_state"]["status"] == EvaluationStatus.WINDOW_EVALUATED.value
        assert w0_out["metadata"]["evidence_status"] == EvaluationStatus.WINDOW_EVALUATED.value
        assert w0_out["is_fresh_evaluation"] is True
        assert w0_out["is_carried_forward"] is False
        assert w0_out["source_window_id"] == f"{uid}_w_0"
        assert w0_out["evaluation_timestamp"] == w0_out["metadata"]["end_time"]
        w0_snap_status = eng.last_risk_outputs[uid]["trigger_state"]["status"]

        # 3. Multiple accumulating packets after Window 0 (150s, 180s) -> explicitly CARRIED_FORWARD
        for idx, s in enumerate((150, 180), start=2):
            pkt_ts = (t0 + pd.Timedelta(seconds=s)).isoformat()
            cf_out = eng.predict_telemetry_reading(
                _b4b_pkt(uid, pkt_ts, 39.9825 + idx * 0.0002, 116.3125 + idx * 0.0002)
            )
            assert cf_out["evaluation_status"] == EvaluationStatus.CARRIED_FORWARD.value
            assert cf_out["trigger_state"]["status"] == EvaluationStatus.CARRIED_FORWARD.value
            assert cf_out["trigger_state"]["carried_forward"] is True
            assert cf_out["metadata"]["evidence_status"] == EvaluationStatus.CARRIED_FORWARD.value
            assert cf_out["is_fresh_evaluation"] is False
            assert cf_out["is_carried_forward"] is True
            assert cf_out["source_window_id"] == w0_out["source_window_id"]
            assert cf_out["source_segment_id"] == w0_out["source_segment_id"]
            assert cf_out["source_window_index"] == w0_out["source_window_index"]
            assert cf_out["evaluation_timestamp"] == w0_out["evaluation_timestamp"]
            assert cf_out["timestamp"] == pkt_ts
            assert cf_out["timestamp"] != cf_out["evaluation_timestamp"]
            assert cf_out["risk_score"] == w0_out["risk_score"]
            assert cf_out["risk_tier"] == w0_out["risk_tier"]
            assert cf_out["trigger_state"]["calibrated_probability"] == w0_out["trigger_state"]["calibrated_probability"]
            assert cf_out["trigger_state"]["binary_alert"] == w0_out["trigger_state"]["binary_alert"]
            assert cf_out["active_window_progress"]["window_index"] == 1
            assert cf_out["active_window_progress"]["points_accumulated"] == idx
            assert cf_out["metadata"]["active_window_index"] == 1
            assert cf_out["metadata"]["points_accumulated"] == idx
            # Cached last_risk_outputs entry must never be mutated in place
            assert eng.last_risk_outputs[uid]["trigger_state"]["status"] == w0_snap_status
            assert eng.last_risk_outputs[uid]["evaluation_status"] == EvaluationStatus.WINDOW_EVALUATED.value

        # 4. Rejected duplicate, out-of-order, invalid timestamp, and invalid coordinate packets -> INSUFFICIENT_EVIDENCE
        dup_out = eng.predict_telemetry_reading(
            _b4b_pkt(uid, (t0 + pd.Timedelta(seconds=180)).isoformat(), 39.99, 116.32)
        )
        assert dup_out["evaluation_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        assert dup_out["trigger_state"]["status"] == "IGNORED_DUPLICATE_TIMESTAMP"
        assert dup_out["is_fresh_evaluation"] is False
        assert dup_out["is_carried_forward"] is False
        assert dup_out["trigger_state"]["calibrated_probability"] is None

        ooo_out = eng.predict_telemetry_reading(
            _b4b_pkt(uid, (t0 + pd.Timedelta(seconds=100)).isoformat(), 39.99, 116.32)
        )
        assert ooo_out["evaluation_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        assert ooo_out["trigger_state"]["status"] == "IGNORED_OUT_OF_ORDER_TIMESTAMP"
        assert ooo_out["is_fresh_evaluation"] is False
        assert ooo_out["is_carried_forward"] is False
        assert ooo_out["trigger_state"]["calibrated_probability"] is None

        bad_ts_pkt = _b4b_pkt(uid, "not-a-timestamp", 39.99, 116.32)
        bad_ts_out = eng.predict_telemetry_reading(bad_ts_pkt)
        assert bad_ts_out["evaluation_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        assert bad_ts_out["trigger_state"]["reason"] == "INVALID_TIMESTAMP"
        assert bad_ts_out["is_fresh_evaluation"] is False
        assert bad_ts_out["is_carried_forward"] is False
        assert bad_ts_out["trigger_state"]["calibrated_probability"] is None

        bad_coord_out = eng.predict_telemetry_reading(
            _b4b_pkt(uid, (t0 + pd.Timedelta(seconds=200)).isoformat(), float("nan"), 116.32)
        )
        assert bad_coord_out["evaluation_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        assert bad_coord_out["trigger_state"]["reason"] == "MISSING_OR_INVALID_COORDINATES"
        assert bad_coord_out["metadata"]["evidence_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        assert bad_coord_out["is_fresh_evaluation"] is False
        assert bad_coord_out["is_carried_forward"] is False
        assert bad_coord_out["trigger_state"]["calibrated_probability"] is None

        # 5. Packet at 240s closes Window 1 -> newly evaluated again
        w1_out = eng.predict_telemetry_reading(
            _b4b_pkt(uid, (t0 + pd.Timedelta(seconds=240)).isoformat(), 39.9840, 116.3140)
        )
        assert w1_out["evaluation_status"] == EvaluationStatus.WINDOW_EVALUATED.value
        assert w1_out["is_fresh_evaluation"] is True
        assert w1_out["is_carried_forward"] is False
        assert w1_out["source_window_id"] == f"{uid}_w_1"
        assert w1_out["evaluation_timestamp"] != w0_out["evaluation_timestamp"]

        # Accumulate 3 evaluable points inside Window 2 (240s already open, add 270s & 300s),
        # then trigger a >300s segment gap at t=700s -> flushes s0_w2 to history while
        # incoming gap packet returns ACCUMULATING_WINDOW without attaching flushed prediction.
        for idx, s in enumerate((270, 300), start=1):
            eng.predict_telemetry_reading(
                _b4b_pkt(uid, (t0 + pd.Timedelta(seconds=s)).isoformat(), 39.9845 + idx * 0.0005, 116.3145 + idx * 0.0005)
            )
        pre_gap_hist_len = len(eng.prediction_histories.get(uid, []))
        gap_out = eng.predict_telemetry_reading(
            _b4b_pkt(uid, (t0 + pd.Timedelta(seconds=700)).isoformat(), 39.9900, 116.3200)
        )
        assert len(eng.prediction_histories[uid]) == pre_gap_hist_len + 1
        flushed_pred = eng.prediction_histories[uid][-1]
        assert flushed_pred["evaluation_status"] == EvaluationStatus.WINDOW_EVALUATED.value
        assert flushed_pred["source_segment_id"] == f"{uid}_stream_s0"

        assert gap_out["evaluation_status"] == EvaluationStatus.ACCUMULATING_WINDOW.value
        assert gap_out["is_fresh_evaluation"] is False
        assert gap_out["is_carried_forward"] is False
        assert gap_out["source_window_id"] is None
        assert gap_out["evaluation_timestamp"] is None
        assert gap_out["trigger_state"]["calibrated_probability"] is None

        # 6. DEGRADED_SIGNAL fallback explicitly marks DEGRADED_SIGNAL_FALLBACK with no ML prob
        deg_pkt = {
            "user_id": uid,
            "timestamp": (t0 + pd.Timedelta(seconds=710)).isoformat(),
            "location": {},
            "signal_status": {"state": "DEGRADED_SIGNAL"},
            "imu_metrics": {"step_count_since_last_gps": 40, "net_displacement_m": 30.0},
        }
        deg_pkt_out = eng.predict_telemetry_reading(deg_pkt)
        assert deg_pkt_out["evaluation_status"] == EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value
        assert deg_pkt_out["trigger_state"]["status"] == EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value
        assert deg_pkt_out["metadata"]["evidence_status"] == EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value
        assert deg_pkt_out["is_fresh_evaluation"] is False
        assert deg_pkt_out["is_carried_forward"] is False
        assert deg_pkt_out["trigger_state"]["calibrated_probability"] is None

        # 7. Stationary non-evaluable window in s1 completes with INSUFFICIENT_EVIDENCE and clears stale cache
        for s in (730, 760):
            eng.predict_telemetry_reading(
                _b4b_pkt(uid, (t0 + pd.Timedelta(seconds=s)).isoformat(), 39.9900, 116.3200, speed=0.0)
            )
        noneval_out = eng.predict_telemetry_reading(
            _b4b_pkt(uid, (t0 + pd.Timedelta(seconds=850)).isoformat(), 39.9900, 116.3200, speed=0.0)
        )
        assert noneval_out["evaluation_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        assert noneval_out["metadata"]["evidence_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        assert noneval_out["is_fresh_evaluation"] is False
        assert noneval_out["is_carried_forward"] is False
        assert noneval_out["trigger_state"]["calibrated_probability"] is None
        assert eng.last_risk_outputs.get(uid) is None
    finally:
        _reset_stream_user(eng, uid)
