"""Production Inference & Deployment Bridge Module.

Provides end-to-end inference from serialized frozen XGBoost models:
1. Model Deserialization: Loads native XGBoost models, calibrators, thresholds, and metadata.
2. Feature Reconstruction: Matches exact 49-feature schema with identical column ordering.
3. Baseline Adaptation: Supports personalized historical profiles or frozen population priors.
4. Telemetry Streaming: Buffers TelemetryPayload readings into 120s analysis windows.
5. Behavioral Preservation: Computes geometric classifications (PACING, LAPPING, RANDOM_DRIFT)
   independently of the future excursion prediction target.
6. Signal Degradation & PDR Fallback: Freezes ML scoring during GPS blind spots.
7. Schema Conformance: Returns RiskScoreOutput strictly conforming to shared/schema.json.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from ml.src.behavior import BehaviorConfig, classify_behavior_dataframe
from ml.src.data import parse_plt_file
from ml.src.features import FeatureConfig, compute_window_features_dict
from ml.src.decision import (
    DecisionConfig,
    EvaluationStatus,
    interpret_decision,
)
from ml.src.loop_detection import LoopDetectorConfig, LoopEvidence, PersistentLoopDetector
from ml.src.heart_rate import (
    HeartRateConfig,
    HeartRateEvidence,
    evaluate_heart_rate,
    load_user_baseline_from_db,
)
from ml.src.geofence import (
    GeospatialConfig,
    SafeAreaBoundary,
    evaluate_geospatial_context,
)
from ml.src.risk import RiskConfig, extract_prediction_features
from ml.src.trajectory import SegmentationConfig

logger = logging.getLogger(__name__)


def _parse_finite_float(val: Any) -> Optional[float]:
    """Return finite float value, or None if missing, boolean, or non-finite."""
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _parse_utc_timestamp(ts_val: Any) -> Optional[pd.Timestamp]:
    """Parse an incoming timestamp into a UTC-aware pandas Timestamp, or None if invalid."""
    if ts_val is None or isinstance(ts_val, bool):
        return None
    try:
        if isinstance(ts_val, (int, float, np.number)):
            num = float(ts_val)
            if not math.isfinite(num):
                return None
            ts = pd.Timestamp(num, unit="s", tz="UTC")
        else:
            ts = pd.Timestamp(ts_val)
        if pd.isna(ts):
            return None
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")
    except Exception:
        return None


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively convert non-finite floats to None and normalize numpy scalars for JSON safety."""
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    return obj


def _safe_round(val: Any, ndigits: int, default: Optional[float] = 0.0) -> Optional[float]:
    """Round finite numeric values; return None for non-finite inputs and default when None."""
    if val is None:
        return default
    num = _parse_finite_float(val)
    if num is None:
        return None
    return round(num, ndigits)


# ==============================================================================
# CONFIGURATION
# ==============================================================================


@dataclass(frozen=True)
class InferenceConfig:
    """Centralized inference configuration."""

    model_dir: str = "ml/models/xgboost"
    model_type: str = "xgboost"  # "xgboost" or "random_forest"
    profiles_dir: str = "ml/models/profiles"
    metadata_filename: str = "model_metadata.json"
    population_baseline_filename: str = "population_baseline.json"

    # Supported evaluation horizons (seconds)
    supported_horizons: Tuple[int, ...] = (120, 360, 600, 840)
    default_horizon_sec: int = 120

    # Window parameters
    window_duration_sec: float = 120.0
    min_points_per_window: int = 3
    max_gap_sec: float = SegmentationConfig.max_gap_seconds

    # Personalization thresholds
    min_warmup_trips: int = 7
    min_baseline_samples: int = 10

    # Operational Risk Tier Boundaries (0-100 continuous score, independent of binary threshold)
    # 0 <= Score < 35   -> QUIESCENT (Tier 0)
    # 35 <= Score < 65  -> NORMAL_TRANSIT (Tier 1)
    # 65 <= Score < 85  -> SUSPICIOUS (Tier 2)
    # 85 <= Score <= 100 -> CRITICAL (Tier 3)
    quiescent_max_score: float = 35.0
    suspicious_min_score: float = 65.0
    critical_min_score: float = 85.0

    # Signal degradation
    pdr_max_blind_spot_sec: float = 900.0  # 15 minutes max blind spot


# ==============================================================================
# INFERENCE ENGINE
# ==============================================================================


class RiskInferenceEngine:
    """Production inference engine evaluating real-time or offline trajectories."""

    def __init__(self, config: InferenceConfig = InferenceConfig()):
        self.config = config
        self.risk_cfg = RiskConfig()
        self.feature_cfg = FeatureConfig()
        self.behavior_cfg = BehaviorConfig()
        self.model_type: str = getattr(config, "model_type", "xgboost")

        self.models: Dict[int, Any] = {}
        self.thresholds: Dict[int, float] = {}
        self.raw_thresholds: Dict[int, float] = {}
        self.threshold_spaces: Dict[int, str] = {}
        self.calibrators: Dict[int, Dict[str, Any]] = {}
        self.best_iterations: Dict[int, int] = {}
        self.feature_names: List[str] = []
        self.population_baseline: Dict[str, Dict[str, Any]] = {}
        self.metadata: Dict[str, Any] = {}

        # Streaming session buffers per user: user_id -> list of raw point dicts
        self.point_buffers: Dict[str, List[Dict[str, Any]]] = {}
        # Completed window histories per user: user_id -> list of window feature dicts
        self.window_histories: Dict[str, List[Dict[str, Any]]] = {}
        # Finalized window prediction histories per user (including gap-flushed trailing buckets)
        self.prediction_histories: Dict[str, List[Dict[str, Any]]] = {}
        # Last known risk score output per user
        self.last_risk_outputs: Dict[str, Dict[str, Any]] = {}
        # Active continuous segment index per user stream
        self.user_segment_indices: Dict[str, int] = {}
        # Segment origin timestamp T0 per user for 120s segment-relative window bucketing
        self.segment_start_timestamps: Dict[str, pd.Timestamp] = {}
        # Cached user baseline profiles: user_id -> baseline dict
        self.user_baselines: Dict[str, Dict[str, Any]] = {}
        # Cached full user profiles: user_id -> profile dict
        self.user_profiles: Dict[str, Dict[str, Any]] = {}
        self.geospatial_cfg = GeospatialConfig()
        self.decision_cfg = DecisionConfig()
        self.loop_detector = PersistentLoopDetector()
        self.hr_config = HeartRateConfig()
        self.user_hr_baselines: Dict[str, Tuple[float, float, int]] = {}
        self.trajectory_history_buffers: Dict[str, List[Dict[str, Any]]] = {}
        self.last_valid_timestamps: Dict[str, pd.Timestamp] = {}
        self.user_safe_areas: Dict[str, Any] = {}
        self.profiles_dir: Path = Path(self.config.profiles_dir)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)

        self._load_artifacts()

    def _resolve_user_profile_path(self, user_id: str) -> Optional[Path]:
        """Resolve a user profile JSON path safely inside `self.profiles_dir`."""
        if not isinstance(user_id, str):
            return None
        candidate = user_id.strip()
        if (
            not candidate
            or candidate != user_id
            or len(candidate) > 128
            or "\x00" in candidate
            or "/" in candidate
            or "\\" in candidate
            or ".." in candidate
        ):
            return None
        base_dir = self.profiles_dir.resolve()
        prof_file = (base_dir / f"{candidate}.json").resolve()
        if prof_file.parent != base_dir:
            return None
        return prof_file

    def load_user_profile(self, user_id: str) -> Optional[Dict[str, Any]]:
        """Load stored user profile from memory or disk repository."""
        prof_file = self._resolve_user_profile_path(user_id)
        if prof_file is None:
            logger.warning(f"Rejected unsafe user_id for profile load: {user_id!r}")
            return None

        if user_id in self.user_profiles:
            return self.user_profiles[user_id]

        if prof_file.exists():
            try:
                with open(prof_file, "r") as f:
                    prof_data = json.load(f)
                self.user_profiles[user_id] = prof_data
                if "baseline_distribution" in prof_data:
                    self.user_baselines[user_id] = prof_data["baseline_distribution"]
                if "safe_area" in prof_data or "safe_areas" in prof_data:
                    self.set_user_safe_area(user_id, prof_data.get("safe_area") or prof_data.get("safe_areas"))
                return prof_data
            except Exception as e:
                logger.warning(f"Failed to load user profile for {user_id}: {e}")
        return None

    def save_user_profile(self, user_id: str, profile_data: Dict[str, Any]) -> Path:
        """Persist user profile to repository and update memory caches."""
        prof_file = self._resolve_user_profile_path(user_id)
        if prof_file is None:
            raise ValueError(f"Invalid user_id for profile path: {user_id!r}")
        with open(prof_file, "w") as f:
            json.dump(profile_data, f, indent=2)
        self.user_profiles[user_id] = profile_data
        if "baseline_distribution" in profile_data:
            self.user_baselines[user_id] = profile_data["baseline_distribution"]
        if "safe_area" in profile_data or "safe_areas" in profile_data:
            self.set_user_safe_area(user_id, profile_data.get("safe_area") or profile_data.get("safe_areas"))
        return prof_file

    def delete_user_profile(self, user_id: str) -> bool:
        """Remove user profile from repository and memory."""
        self.user_profiles.pop(user_id, None)
        self.user_baselines.pop(user_id, None)
        self.user_safe_areas.pop(user_id, None)
        prof_file = self._resolve_user_profile_path(user_id)
        if prof_file is None:
            return False
        if prof_file.exists():
            prof_file.unlink()
            return True
        return False

    def set_user_safe_area(self, user_id: str, safe_area: Any) -> Optional[SafeAreaBoundary]:
        """Configure or update external safe area boundary for a user."""
        boundary = SafeAreaBoundary.from_spec(safe_area)
        if boundary:
            self.user_safe_areas[user_id] = boundary
        else:
            self.user_safe_areas.pop(user_id, None)
        return boundary

    def get_user_safe_area(self, user_id: str) -> Optional[SafeAreaBoundary]:
        """Retrieve configured safe area boundary for a user."""
        return self.user_safe_areas.get(user_id)

    def clear_user_safe_area(self, user_id: str) -> bool:
        """Clear configured safe area boundary for a user."""
        return self.user_safe_areas.pop(user_id, None) is not None

    def evaluate_geospatial_context(
        self,
        lat: Optional[float],
        lon: Optional[float],
        user_id: Optional[str] = None,
        user_profile: Optional[Dict[str, Any]] = None,
        safe_area: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Evaluate safe-area state and location familiarity for a coordinate."""
        prof = user_profile
        if prof is None and user_id:
            prof = self.load_user_profile(user_id)
        effective_safe = (
            safe_area if safe_area is not None
            else (self.user_safe_areas.get(user_id) if user_id else None)
        )
        res = evaluate_geospatial_context(
            latitude=lat,
            longitude=lon,
            safe_area=effective_safe,
            user_profile=prof,
            config=self.geospatial_cfg,
        )
        return res.to_dict()

    def _load_artifacts(self) -> None:
        """Load serialized XGBoost models, metadata, thresholds, and population baseline."""
        meta_path = os.path.join(self.config.model_dir, self.config.metadata_filename)
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"Model metadata not found at {meta_path}. Run model serialization first."
            )

        with open(meta_path, "r") as f:
            self.metadata = json.load(f)

        self.feature_names = self.metadata.get("feature_names", [])
        if not self.feature_names:
            raise ValueError("Model metadata does not contain feature_names.")

        meta_model_family = self.metadata.get("model_family", "")
        if meta_model_family == "lightgbm" or self.config.model_type == "lightgbm":
            self.model_type = "lightgbm"
        elif meta_model_family == "random_forest" or self.config.model_type == "random_forest":
            self.model_type = "random_forest"
        else:
            self.model_type = "xgboost"

        if len(self.feature_names) > 49:
            self.risk_cfg = RiskConfig(include_extended_features=True)

        # Load models and thresholds per horizon
        horizons_meta = self.metadata.get("horizons", {})
        for h in self.config.supported_horizons:
            h_key = f"{h}s"
            if h_key not in horizons_meta:
                continue

            h_info = horizons_meta[h_key]
            if self.model_type == "lightgbm":
                default_ext = "txt"
                default_prefix = "lgb"
            elif self.model_type == "random_forest":
                default_ext = "joblib"
                default_prefix = "rf"
            else:
                default_ext = "json"
                default_prefix = "xgb"

            model_file = h_info.get("model_file", f"{default_prefix}_horizon_{h}s.{default_ext}")
            model_path = os.path.join(self.config.model_dir, model_file)

            if not os.path.exists(model_path):
                raise FileNotFoundError(f"Model artifact not found for horizon {h}s at {model_path}")

            if self.model_type == "lightgbm":
                import lightgbm as lgb
                self.models[h] = lgb.Booster(model_file=model_path)
            elif self.model_type == "random_forest":
                self.models[h] = joblib.load(model_path)
            else:
                best_iter = h_info.get("best_iteration")
                if isinstance(best_iter, bool) or not isinstance(best_iter, int) or best_iter < 0:
                    raise ValueError(
                        f"Missing or invalid best_iteration in model metadata for horizon {h_key}: "
                        f"expected non-negative int, got {best_iter!r}."
                    )
                booster = xgb.Booster()
                booster.load_model(model_path)
                n_rounds = booster.num_boosted_rounds()
                if best_iter >= n_rounds:
                    raise ValueError(
                        f"Invalid best_iteration={best_iter} in model metadata for horizon {h_key}: "
                        f"exceeds available boosted rounds ({n_rounds})."
                    )
                self.models[h] = booster
                self.best_iterations[h] = best_iter

            self.calibrators[h] = h_info.get("calibrator", {})
            raw_thresh = _parse_finite_float(h_info.get("optimal_threshold"))
            if raw_thresh is None or raw_thresh < 0.0 or raw_thresh > 1.0:
                raise ValueError(
                    f"Missing or invalid optimal_threshold in model metadata for horizon {h_key}: "
                    f"{h_info.get('optimal_threshold')!r}."
                )
            t_space = self._resolve_threshold_space(h_info, h_key)
            self.threshold_spaces[h] = t_space
            if t_space == "raw":
                self._validate_calibrator(
                    self.calibrators[h], h, require_positive_slope=True
                )
                self.raw_thresholds[h] = float(raw_thresh)
                self.thresholds[h] = float(self.compute_calibrated_probability(raw_thresh, h))
            else:
                self._validate_calibrator(
                    self.calibrators[h], h, require_positive_slope=False
                )
                self.thresholds[h] = float(raw_thresh)

        # Load population baseline
        pop_path = os.path.join(self.config.model_dir, self.config.population_baseline_filename)
        if os.path.exists(pop_path):
            with open(pop_path, "r") as f:
                self.population_baseline = json.load(f)

        logger.info(
            f"RiskInferenceEngine loaded {len(self.models)} models for horizons: "
            f"{list(self.models.keys())} with {len(self.feature_names)} features."
        )

    def _resolve_threshold_space(self, h_info: Dict[str, Any], h_key: str) -> str:
        """Resolve whether optimal_threshold was tuned in 'raw' or 'calibrated' probability space."""
        has_h = "threshold_space" in h_info
        has_root = "threshold_space" in self.metadata
        valid_spaces = ("raw", "calibrated")

        def _validate_space(val: Any, source: str) -> str:
            if not isinstance(val, str):
                raise ValueError(
                    f"Invalid {source} threshold_space {val!r} for horizon {h_key}: expected 'raw' or 'calibrated'."
                )
            norm = val.strip().lower()
            if norm not in valid_spaces:
                raise ValueError(
                    f"Unsupported {source} threshold_space {val!r} for horizon {h_key}: expected 'raw' or 'calibrated'."
                )
            return norm

        if has_h or has_root:
            h_space = _validate_space(h_info["threshold_space"], "horizon") if has_h else None
            r_space = _validate_space(self.metadata["threshold_space"], "root") if has_root else None
            if h_space is not None and r_space is not None and h_space != r_space:
                raise ValueError(
                    f"Conflicting threshold_space metadata for horizon {h_key}: "
                    f"root={r_space!r} vs horizon={h_space!r}."
                )
            return h_space if h_space is not None else str(r_space)

        # Verified legacy provenance for pre-Batch-4A artifacts lacking explicit threshold_space
        schema_ver = str(self.metadata.get("schema_version", "")).strip()
        model_ver = str(self.metadata.get("model_version", "")).strip()
        meta_family = str(self.metadata.get("model_family", "")).strip().lower()

        # Legacy baseline XGBoost (train_and_serialize_models.py v1.0.0): raw validation thresholds
        if (
            schema_ver == "1.0.0"
            and model_ver == "1.0.0"
            and meta_family in ("", "xgboost")
            and "mad_best_kappa" in h_info
            and "pct_best_p95_count" in h_info
        ):
            return "raw"

        # Audited v1.1.0 multi-family artifacts (improved XGBoost, LightGBM, Random Forest): calibrated thresholds
        if schema_ver == "1.1.0" and (
            meta_family in ("lightgbm", "random_forest")
            or model_ver.startswith("2.0.0")
        ):
            return "calibrated"

        raise ValueError(
            f"Missing threshold_space in model metadata for horizon {h_key} and artifact provenance "
            f"(schema_version={schema_ver!r}, model_version={model_ver!r}, model_family={meta_family!r}) "
            "cannot be safely identified."
        )

    def _validate_calibrator(
        self,
        cal_info: Any,
        horizon_sec: int,
        *,
        require_positive_slope: bool = False,
    ) -> Tuple[float, float]:
        """Validate serialized Platt calibrator parameters and return finite (slope, intercept)."""
        if not isinstance(cal_info, dict) or not cal_info:
            raise ValueError(
                f"Missing calibrator parameters for horizon {horizon_sec}s."
            )

        coef = cal_info.get("coef")
        intercept = cal_info.get("intercept")

        if not isinstance(coef, (list, tuple)) or len(coef) != 1:
            raise ValueError(
                f"Missing or malformed calibrator 'coef' array for horizon {horizon_sec}s."
            )
        first_coef = coef[0]
        if isinstance(first_coef, (list, tuple)):
            if len(first_coef) != 1:
                raise ValueError(
                    f"Malformed nested calibrator 'coef' array for horizon {horizon_sec}s."
                )
            raw_w = first_coef[0]
        elif isinstance(first_coef, (dict, set)):
            raise ValueError(
                f"Malformed calibrator 'coef' entry for horizon {horizon_sec}s."
            )
        else:
            raw_w = first_coef

        if not isinstance(intercept, (list, tuple)) or len(intercept) != 1:
            raise ValueError(
                f"Missing or malformed calibrator 'intercept' array for horizon {horizon_sec}s."
            )
        raw_b = intercept[0]
        if isinstance(raw_b, (list, tuple, dict, set)):
            raise ValueError(
                f"Malformed calibrator 'intercept' entry for horizon {horizon_sec}s."
            )

        w = _parse_finite_float(raw_w)
        b = _parse_finite_float(raw_b)
        if w is None or b is None:
            raise ValueError(
                f"Non-finite calibrator parameters for horizon {horizon_sec}s."
            )

        if "classes" in cal_info:
            classes = cal_info.get("classes")
            if (
                not isinstance(classes, (list, tuple))
                or len(classes) != 2
                or any(isinstance(c, bool) or not isinstance(c, int) for c in classes)
                or list(classes) != [0, 1]
            ):
                raise ValueError(
                    f"Unsupported calibrator class ordering {classes!r} for horizon {horizon_sec}s; expected [0, 1]."
                )

        if require_positive_slope and w <= 0.0:
            raise ValueError(
                f"Legacy 'raw' threshold_space requires strictly positive calibrator slope "
                f"for horizon {horizon_sec}s, got w={w!r}."
            )

        return float(w), float(b)

    def compute_calibrated_probability(self, raw_prob: float, horizon_sec: int) -> float:
        """Apply validation-fitted logistic calibrator: p_cal = 1 / (1 + exp(-(w * p + b)))."""
        raw_val = _parse_finite_float(raw_prob)
        if raw_val is None or raw_val < 0.0 or raw_val > 1.0:
            raise ValueError(
                f"Invalid or out-of-range raw probability {raw_prob!r} for horizon {horizon_sec}s; expected finite float in [0.0, 1.0]."
            )

        cal_info = self.calibrators.get(horizon_sec)
        w, b = self._validate_calibrator(
            cal_info, horizon_sec, require_positive_slope=False
        )
        logit = w * raw_val + b
        # Numerically stable sigmoid
        if logit >= 0:
            p_cal = 1.0 / (1.0 + math.exp(-logit))
        else:
            exp_z = math.exp(logit)
            p_cal = exp_z / (1.0 + exp_z)
        if not math.isfinite(p_cal) or p_cal < 0.0 or p_cal > 1.0:
            raise ValueError(
                f"Calibrated probability {p_cal!r} out of valid range for horizon {horizon_sec}s."
            )
        return float(p_cal)

    def map_score_to_tiers(
        self,
        calibrated_prob: float,
        horizon_sec: int = 120,
    ) -> Tuple[Optional[float], str, int]:
        """Map calibrated probability to continuous risk score [0, 100], risk tier, and polling tier.

        Precision policy: evaluate tier boundaries and return ``risk_score`` using the
        unrounded float value ``calibrated_prob * 100.0`` so ``risk_score``, ``risk_tier``,
        and exposed ``calibrated_probability`` remain consistent around boundary values.
        """
        cal_val = _parse_finite_float(calibrated_prob)
        if cal_val is None or cal_val < 0.0 or cal_val > 1.0:
            return None, "INSUFFICIENT_EVIDENCE", 0

        risk_score = float(cal_val * 100.0)
        if risk_score < 0.0:
            risk_score = 0.0
        elif risk_score > 100.0:
            risk_score = 100.0

        # Map to shared risk tiers independently of each model's binary threshold
        if risk_score < self.config.quiescent_max_score:
            risk_tier = "QUIESCENT"
            polling_tier = 0
        elif risk_score < self.config.suspicious_min_score:
            risk_tier = "NORMAL_TRANSIT"
            polling_tier = 1
        elif risk_score < self.config.critical_min_score:
            risk_tier = "SUSPICIOUS"
            polling_tier = 2
        else:
            risk_tier = "CRITICAL"
            polling_tier = 3

        return risk_score, risk_tier, polling_tier

    def predict_window(
        self,
        curr_window: Union[pd.Series, Dict[str, Any]],
        prev_window: Optional[Union[pd.Series, Dict[str, Any]]] = None,
        user_baseline: Optional[Dict[str, Dict[str, Any]]] = None,
        user_context: Optional[Dict[str, Any]] = None,
        horizon_sec: int = 120,
        safe_area: Optional[Any] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Perform manual or automated prediction on a single 120-second analysis window."""
        if horizon_sec not in self.models:
            raise ValueError(
                f"Unsupported horizon: {horizon_sec}s. Available: {list(self.models.keys())}"
            )

        u_ctx = user_context.copy() if user_context else {}
        user_id = str(curr_window.get("user_id", u_ctx.get("user_id", "default_user")))
        stored_profile = (
            self.load_user_profile(user_id)
            if user_id not in ("default_user", "unknown_user", "")
            else None
        )

        # Determine effective baseline and profile mode
        if user_baseline is not None:
            baseline = user_baseline
            is_custom_baseline = (baseline != self.population_baseline)
        elif stored_profile and stored_profile.get("trip_count", 0) >= self.config.min_warmup_trips:
            baseline = stored_profile.get("baseline_distribution", self.population_baseline)
            is_custom_baseline = True
        else:
            baseline = self.population_baseline
            is_custom_baseline = False

        if not baseline:
            raise ValueError("No valid user baseline or population baseline available for prediction.")

        # Determine profile_mode and cold_start_status
        if "profile_mode" in u_ctx:
            profile_mode = u_ctx["profile_mode"]
        elif is_custom_baseline:
            profile_mode = "PERSONALIZED"
        else:
            profile_mode = "COLD_START"

        if "cold_start_status" in u_ctx:
            cold_start_status = u_ctx["cold_start_status"]
        elif profile_mode == "PERSONALIZED":
            cold_start_status = stored_profile.get("cold_start_status", "ML_DRIVEN") if stored_profile else "ML_DRIVEN"
        else:
            cold_start_status = "COLD_START"

        trip_count = u_ctx.get(
            "trip_count",
            stored_profile.get("trip_count", 0) if stored_profile else (0 if profile_mode == "COLD_START" else 7),
        )
        baseline_type = "PERSONALIZED" if profile_mode == "PERSONALIZED" else "POPULATION"

        u_ctx["profile_mode"] = profile_mode
        u_ctx["cold_start_status"] = cold_start_status
        u_ctx["trip_count"] = trip_count

        # Guard against cross-segment lag feature leakage if caller explicitly provides prev_window
        effective_prev_win = prev_window
        if (
            prev_window is not None
            and "segment_id" in curr_window
            and "segment_id" in prev_window
            and curr_window.get("segment_id") != prev_window.get("segment_id")
        ):
            effective_prev_win = None

        # 1. Extract exact 49 features matching training pipeline
        feats = extract_prediction_features(
            curr_window=curr_window,
            prev_window=effective_prev_win,
            baselines=baseline,
            user_context=u_ctx,
            config=self.risk_cfg,
        )

        # Determine whether the window has sufficient kinematic evidence to score reliably
        if "is_kinematically_evaluable" not in curr_window:
            is_window_evaluable = True
        else:
            raw_eval = curr_window["is_kinematically_evaluable"]
            if isinstance(raw_eval, (bool, np.bool_)):
                is_window_evaluable = bool(raw_eval)
            elif isinstance(raw_eval, str):
                is_window_evaluable = raw_eval.strip().lower() == "true"
            else:
                eval_num = _parse_finite_float(raw_eval)
                is_window_evaluable = eval_num is not None and eval_num != 0.0

        # 2. Construct feature vector and DataFrame with exact feature ordering (replace +/-Inf with NaN)
        feature_vector = []
        for c in self.feature_names:
            raw_v = feats.get(c, np.nan)
            if raw_v is None or pd.isna(raw_v):
                feature_vector.append(np.nan)
            else:
                fin_v = _parse_finite_float(raw_v)
                feature_vector.append(fin_v if fin_v is not None else np.nan)
        feat_df = pd.DataFrame([feature_vector], columns=self.feature_names)

        # 3 & 4. Model inference and tier mapping (gated on kinematic evaluability)
        threshold = float(self.thresholds[horizon_sec])
        raw_prob: Optional[float] = None
        cal_prob: Optional[float] = None
        if is_window_evaluable:
            if self.model_type == "lightgbm":
                raw_prob = float(self.models[horizon_sec].predict(feat_df)[0])
            elif self.model_type == "random_forest":
                probs = self.models[horizon_sec].predict_proba(feat_df)
                raw_prob = float(probs[0, 1])
            else:
                dmatrix = xgb.DMatrix(feat_df)
                booster = self.models[horizon_sec]
                if horizon_sec not in self.best_iterations:
                    raise ValueError(
                        f"Missing best_iteration for XGBoost horizon {horizon_sec}s."
                    )
                best_iter = self.best_iterations[horizon_sec]
                raw_prob = float(
                    booster.predict(dmatrix, iteration_range=(0, best_iter + 1))[0]
                )
            cal_prob = self.compute_calibrated_probability(raw_prob, horizon_sec)
            binary_pred = 1 if cal_prob >= threshold else 0
            risk_score, risk_tier, polling_tier = self.map_score_to_tiers(cal_prob, horizon_sec)
            if risk_score is None or risk_tier not in ("QUIESCENT", "NORMAL_TRANSIT", "SUSPICIOUS", "CRITICAL"):
                raise ValueError(
                    f"Invalid tier mapping output for calibrated probability {cal_prob!r}."
                )
        else:
            binary_pred = 0
            risk_score = 0.0
            risk_tier = "QUIESCENT"
            polling_tier = 0

        # 5. Behavioral movement pattern classification (independent geometric assessment)
        if isinstance(curr_window, (pd.Series, dict)):
            curr_df = pd.DataFrame([dict(curr_window)])
        else:
            curr_df = curr_window.copy()
        behavior_req_cols = {
            "window_id": str(curr_window.get("window_id", "w_0")),
            "user_id": str(curr_window.get("user_id", "u_0")),
            "trajectory_id": str(curr_window.get("trajectory_id", "t_0")),
            "segment_id": str(curr_window.get("segment_id", "s_0")),
            "window_index": int(curr_window.get("window_index", 0)),
            "is_full_window": bool(curr_window.get("is_full_window", True)),
            "path_distance_m": 0.0,
            "bbox_diagonal_m": 0.0,
            "bbox_width_m": 0.0,
            "bbox_height_m": 0.0,
            "is_kinematically_evaluable": True,
            "has_extreme_kinematic_transition": False,
            "path_closure_ratio": 0.0,
            "pacing_tendency": 0.0,
            "backtracking_tendency": 0.0,
            "loop_metric": 0.0,
            "entropy_directional": 0.0,
            "heading_variability": 0.0,
            "turn_frequency": 0.0,
            "heading_change_mean": 0.0,
            "straight_line_displacement_m": 0.0,
            "mean_speed_mps": 0.0,
        }
        for col, default_val in behavior_req_cols.items():
            if col not in curr_df.columns:
                curr_df[col] = default_val
        curr_df["is_kinematically_evaluable"] = bool(is_window_evaluable)
        behavior_df = classify_behavior_dataframe(curr_df, self.behavior_cfg)
        behavior_pattern = "NORMAL"
        behavior_conf = 1.0
        if not behavior_df.empty:
            if "behavior_class" in behavior_df.columns and pd.notna(behavior_df.iloc[0]["behavior_class"]):
                behavior_pattern = str(behavior_df.iloc[0]["behavior_class"])
                conf_col = f"{behavior_pattern.lower()}_confidence"
                if conf_col in behavior_df.columns and pd.notna(behavior_df.iloc[0][conf_col]):
                    behavior_conf = float(behavior_df.iloc[0][conf_col])
                elif "behavior_confidence" in behavior_df.columns and pd.notna(behavior_df.iloc[0]["behavior_confidence"]):
                    behavior_conf = float(behavior_df.iloc[0]["behavior_confidence"])
                elif behavior_pattern == "INSUFFICIENT_EVIDENCE":
                    behavior_conf = 0.0
            elif "assigned_behavior_pattern" in behavior_df.columns and pd.notna(behavior_df.iloc[0]["assigned_behavior_pattern"]):
                behavior_pattern = str(behavior_df.iloc[0]["assigned_behavior_pattern"])
                if "behavior_confidence" in behavior_df.columns and pd.notna(behavior_df.iloc[0]["behavior_confidence"]):
                    behavior_conf = float(behavior_df.iloc[0]["behavior_confidence"])

        # 6. Extract top contributing features for explainability
        top_features = []
        for feat in ["max_mad_z_score", "p95_exceedance_count", "mean_speed_mps", "tortuosity_index"]:
            fin_feat = _parse_finite_float(feats.get(feat))
            if fin_feat is not None:
                top_features.append({"feature": feat, "value": round(fin_feat, 3)})

        # 7. Assemble RiskScoreOutput conforming to shared/schema.json
        window_start = str(curr_window.get("start_time", ""))
        window_end = str(curr_window.get("end_time", ""))
        user_id = str(curr_window.get("user_id", u_ctx.get("user_id", "unknown_user")))

        eval_status = (
            EvaluationStatus.WINDOW_EVALUATED.value
            if is_window_evaluable
            else EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        )
        output_ts = window_end or datetime.now(timezone.utc).isoformat()

        trigger_state: Dict[str, Any] = {
            "window_seconds": int(self.config.window_duration_sec),
            "horizon_sec": horizon_sec,
            "decision_threshold": threshold,
            # Retain full calibrated/raw probability precision so trigger_state, risk_score,
            # risk_tier, and binary_alert cannot contradict one another from display rounding.
            "calibrated_probability": float(cal_prob) if cal_prob is not None else None,
            "raw_probability": float(raw_prob) if raw_prob is not None else None,
            "binary_alert": bool(binary_pred),
            "status": eval_status,
        }
        if not is_window_evaluable:
            trigger_state["reason"] = "NON_EVALUABLE_KINEMATIC_WINDOW"

        explainability: Dict[str, Any] = {
            "top_features": top_features,
            "behavior_classification": behavior_pattern,
            "disclaimer": (
                "Associational kinematic excursion prediction relative to learned baseline. "
                "Reflects mathematical outlier trajectory probability, NOT clinical dementia or wandering."
            ),
        }
        metadata_block: Dict[str, Any] = {
            "window_id": str(curr_window.get("window_id", "")),
            "segment_id": str(curr_window.get("segment_id", "")),
            "window_index": int(curr_window.get("window_index", 0)),
            "start_time": window_start,
            "end_time": window_end,
            "profile_mode": profile_mode,
            "cold_start_status": cold_start_status,
            "trip_count": trip_count,
            "baseline_type": baseline_type,
            "evidence_status": eval_status,
            "evaluation_status": eval_status,
        }
        if not is_window_evaluable:
            explainability["status"] = "INSUFFICIENT_EVIDENCE"
            explainability["message"] = (
                "Kinematic window has insufficient movement or duration evidence; "
                "model excursion scoring was withheld."
            )

        output = {
            "user_id": user_id,
            "timestamp": output_ts,
            "evaluation_status": eval_status,
            "is_fresh_evaluation": bool(is_window_evaluable),
            "is_carried_forward": False,
            "evaluation_timestamp": output_ts,
            "source_window_id": metadata_block["window_id"],
            "source_segment_id": metadata_block["segment_id"],
            "source_window_index": metadata_block["window_index"],
            "risk_tier": risk_tier,
            "risk_score": risk_score,
            "polling_tier": polling_tier,
            "predicted_lead_time_sec": float(horizon_sec) if binary_pred == 1 else None,
            "battery_override_active": False,
            "kinematic_features": {
                "mean_speed_mps": _safe_round(curr_window.get("mean_speed_mps", 0.0), 2),
                "tortuosity_index": _safe_round(curr_window.get("tortuosity_index", 1.0), 2),
                "entropy_directional": _safe_round(curr_window.get("entropy_directional", 0.0), 2),
                "straight_line_displacement_m": _safe_round(
                    curr_window.get("straight_line_displacement_m", 0.0), 1
                ),
                "path_distance_m": _safe_round(curr_window.get("path_distance_m", 0.0), 1),
                "max_mad_z_score": _safe_round(feats.get("max_mad_z_score", 0.0), 2),
                "behavioral_indicator": behavior_pattern,
                "behavioral_confidence": _safe_round(behavior_conf, 3, default=0.0),
            },
            "trigger_state": trigger_state,
            "explainability": explainability,
            "metadata": metadata_block,
        }

        # 7. Evaluate orthogonal geospatial and familiarity context
        lat_val = (
            latitude if latitude is not None
            else curr_window.get("latitude", curr_window.get("lat"))
        )
        lon_val = (
            longitude if longitude is not None
            else curr_window.get("longitude", curr_window.get("lon", curr_window.get("lng")))
        )
        parsed_lat = _parse_finite_float(lat_val)
        parsed_lon = _parse_finite_float(lon_val)
        if (
            parsed_lat is not None
            and parsed_lon is not None
            and -90.0 <= parsed_lat <= 90.0
            and -180.0 <= parsed_lon <= 180.0
        ):
            effective_lat = parsed_lat
            effective_lon = parsed_lon
        else:
            effective_lat = None
            effective_lon = None
        effective_safe = safe_area if safe_area is not None else self.get_user_safe_area(user_id)

        geo_ctx = self.evaluate_geospatial_context(
            lat=effective_lat,
            lon=effective_lon,
            user_id=user_id,
            user_profile=stored_profile,
            safe_area=effective_safe,
        )

        output["safe_area_state"] = geo_ctx["safe_area_state"]
        output["familiarity_state"] = geo_ctx["familiarity_state"]
        output["geospatial_context"] = geo_ctx
        output["metadata"]["safe_area_state"] = geo_ctx["safe_area_state"]
        output["metadata"]["familiarity_state"] = geo_ctx["familiarity_state"]

        # 8. Deterministic decision interpretation (preserve INSUFFICIENT_EVIDENCE on non-evaluable windows)
        if not is_window_evaluable:
            reason_text = (
                "Kinematic window has insufficient movement or duration evidence "
                "for reliable ML risk scoring."
            )
            display_text = "INSUFFICIENT EVIDENCE (NON-EVALUABLE WINDOW)"
            output["decision_state"] = "INSUFFICIENT_EVIDENCE"
            output["display_state"] = display_text
            output["human_readable_reason"] = reason_text
            output["decision"] = {
                "decision_state": "INSUFFICIENT_EVIDENCE",
                "display_state": display_text,
                "severity_level": "INFO",
                "headline": "Insufficient Kinematic Evidence",
                "reason": reason_text,
                "behavioral_tier": "QUIESCENT",
                "safe_area_state": geo_ctx["safe_area_state"],
                "familiarity_state": geo_ctx["familiarity_state"],
            }
            output["metadata"]["decision_state"] = "INSUFFICIENT_EVIDENCE"
            output["metadata"]["headline"] = "Insufficient Kinematic Evidence"
        else:
            dec = interpret_decision(output, self.decision_cfg)
            output["decision_state"] = dec.decision_state
            output["display_state"] = dec.display_state
            output["human_readable_reason"] = dec.reason
            output["decision"] = dec.to_dict()
            output["metadata"]["decision_state"] = dec.decision_state
            output["metadata"]["headline"] = dec.headline

        return _sanitize_json_value(output)

    def _build_insufficient_telemetry_output(
        self,
        *,
        user_id: str,
        timestamp_str: str,
        lat_val: Optional[float],
        lon_val: Optional[float],
        geo_ctx: Dict[str, Any],
        loop_evidence: Any,
        hr_evidence: Any,
        trigger_status: str,
        trigger_reason: str,
        display_state: str,
        headline: str,
        human_reason: str,
        evaluation_status: str = EvaluationStatus.INSUFFICIENT_EVIDENCE.value,
        points_accumulated: Optional[int] = None,
        buffer_duration_sec: Optional[float] = None,
        allow_loop_escalation: bool = False,
    ) -> Dict[str, Any]:
        """Build a standardized JSON-safe INSUFFICIENT_EVIDENCE response."""
        kin_features: Dict[str, Any] = {"status": "INSUFFICIENT_EVIDENCE"}
        if points_accumulated is not None:
            kin_features["points_accumulated"] = int(points_accumulated)
        if buffer_duration_sec is not None:
            kin_features["buffer_duration_sec"] = round(float(buffer_duration_sec), 1)

        out = {
            "loop_evidence": loop_evidence.to_dict() if loop_evidence is not None else None,
            "heart_rate_evidence": hr_evidence.to_dict() if hr_evidence is not None else None,
            "user_id": user_id,
            "timestamp": timestamp_str,
            "evaluation_status": evaluation_status,
            "is_fresh_evaluation": False,
            "is_carried_forward": False,
            "evaluation_timestamp": None,
            "source_window_id": None,
            "source_segment_id": None,
            "source_window_index": None,
            "risk_tier": "QUIESCENT",
            "risk_score": 0.0,
            "polling_tier": 0,
            "predicted_lead_time_sec": None,
            "battery_override_active": False,
            "location": (
                {"lat": lat_val, "lng": lon_val}
                if lat_val is not None and lon_val is not None
                else None
            ),
            "kinematic_features": kin_features,
            "trigger_state": {
                "status": trigger_status,
                "reason": trigger_reason,
                "calibrated_probability": None,
                "raw_probability": None,
            },
            "explainability": {
                "status": "INSUFFICIENT_EVIDENCE",
                "message": human_reason,
            },
            "safe_area_state": geo_ctx["safe_area_state"],
            "familiarity_state": geo_ctx["familiarity_state"],
            "geospatial_context": geo_ctx,
            "metadata": {
                "profile_mode": "COLD_START",
                "cold_start_status": "COLD_START",
                "trip_count": 0,
                "baseline_type": "POPULATION",
                "safe_area_state": geo_ctx["safe_area_state"],
                "familiarity_state": geo_ctx["familiarity_state"],
                "evidence_status": EvaluationStatus.INSUFFICIENT_EVIDENCE.value,
                "evaluation_status": evaluation_status,
                "is_fresh_evaluation": False,
                "is_carried_forward": False,
            },
            "decision_state": "INSUFFICIENT_EVIDENCE",
            "display_state": display_state,
            "human_readable_reason": human_reason,
            "decision": {
                "decision_state": "INSUFFICIENT_EVIDENCE",
                "display_state": display_state,
                "severity_level": "INFO",
                "headline": headline,
                "reason": human_reason,
                "behavioral_tier": "QUIESCENT",
                "safe_area_state": geo_ctx["safe_area_state"],
                "familiarity_state": geo_ctx["familiarity_state"],
            },
        }
        if allow_loop_escalation and loop_evidence is not None and loop_evidence.is_looping:
            dec = interpret_decision(out, self.decision_cfg)
            out["decision_state"] = dec.decision_state
            out["display_state"] = dec.display_state
            out["human_readable_reason"] = dec.reason
            out["decision"] = dec.to_dict()
        return _sanitize_json_value(out)

    def _finalize_and_predict_bucket(
        self,
        *,
        user_id: str,
        closed_pts: List[Dict[str, Any]],
        seg_id: str,
        seg_w_idx: int,
        is_full_window: bool,
        coord_point: Dict[str, Any],
        effective_safe: Optional[Any],
        loop_evidence: Any,
        hr_evidence: Any,
        require_evaluable: bool = False,
        update_last_risk_output: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Extract features, evaluate risk, and persist history for a finalized 120s bucket."""
        pts_df = pd.DataFrame(closed_pts)
        t_win_start = _parse_utc_timestamp(closed_pts[0]["timestamp"])
        t_win_end = _parse_utc_timestamp(closed_pts[-1]["timestamp"])
        if t_win_start is None or t_win_end is None:
            return None

        user_hist = self.window_histories.setdefault(user_id, [])
        global_w_idx = len(user_hist)
        win_id = f"{user_id}_w_{global_w_idx}"
        traj_id = f"{user_id}_stream"

        dt_series = (pts_df["timestamp"] - pts_df["timestamp"].shift(1)).dt.total_seconds().fillna(0.0)
        time_diffs = dt_series.to_numpy(dtype=np.float64)

        win_features = compute_window_features_dict(
            window_id=win_id,
            user_id=user_id,
            trajectory_id=traj_id,
            segment_id=seg_id,
            window_index=int(seg_w_idx),
            is_full_window=bool(is_full_window),
            lats=pts_df["latitude"].to_numpy(dtype=np.float64),
            lons=pts_df["longitude"].to_numpy(dtype=np.float64),
            ts=pts_df["timestamp"].to_numpy(),
            dts=time_diffs,
            config=self.feature_cfg,
        )
        if require_evaluable and not bool(win_features.get("is_kinematically_evaluable", False)):
            return None

        coord_lat = float(coord_point["latitude"])
        coord_lon = float(coord_point["longitude"])
        win_features["start_time"] = t_win_start.isoformat()
        win_features["end_time"] = t_win_end.isoformat()
        win_features["latitude"] = coord_lat
        win_features["longitude"] = coord_lon

        # Previous window for lag features (must belong to same continuous segment and be consecutive)
        prev_candidate = user_hist[-1] if user_hist else None
        prev_win = (
            prev_candidate
            if (
                prev_candidate
                and prev_candidate.get("segment_id") == seg_id
                and int(seg_w_idx) == int(prev_candidate.get("window_index", -1)) + 1
            )
            else None
        )

        stored_prof = self.load_user_profile(user_id)
        if stored_prof and stored_prof.get("trip_count", 0) >= self.config.min_warmup_trips:
            user_base = stored_prof.get("baseline_distribution", self.population_baseline)
            prof_mode = "PERSONALIZED"
            cs_status = stored_prof.get("cold_start_status", "ML_DRIVEN")
            t_count = stored_prof.get("trip_count", 7)
        else:
            user_base = self.population_baseline
            prof_mode = "COLD_START"
            cs_status = "COLD_START"
            t_count = 0

        u_ctx = {
            "user_id": user_id,
            "trip_count": t_count,
            "profile_mode": prof_mode,
            "cold_start_status": cs_status,
        }

        risk_out = self.predict_window(
            curr_window=win_features,
            prev_window=prev_win,
            user_baseline=user_base,
            user_context=u_ctx,
            horizon_sec=self.config.default_horizon_sec,
            safe_area=effective_safe,
            latitude=coord_lat,
            longitude=coord_lon,
        )
        risk_out["location"] = {"lat": coord_lat, "lng": coord_lon}
        risk_out["loop_evidence"] = loop_evidence.to_dict()
        risk_out["heart_rate_evidence"] = hr_evidence.to_dict()
        if risk_out.get("decision_state") != "INSUFFICIENT_EVIDENCE" or loop_evidence.is_looping:
            dec = interpret_decision(risk_out, self.decision_cfg)
            risk_out["decision_state"] = dec.decision_state
            risk_out["display_state"] = dec.display_state
            risk_out["human_readable_reason"] = dec.reason
            risk_out["decision"] = dec.to_dict()
            if "metadata" in risk_out:
                risk_out["metadata"]["decision_state"] = dec.decision_state
                risk_out["metadata"]["headline"] = dec.headline

        risk_out = _sanitize_json_value(risk_out)
        user_hist.append(win_features)
        self.prediction_histories.setdefault(user_id, []).append(risk_out)
        if update_last_risk_output:
            if (risk_out.get("trigger_state") or {}).get("calibrated_probability") is not None:
                self.last_risk_outputs[user_id] = risk_out
            else:
                self.last_risk_outputs.pop(user_id, None)
        return risk_out

    def predict_telemetry_reading(
        self, payload: Dict[str, Any], safe_area: Optional[Any] = None
    ) -> Dict[str, Any]:
        """Ingest a single TelemetryPayload reading and evaluate risk if window is ready."""
        user_id = str(payload.get("user_id", "default_user"))

        sig_status = payload.get("signal_status") or {}
        if not isinstance(sig_status, dict):
            sig_status = {}
        sig_state = sig_status.get("state", "VALID")
        effective_safe = safe_area if safe_area is not None else self.get_user_safe_area(user_id)

        raw_ts = payload.get("timestamp")
        if "timestamp" in payload and raw_ts is not None:
            ts_utc = _parse_utc_timestamp(raw_ts)
        else:
            ts_utc = pd.Timestamp.now(tz="UTC")

        loc = payload.get("location") or {}
        if not isinstance(loc, dict):
            loc = {}
        lat_val = _parse_finite_float(loc.get("lat"))
        lon_val = _parse_finite_float(loc.get("lng"))
        has_valid_coords = (
            lat_val is not None
            and lon_val is not None
            and -90.0 <= lat_val <= 90.0
            and -180.0 <= lon_val <= 180.0
        )
        eval_lat = lat_val if has_valid_coords else None
        eval_lon = lon_val if has_valid_coords else None

        alt_raw = loc.get("altitude_m")
        alt_val = 0.0 if alt_raw is None else _parse_finite_float(alt_raw)
        has_valid_alt = alt_val is not None

        sensor = payload.get("sensor_metrics") or {}
        if not isinstance(sensor, dict):
            sensor = {}
        speed_val = _parse_finite_float(sensor.get("speed_mps", 0.0))
        if sig_state == "DEGRADED_SIGNAL":
            # Never fabricate valid 5.0m GPS accuracy when omitted on degraded telemetry
            acc_raw = sensor.get("horizontal_accuracy_m")
            has_missing_acc = acc_raw is None
        else:
            acc_raw = sensor.get("horizontal_accuracy_m", 5.0)
            has_missing_acc = False
        acc_val = _parse_finite_float(acc_raw)
        heading_val = _parse_finite_float(sensor.get("heading_deg", 0.0))
        has_valid_acc = acc_val is not None and acc_val >= 0.0
        has_valid_sensor = (
            speed_val is not None
            and speed_val >= 0.0
            and has_valid_acc
            and heading_val is not None
            and 0.0 <= heading_val <= 360.0
        )

        wearable_metrics = payload.get("wearable_metrics")
        if user_id not in self.user_hr_baselines:
            db_base = load_user_baseline_from_db(user_id)
            if db_base:
                self.user_hr_baselines[user_id] = db_base
        user_hr_base = self.user_hr_baselines.get(user_id)

        # Read existing history without pre-allocating an empty list for rejected packets
        hist_buf = self.trajectory_history_buffers.get(user_id, [])

        # Validate timestamp before mutating any state
        if ts_utc is None:
            fallback_ts = datetime.now(timezone.utc).isoformat()
            geo_ctx = self.evaluate_geospatial_context(
                lat=eval_lat, lon=eval_lon, user_id=user_id, safe_area=effective_safe
            )
            loop_ev = self.loop_detector.evaluate_points(hist_buf)
            hr_ev = evaluate_heart_rate(
                reading=wearable_metrics,
                current_speed_mps=speed_val if speed_val is not None and speed_val >= 0.0 else 0.0,
                baseline=user_hr_base,
                current_timestamp=fallback_ts,
                config=self.hr_config,
            )
            return self._build_insufficient_telemetry_output(
                user_id=user_id,
                timestamp_str=fallback_ts,
                lat_val=eval_lat,
                lon_val=eval_lon,
                geo_ctx=geo_ctx,
                loop_evidence=loop_ev,
                hr_evidence=hr_ev,
                trigger_status=EvaluationStatus.ACCUMULATING_WINDOW.value,
                trigger_reason="INVALID_TIMESTAMP",
                display_state="INSUFFICIENT EVIDENCE (INVALID TIMESTAMP)",
                headline="Invalid Telemetry Timestamp",
                human_reason="Telemetry timestamp is missing or unparseable; reading ignored.",
            )

        timestamp_str = ts_utc.isoformat()
        safe_speed = speed_val if (speed_val is not None and speed_val >= 0.0) else 0.0

        # Reject duplicate or out-of-order timestamps without mutating streaming buffers
        last_ts = self.last_valid_timestamps.get(user_id)
        if last_ts is not None and ts_utc <= last_ts:
            is_dup = ts_utc == last_ts
            geo_ctx = self.evaluate_geospatial_context(
                lat=eval_lat, lon=eval_lon, user_id=user_id, safe_area=effective_safe
            )
            loop_ev = self.loop_detector.evaluate_points(hist_buf)
            hr_ev = evaluate_heart_rate(
                reading=wearable_metrics,
                current_speed_mps=safe_speed,
                baseline=user_hr_base,
                current_timestamp=timestamp_str,
                config=self.hr_config,
            )
            return self._build_insufficient_telemetry_output(
                user_id=user_id,
                timestamp_str=timestamp_str,
                lat_val=eval_lat,
                lon_val=eval_lon,
                geo_ctx=geo_ctx,
                loop_evidence=loop_ev,
                hr_evidence=hr_ev,
                trigger_status="IGNORED_DUPLICATE_TIMESTAMP" if is_dup else "IGNORED_OUT_OF_ORDER_TIMESTAMP",
                trigger_reason="DUPLICATE_TIMESTAMP" if is_dup else "OUT_OF_ORDER_TIMESTAMP",
                display_state=(
                    "INSUFFICIENT EVIDENCE (DUPLICATE TIMESTAMP)"
                    if is_dup
                    else "INSUFFICIENT EVIDENCE (OUT-OF-ORDER TIMESTAMP)"
                ),
                headline="Duplicate Reading Ignored" if is_dup else "Out-of-Order Reading Ignored",
                human_reason=(
                    f"Telemetry timestamp {timestamp_str} was ignored because it is "
                    f"{'equal to' if is_dup else 'earlier than'} the latest processed timestamp."
                ),
            )

        if sig_state not in ("VALID", "DEGRADED_SIGNAL"):
            geo_ctx = self.evaluate_geospatial_context(
                lat=eval_lat, lon=eval_lon, user_id=user_id, safe_area=effective_safe
            )
            loop_ev = self.loop_detector.evaluate_points(hist_buf)
            hr_ev = evaluate_heart_rate(
                reading=wearable_metrics,
                current_speed_mps=safe_speed,
                baseline=user_hr_base,
                current_timestamp=timestamp_str,
                config=self.hr_config,
            )
            return self._build_insufficient_telemetry_output(
                user_id=user_id,
                timestamp_str=timestamp_str,
                lat_val=eval_lat,
                lon_val=eval_lon,
                geo_ctx=geo_ctx,
                loop_evidence=loop_ev,
                hr_evidence=hr_ev,
                trigger_status="INVALID_SIGNAL_STATE",
                trigger_reason="INVALID_SIGNAL_STATE",
                display_state="INSUFFICIENT EVIDENCE (INVALID SIGNAL STATE)",
                headline="Invalid Signal State",
                human_reason=f"Unsupported signal_status.state={sig_state!r}; reading ignored.",
            )

        # Reject missing/invalid coordinates or sensor bounds on VALID signal without fabricating (0, 0)
        if sig_state == "VALID" and (not has_valid_coords or not has_valid_alt or not has_valid_sensor):
            geo_ctx = self.evaluate_geospatial_context(
                lat=eval_lat, lon=eval_lon, user_id=user_id, safe_area=effective_safe
            )
            loop_ev = self.loop_detector.evaluate_points(hist_buf)
            hr_ev = evaluate_heart_rate(
                reading=wearable_metrics,
                current_speed_mps=safe_speed,
                baseline=user_hr_base,
                current_timestamp=timestamp_str,
                config=self.hr_config,
            )
            reason_code = "MISSING_OR_INVALID_COORDINATES" if not has_valid_coords else "INVALID_SENSOR_METRICS"
            return self._build_insufficient_telemetry_output(
                user_id=user_id,
                timestamp_str=timestamp_str,
                lat_val=eval_lat,
                lon_val=eval_lon,
                geo_ctx=geo_ctx,
                loop_evidence=loop_ev,
                hr_evidence=hr_ev,
                trigger_status=EvaluationStatus.ACCUMULATING_WINDOW.value,
                trigger_reason=reason_code,
                display_state="ACCUMULATING WINDOW (INSUFFICIENT EVIDENCE)",
                headline="Invalid or Missing Telemetry Point",
                human_reason="Telemetry reading lacked valid finite coordinates or sensor values and was not buffered.",
                points_accumulated=len(self.point_buffers.get(user_id, [])),
            )

        # Validate IMU displacement on DEGRADED_SIGNAL before updating state
        imu_metrics = payload.get("imu_metrics")
        disp_val = 0.0
        if sig_state == "DEGRADED_SIGNAL" and imu_metrics:
            if not isinstance(imu_metrics, dict):
                imu_metrics = None
            elif "net_displacement_m" in imu_metrics and imu_metrics.get("net_displacement_m") is not None:
                parsed_disp = _parse_finite_float(imu_metrics.get("net_displacement_m"))
                if parsed_disp is None or parsed_disp < 0.0:
                    geo_ctx = self.evaluate_geospatial_context(
                        lat=eval_lat, lon=eval_lon, user_id=user_id, safe_area=effective_safe
                    )
                    loop_ev = self.loop_detector.evaluate_points(hist_buf)
                    hr_ev = evaluate_heart_rate(
                        reading=wearable_metrics,
                        current_speed_mps=safe_speed,
                        baseline=user_hr_base,
                        current_timestamp=timestamp_str,
                        config=self.hr_config,
                    )
                    return self._build_insufficient_telemetry_output(
                        user_id=user_id,
                        timestamp_str=timestamp_str,
                        lat_val=eval_lat,
                        lon_val=eval_lon,
                        geo_ctx=geo_ctx,
                        loop_evidence=loop_ev,
                        hr_evidence=hr_ev,
                        trigger_status="INVALID_IMU_METRICS",
                        trigger_reason="INVALID_IMU_METRICS",
                        display_state="INSUFFICIENT EVIDENCE (INVALID IMU METRICS)",
                        headline="Invalid IMU Displacement",
                        human_reason="IMU net displacement must be a finite non-negative value.",
                    )
                disp_val = parsed_disp

        # Update monotonic timestamp and trajectory history buffer only with valid coordinates & accuracy
        pre_append_hist = list(hist_buf)
        self.last_valid_timestamps[user_id] = ts_utc
        if has_valid_coords and has_valid_acc:
            hist_buf = self.trajectory_history_buffers.setdefault(user_id, [])
            hist_buf.append({
                "latitude": lat_val,
                "longitude": lon_val,
                "timestamp": ts_utc,
                "speed_mps": safe_speed,
                "horizontal_accuracy_m": acc_val,
            })
            if len(hist_buf) > 1:
                cutoff = ts_utc - pd.Timedelta(seconds=1200)
                hist_buf[:] = [
                    p
                    for p in hist_buf
                    if (_parse_utc_timestamp(p.get("timestamp")) or ts_utc) >= cutoff
                ][-500:]

        loop_evidence = self.loop_detector.evaluate_points(hist_buf)

        # Evaluate wearable heart rate telemetry against personal baseline
        hr_evidence = evaluate_heart_rate(
            reading=wearable_metrics,
            current_speed_mps=safe_speed,
            baseline=user_hr_base,
            current_timestamp=timestamp_str,
            config=self.hr_config,
        )

        # 1. Check Signal Degradation Contract
        if sig_state == "DEGRADED_SIGNAL":
            last_out = self.last_risk_outputs.get(user_id)
            pdr_tier = 1
            if imu_metrics:
                if disp_val > 50.0:
                    pdr_tier = 3
                elif disp_val > 25.0:
                    pdr_tier = 2

            # Frozen risk score with PDR escalation
            raw_base_score = last_out.get("risk_score", 20.0) if last_out else 20.0
            base_score = _parse_finite_float(raw_base_score)
            if base_score is None:
                base_score = 20.0
            escalated_score = max(base_score, 75.0 if pdr_tier >= 3 else (40.0 if pdr_tier == 2 else base_score))
            risk_tier = "CRITICAL" if pdr_tier >= 3 else ("SUSPICIOUS" if pdr_tier == 2 else "QUIESCENT")

            degraded_lat = eval_lat if (has_valid_coords and has_valid_acc) else None
            degraded_lon = eval_lon if (has_valid_coords and has_valid_acc) else None
            if not has_valid_coords:
                gps_status = "UNAVAILABLE"
            elif has_missing_acc:
                gps_status = "MISSING_ACCURACY"
            elif not has_valid_acc:
                gps_status = "INVALID_ACCURACY"
            else:
                gps_status = "AVAILABLE"

            geo_ctx = self.evaluate_geospatial_context(
                lat=degraded_lat,
                lon=degraded_lon,
                user_id=user_id,
                safe_area=effective_safe,
            )

            degraded_out = {
                "user_id": user_id,
                "timestamp": timestamp_str,
                "evaluation_status": EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value,
                "is_fresh_evaluation": False,
                "is_carried_forward": False,
                "evaluation_timestamp": None,
                "source_window_id": None,
                "source_segment_id": None,
                "source_window_index": None,
                "risk_tier": risk_tier,
                "risk_score": round(escalated_score, 2),
                "polling_tier": pdr_tier,
                "predicted_lead_time_sec": None,
                "battery_override_active": False,
                "location": {"lat": degraded_lat, "lng": degraded_lon} if (degraded_lat is not None and degraded_lon is not None) else None,
                "kinematic_features": {
                    "signal_state": "DEGRADED_SIGNAL",
                    "pdr_tier": pdr_tier,
                    "gps_status": gps_status,
                },
                "trigger_state": {
                    "frozen_reason": "DEGRADED_SIGNAL_PDR_FALLBACK",
                    "status": EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value,
                    "calibrated_probability": None,
                    "raw_probability": None,
                },
                "explainability": {"status": "GPS degraded; score frozen, tracking via PDR net displacement."},
                "safe_area_state": geo_ctx["safe_area_state"],
                "familiarity_state": geo_ctx["familiarity_state"],
                "geospatial_context": geo_ctx,
                "metadata": {
                    "profile_mode": "DEGRADED_SIGNAL",
                    "safe_area_state": geo_ctx["safe_area_state"],
                    "familiarity_state": geo_ctx["familiarity_state"],
                    "evidence_status": EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value,
                    "evaluation_status": EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value,
                    "is_fresh_evaluation": False,
                    "is_carried_forward": False,
                },
            }
            degraded_out["loop_evidence"] = loop_evidence.to_dict()
            degraded_out["heart_rate_evidence"] = hr_evidence.to_dict()
            dec = interpret_decision(degraded_out, self.decision_cfg)
            degraded_out["decision_state"] = dec.decision_state
            degraded_out["display_state"] = dec.display_state
            degraded_out["human_readable_reason"] = dec.reason
            degraded_out["decision"] = dec.to_dict()
            return _sanitize_json_value(degraded_out)

        # 2. Valid Signal: Segment and bucket points on the canonical 120s segment-relative grid
        point_record = {
            "latitude": lat_val,
            "longitude": lon_val,
            "altitude_m": alt_val,
            "timestamp": ts_utc,
            "speed_mps": speed_val,
            "heading_deg": heading_val,
        }

        if user_id not in self.point_buffers:
            self.point_buffers[user_id] = []
        buf = self.point_buffers[user_id]
        w_dur = float(self.config.window_duration_sec)

        closed_window_pts: Optional[List[Dict[str, Any]]] = None
        closed_window_index: Optional[int] = None
        closed_seg_id: Optional[str] = None

        if not buf:
            self.segment_start_timestamps[user_id] = ts_utc
            buf.append(point_record)
        else:
            t_prev = _parse_utc_timestamp(buf[-1]["timestamp"])
            if t_prev is None:
                self.segment_start_timestamps[user_id] = ts_utc
                buf = [point_record]
                self.point_buffers[user_id] = buf
            else:
                gap_sec = (ts_utc - t_prev).total_seconds()
                if gap_sec > self.config.max_gap_sec:
                    # Snapshot outgoing segment identity & open bucket BEFORE resetting for the new segment
                    prev_seg_buf = list(buf)
                    prev_seg_idx = self.user_segment_indices.get(user_id, 0)
                    prev_t_buf0 = _parse_utc_timestamp(prev_seg_buf[0]["timestamp"])
                    prev_t_buf_end = _parse_utc_timestamp(prev_seg_buf[-1]["timestamp"])
                    prev_seg_t0 = self.segment_start_timestamps.get(user_id) or prev_t_buf0

                    # Split continuous segment cleanly: incoming packet anchors new segment at window_index 0
                    buf = [point_record]
                    self.point_buffers[user_id] = buf
                    self.segment_start_timestamps[user_id] = ts_utc
                    self.last_risk_outputs.pop(user_id, None)
                    self.user_segment_indices[user_id] = prev_seg_idx + 1

                    # Flush outgoing segment's final bucket strictly from its own observations if evaluable
                    if (
                        len(prev_seg_buf) >= self.config.min_points_per_window
                        and prev_seg_t0 is not None
                        and prev_t_buf0 is not None
                        and prev_t_buf_end is not None
                    ):
                        prev_k_buf = max(0, int(math.floor((prev_t_buf0 - prev_seg_t0).total_seconds() / w_dur)))
                        seg_duration = float((prev_t_buf_end - prev_seg_t0).total_seconds())
                        prev_is_full = seg_duration == (prev_k_buf + 1) * w_dur
                        last_old_pt = prev_seg_buf[-1]
                        old_ts_str = prev_t_buf_end.isoformat()
                        old_speed = last_old_pt.get("speed_mps")
                        old_safe_speed = old_speed if (old_speed is not None and old_speed >= 0.0) else 0.0
                        old_loop_ev = self.loop_detector.evaluate_points(pre_append_hist)
                        old_hr_ev = evaluate_heart_rate(
                            reading=None,
                            current_speed_mps=old_safe_speed,
                            baseline=user_hr_base,
                            current_timestamp=old_ts_str,
                            config=self.hr_config,
                        )
                        self._finalize_and_predict_bucket(
                            user_id=user_id,
                            closed_pts=prev_seg_buf,
                            seg_id=f"{user_id}_stream_s{prev_seg_idx}",
                            seg_w_idx=prev_k_buf,
                            is_full_window=prev_is_full,
                            coord_point=last_old_pt,
                            effective_safe=effective_safe,
                            loop_evidence=old_loop_ev,
                            hr_evidence=old_hr_ev,
                            require_evaluable=True,
                            update_last_risk_output=False,
                        )
                else:
                    t_buf0 = _parse_utc_timestamp(buf[0]["timestamp"]) or ts_utc
                    seg_t0 = self.segment_start_timestamps.get(user_id)
                    if seg_t0 is None:
                        seg_t0 = t_buf0
                        self.segment_start_timestamps[user_id] = seg_t0
                    k_buf = max(0, int(math.floor((t_buf0 - seg_t0).total_seconds() / w_dur)))
                    k_curr = max(0, int(math.floor((ts_utc - seg_t0).total_seconds() / w_dur)))

                    if k_curr > k_buf:
                        # Incoming point starts a new 120s bucket: close prior bucket cleanly
                        # without duplicating the boundary point across adjacent windows.
                        closed_window_pts = list(buf)
                        closed_window_index = k_buf
                        closed_seg_id = f"{user_id}_stream_s{self.user_segment_indices.get(user_id, 0)}"
                        buf = [point_record]
                        self.point_buffers[user_id] = buf
                        if len(closed_window_pts) < self.config.min_points_per_window:
                            # Sparse closed bucket lacked min_points_per_window; retire without emitting stale risk.
                            self.last_risk_outputs.pop(user_id, None)
                            closed_window_pts = None
                    else:
                        buf.append(point_record)

        if closed_window_pts is not None and closed_window_index is not None and closed_seg_id is not None:
            risk_out = self._finalize_and_predict_bucket(
                user_id=user_id,
                closed_pts=closed_window_pts,
                seg_id=closed_seg_id,
                seg_w_idx=closed_window_index,
                is_full_window=True,
                coord_point=point_record,
                effective_safe=effective_safe,
                loop_evidence=loop_evidence,
                hr_evidence=hr_evidence,
                require_evaluable=False,
                update_last_risk_output=True,
            )
            if risk_out is not None:
                return risk_out

        # Intermediate reading while window is accumulating within the active 120s bucket
        t_start = _parse_utc_timestamp(buf[0]["timestamp"]) or ts_utc
        t_curr = _parse_utc_timestamp(buf[-1]["timestamp"]) or ts_utc
        duration = max(0.0, (t_curr - t_start).total_seconds())
        geo_ctx = self.evaluate_geospatial_context(
            lat=eval_lat,
            lon=eval_lon,
            user_id=user_id,
            safe_area=effective_safe,
        )

        last_out = self.last_risk_outputs.get(user_id)
        last_trig = (last_out.get("trigger_state") or {}) if isinstance(last_out, dict) else {}
        if last_out and last_trig.get("calibrated_probability") is not None:
            updated = copy.deepcopy(last_out)
            orig_meta = dict(updated.get("metadata") or {})
            src_win_id = updated.get("source_window_id") or orig_meta.get("window_id")
            src_seg_id = updated.get("source_segment_id") or orig_meta.get("segment_id")
            src_win_idx = (
                updated.get("source_window_index")
                if updated.get("source_window_index") is not None
                else orig_meta.get("window_index")
            )
            eval_ts = (
                updated.get("evaluation_timestamp")
                or orig_meta.get("end_time")
                or last_out.get("timestamp")
            )
            active_seg_idx = self.user_segment_indices.get(user_id, 0)
            active_seg_id = f"{user_id}_stream_s{active_seg_idx}"
            seg_t0_active = self.segment_start_timestamps.get(user_id) or t_start
            active_win_idx = max(
                0,
                int(math.floor((t_start - seg_t0_active).total_seconds() / w_dur)),
            )

            cf_status = EvaluationStatus.CARRIED_FORWARD.value
            updated["timestamp"] = timestamp_str
            updated["evaluation_status"] = cf_status
            updated["is_fresh_evaluation"] = False
            updated["is_carried_forward"] = True
            updated["evaluation_timestamp"] = eval_ts
            updated["source_window_id"] = src_win_id
            updated["source_segment_id"] = src_seg_id
            updated["source_window_index"] = src_win_idx
            updated["active_window_progress"] = {
                "segment_id": active_seg_id,
                "window_index": active_win_idx,
                "points_accumulated": len(buf),
                "buffer_duration_sec": round(duration, 1),
            }
            updated["location"] = (
                {"lat": lat_val, "lng": lon_val} if has_valid_coords else last_out.get("location")
            )
            updated["safe_area_state"] = geo_ctx["safe_area_state"]
            updated["familiarity_state"] = geo_ctx["familiarity_state"]
            updated["geospatial_context"] = geo_ctx

            trig = dict(updated.get("trigger_state") or {})
            trig["status"] = cf_status
            trig["carried_forward"] = True
            trig["source_window_id"] = src_win_id
            trig["evaluation_timestamp"] = eval_ts
            updated["trigger_state"] = trig

            orig_meta.update(
                {
                    "safe_area_state": geo_ctx["safe_area_state"],
                    "familiarity_state": geo_ctx["familiarity_state"],
                    "evidence_status": cf_status,
                    "evaluation_status": cf_status,
                    "is_fresh_evaluation": False,
                    "is_carried_forward": True,
                    "evaluation_timestamp": eval_ts,
                    "source_window_id": src_win_id,
                    "active_segment_id": active_seg_id,
                    "active_window_index": active_win_idx,
                    "points_accumulated": len(buf),
                    "buffer_duration_sec": round(duration, 1),
                }
            )
            updated["metadata"] = orig_meta

            updated["loop_evidence"] = loop_evidence.to_dict()
            updated["heart_rate_evidence"] = hr_evidence.to_dict()
            if updated.get("decision_state") != "INSUFFICIENT_EVIDENCE" or loop_evidence.is_looping:
                dec = interpret_decision(updated, self.decision_cfg)
                updated["decision_state"] = dec.decision_state
                updated["display_state"] = dec.display_state
                updated["human_readable_reason"] = dec.reason
                updated["decision"] = dec.to_dict()
                updated["metadata"]["decision_state"] = dec.decision_state
                updated["metadata"]["headline"] = dec.headline
            return _sanitize_json_value(updated)

        return self._build_insufficient_telemetry_output(
            user_id=user_id,
            timestamp_str=timestamp_str,
            lat_val=eval_lat,
            lon_val=eval_lon,
            geo_ctx=geo_ctx,
            loop_evidence=loop_evidence,
            hr_evidence=hr_evidence,
            trigger_status=EvaluationStatus.ACCUMULATING_WINDOW.value,
            trigger_reason="INSUFFICIENT_EVIDENCE",
            display_state="ACCUMULATING WINDOW (INSUFFICIENT EVIDENCE)",
            headline="Awaiting Telemetry Window Accumulation",
            human_reason=(
                f"Telemetry window is accumulating ({len(buf)} points, {duration:.1f}s / "
                f"{self.config.window_duration_sec}s). Kinematic outlier evaluation has not yet executed."
            ),
            evaluation_status=EvaluationStatus.ACCUMULATING_WINDOW.value,
            points_accumulated=len(buf),
            buffer_duration_sec=duration,
            allow_loop_escalation=True,
        )

    def predict_plt_trajectory(
        self,
        plt_file_path: Union[str, Path],
        user_id: Optional[str] = None,
        user_baseline: Optional[Dict[str, Dict[str, Any]]] = None,
        user_context: Optional[Dict[str, Any]] = None,
        horizon_sec: int = 120,
        safe_area: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Parse raw GeoLife .plt file, segment into 120s windows, and run model inference."""
        df_pts, diag = parse_plt_file(plt_file_path, user_id=user_id)
        if df_pts is None or df_pts.empty:
            raise ValueError(f"Failed to parse PLT file {plt_file_path}: {diag.get('error')}")

        u_id = user_id or str(df_pts["user_id"].iloc[0])
        df_pts["timestamp"] = pd.to_datetime(df_pts["timestamp"])
        df_pts = df_pts.sort_values("timestamp").reset_index(drop=True)

        traj_id = Path(plt_file_path).stem

        # Identify continuous segments based on canonical max_gap_sec
        diffs = df_pts["timestamp"].diff().dt.total_seconds().fillna(0.0)
        diffs = np.maximum(diffs, 0.0)
        gap_mask = diffs > self.config.max_gap_sec
        seg_indices = gap_mask.cumsum().astype(int)
        df_pts["segment_index"] = seg_indices
        df_pts["segment_id"] = [f"{traj_id}_s{idx}" for idx in seg_indices]

        # Canonical per-segment windowing: anchor elapsed time and window_index
        # to each independent segment's own start timestamp.
        w_dur = self.config.window_duration_sec
        windows: List[Dict[str, Any]] = []

        for s_idx, s_df in df_pts.groupby("segment_index", sort=True):
            seg_id = f"{traj_id}_s{s_idx}"
            seg_t0 = s_df["timestamp"].iloc[0]
            seg_t_end = s_df["timestamp"].iloc[-1]
            seg_duration = float((seg_t_end - seg_t0).total_seconds())
            max_win_idx = int(np.floor(seg_duration / w_dur))

            seg_elapsed = (s_df["timestamp"] - seg_t0).dt.total_seconds()
            s_df = s_df.assign(window_index=(seg_elapsed // w_dur).astype(int))

            for w_idx, w_df in s_df.groupby("window_index", sort=True):
                if len(w_df) < self.config.min_points_per_window:
                    continue
                w_idx_int = int(w_idx)
                is_full = (w_idx_int < max_win_idx) or (seg_duration == (max_win_idx + 1) * w_dur)
                dt_series = (w_df["timestamp"] - w_df["timestamp"].shift(1)).dt.total_seconds().fillna(0.0)
                time_diffs = dt_series.to_numpy(dtype=np.float64)
                win_id = f"{u_id}_s{s_idx}_w_{w_idx_int}"
                w_feats = compute_window_features_dict(
                    window_id=win_id,
                    user_id=u_id,
                    trajectory_id=traj_id,
                    segment_id=seg_id,
                    window_index=w_idx_int,
                    is_full_window=bool(is_full),
                    lats=w_df["latitude"].to_numpy(dtype=np.float64),
                    lons=w_df["longitude"].to_numpy(dtype=np.float64),
                    ts=w_df["timestamp"].to_numpy(),
                    dts=time_diffs,
                    config=self.feature_cfg,
                )
                w_feats["latitude"] = float(w_df["latitude"].iloc[-1])
                w_feats["longitude"] = float(w_df["longitude"].iloc[-1])
                windows.append(w_feats)

        if not windows:
            raise ValueError(f"No valid 120-second windows extracted from {plt_file_path}")

        # Resolve user baseline and context
        u_ctx = user_context.copy() if user_context else {}
        stored_prof = self.load_user_profile(u_id)

        if user_baseline is not None:
            baseline = user_baseline
            is_custom = (baseline != self.population_baseline)
        elif stored_prof and stored_prof.get("trip_count", 0) >= self.config.min_warmup_trips:
            baseline = stored_prof.get("baseline_distribution", self.population_baseline)
            is_custom = True
            if "trip_count" not in u_ctx:
                u_ctx["trip_count"] = stored_prof.get("trip_count", 7)
            if "cold_start_status" not in u_ctx:
                u_ctx["cold_start_status"] = stored_prof.get("cold_start_status", "ML_DRIVEN")
        else:
            baseline = self.population_baseline
            is_custom = False

        if "profile_mode" not in u_ctx:
            u_ctx["profile_mode"] = "PERSONALIZED" if is_custom else "COLD_START"
        if "cold_start_status" not in u_ctx:
            u_ctx["cold_start_status"] = "ML_DRIVEN" if u_ctx["profile_mode"] == "PERSONALIZED" else "COLD_START"
        if "trip_count" not in u_ctx:
            u_ctx["trip_count"] = 7 if u_ctx["profile_mode"] == "PERSONALIZED" else 0

        effective_safe = safe_area if safe_area is not None else self.get_user_safe_area(u_id)

        predictions: List[Dict[str, Any]] = []
        for i, curr_win in enumerate(windows):
            prev_win = (
                windows[i - 1]
                if (
                    i > 0
                    and curr_win.get("window_index") == windows[i - 1].get("window_index") + 1
                    and curr_win.get("segment_id") == windows[i - 1].get("segment_id")
                )
                else None
            )
            pred = self.predict_window(
                curr_window=curr_win,
                prev_window=prev_win,
                user_baseline=baseline,
                user_context=u_ctx,
                horizon_sec=horizon_sec,
                safe_area=effective_safe,
                latitude=curr_win.get("latitude"),
                longitude=curr_win.get("longitude"),
            )
            predictions.append(pred)

        return predictions
