"""
MOCK IMPLEMENTATION — replace compute_risk() internals with a call
to the real trained model / ML service when available. Do not change
the function signature without updating all callers.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from typing import Optional

from pydantic import BaseModel

from app.models import (
    PDRTierState,
    PollingInstruction,
    PollingMode,
    RiskScoreOutput,
    RiskTier,
    SignalState,
    TelemetryPayload,
)
from app.state_machines.battery_pulse import compute_polling_instruction
from app.state_machines.dismissal_quarantine import CellDismissalState


# ---------- Nested schema structures strictly matching /shared/schema.json ----------

class KinematicFeatures(BaseModel):
    tortuosity_index: float
    entropy_value: float
    distance_from_anchor_m: float
    step_speed_variance: float


class TriggerState(BaseModel):
    window_seconds: int = 120
    consecutive_anomalous_windows: int
    required_k: int
    percentile_bound_crossed: Optional[str] = None


class TopFeature(BaseModel):
    feature: str
    shap_value: float
    human_readable: str


class Explainability(BaseModel):
    top_features: list[TopFeature]


class MockRiskScoreOutput(RiskScoreOutput):
    """
    Subclasses RiskScoreOutput to attach kinematic_features, trigger_state,
    and explainability strictly matching /shared/schema.json without altering
    the frozen app/models.py definitions.
    """
    pdr_tier: Optional[str] = None
    kinematic_features: Optional[KinematicFeatures] = None
    trigger_state: Optional[TriggerState] = None
    explainability: Optional[Explainability] = None


# ---------- Risk tier to polling tier mapping per spec §2.6 ----------

_RISK_TO_POLLING_TIER = {
    RiskTier.QUIESCENT: 0,
    RiskTier.NORMAL_TRANSIT: 1,
    RiskTier.SUSPICIOUS: 2,
    RiskTier.CRITICAL: 3,
}

# ---------- Operational speed/accuracy curve and tier boundary constants ----------

_WALKING_SPEED_MPS = 2.5
_BASE_SPEED_SCORE = 10.0
_WALKING_SPEED_SLOPE = 8.0
_WALKING_CUTOFF_SCORE = _BASE_SPEED_SCORE + (_WALKING_SPEED_MPS * _WALKING_SPEED_SLOPE)  # 30.0 (continuous at 2.5 m/s)
_HIGH_SPEED_SLOPE = 16.0
_MAX_SPEED_COMPONENT = 92.0  # Preserves single-dismissal (0.90x -> 82.8) de-escalation at clean GPS

_CLEAN_GPS_ACCURACY_M = 5.0
_ACCURACY_PENALTY_PER_M = 0.5
_MAX_ACCURACY_PENALTY = 15.0

_QUIESCENT_MAX_SCORE = 34.0
_NORMAL_TRANSIT_MAX_SCORE = 64.0
_SUSPICIOUS_MAX_SCORE = 84.0


def _normalize_utc(dt: datetime) -> datetime:
    """Ensure datetime is timezone-aware UTC for cross-environment determinism."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def compute_risk(
    telemetry: TelemetryPayload,
    pdr_tier: PDRTierState | None = None,
    cell_dismissal_state: CellDismissalState | None = None,
) -> RiskScoreOutput:
    """
    Deterministic mock risk engine.

    Derives risk from PDR state during degraded signal, or from physical movement
    velocity and GPS horizontal accuracy during valid signal. Continuous across
    time with zero epoch discontinuities. Applies sensitivity multiplier from
    the cell dismissal quarantine state machine to suppress risk score in
    previously-dismissed cells.
    """
    ts_utc = _normalize_utc(telemetry.timestamp)

    pdr_val = None
    if pdr_tier is not None:
        pdr_val = pdr_tier.value if hasattr(pdr_tier, "value") else str(pdr_tier)

    # Branch A: DEGRADED_SIGNAL or active PDR tier
    # ML risk scoring freezes during degraded signal to prevent spurious triggers;
    # risk_tier is derived directly from the PDR state machine.
    if telemetry.signal_status.state == SignalState.DEGRADED_SIGNAL or pdr_val is not None:
        if pdr_val == "INDOOR_PACING":
            raw_score = 15.0
        elif pdr_val == "ZONE_TRANSITION":
            raw_score = 50.0
        elif pdr_val == "UNTRACKED_DISPLACEMENT":
            raw_score = 75.0
        else:
            raw_score = 15.0
        pdr_tier_str = pdr_val

    # Branch B: VALID signal
    # Deterministic operational risk scoring based on physical movement velocity
    # and GPS sensor horizontal accuracy. Continuous across time with zero epoch discontinuities.
    else:
        pdr_tier_str = None
        speed = max(0.0, float(telemetry.sensor_metrics.speed_mps))
        accuracy_m = max(0.0, float(telemetry.sensor_metrics.horizontal_accuracy_m))

        # 1. Base locomotion score:
        # - Stationary / slow walking (0.0 - 2.5 m/s): scales continuously from 10.0 to 30.0 (QUIESCENT <= 34.0)
        # - High-speed transit / rapid excursion (> 2.5 m/s): scales continuously at 16.0 pts/(m/s)
        #   up to 92.0, reaching CRITICAL (> 84.0) at valid vehicular/sprint speeds (>= 5.94 m/s clean GPS).
        if speed <= _WALKING_SPEED_MPS:
            speed_comp = _BASE_SPEED_SCORE + (speed * _WALKING_SPEED_SLOPE)
        else:
            speed_comp = min(
                _MAX_SPEED_COMPONENT,
                _WALKING_CUTOFF_SCORE + (speed - _WALKING_SPEED_MPS) * _HIGH_SPEED_SLOPE,
            )

        # 2. GPS dispersion / uncertainty adjustment:
        # Clean GPS (<= 5.0m accuracy error) adds 0.0 penalty.
        # Degraded accuracy (> 5.0m) adds uncertainty points up to 15.0 max.
        if accuracy_m > _CLEAN_GPS_ACCURACY_M:
            acc_comp = min(
                _MAX_ACCURACY_PENALTY,
                (accuracy_m - _CLEAN_GPS_ACCURACY_M) * _ACCURACY_PENALTY_PER_M,
            )
        else:
            acc_comp = 0.0

        raw_score = min(100.0, max(0.0, speed_comp + acc_comp))

    # Apply sensitivity suppression multiplier (floored at 0.70 inside CellDismissalState)
    multiplier = (
        cell_dismissal_state.sensitivity_multiplier()
        if cell_dismissal_state is not None
        else 1.0
    )
    risk_score = round(min(100.0, max(0.0, raw_score * multiplier)), 1)

    # Map to risk_tier per specification boundaries:
    # <= 34: QUIESCENT, <= 64: NORMAL_TRANSIT, <= 84: SUSPICIOUS, > 84: CRITICAL
    if risk_score <= _QUIESCENT_MAX_SCORE:
        risk_tier = RiskTier.QUIESCENT
    elif risk_score <= _NORMAL_TRANSIT_MAX_SCORE:
        risk_tier = RiskTier.NORMAL_TRANSIT
    elif risk_score <= _SUSPICIOUS_MAX_SCORE:
        risk_tier = RiskTier.SUSPICIOUS
    else:
        risk_tier = RiskTier.CRITICAL

    # Map risk_tier -> polling_tier (0-3)
    polling_tier = _RISK_TO_POLLING_TIER[risk_tier]

    # Polling instruction calculation via existing battery_pulse state machine
    battery_pct = telemetry.sensor_metrics.battery_pct
    polling_inst_dataclass = compute_polling_instruction(risk_tier.value, battery_pct)
    battery_override_active = polling_inst_dataclass.mode != "CONTINUOUS"
    polling_instruction = PollingInstruction(
        mode=PollingMode(polling_inst_dataclass.mode),
        burst_seconds=polling_inst_dataclass.burst_seconds,
        burst_hz=polling_inst_dataclass.burst_hz,
        sleep_seconds=polling_inst_dataclass.sleep_seconds,
    )

    # Kinematic features mock matching /shared/schema.json
    speed_for_feat = max(0.0, float(telemetry.sensor_metrics.speed_mps))
    kinematic_features = KinematicFeatures(
        tortuosity_index=round(1.0 + min(2.0, speed_for_feat / 2.0), 2),
        entropy_value=round(0.1 + (risk_score / 100.0) * 0.9, 2),
        distance_from_anchor_m=150.0,
        step_speed_variance=round(0.05 + (risk_score / 250.0), 3),
    )

    # Trigger state matching /shared/schema.json
    trigger_state = TriggerState(
        window_seconds=120,
        consecutive_anomalous_windows=1 if risk_tier in (RiskTier.SUSPICIOUS, RiskTier.CRITICAL) else 0,
        required_k=2 if risk_tier == RiskTier.CRITICAL else 3,
        percentile_bound_crossed="P99" if risk_tier == RiskTier.CRITICAL else ("P95" if risk_tier == RiskTier.SUSPICIOUS else None),
    )

    # Explainability TreeSHAP mock matching /shared/schema.json
    top_features = [
        TopFeature(
            feature="path_tortuosity",
            shap_value=round(0.15 + (risk_score / 200.0), 2),
            human_readable="Erratic turning pattern detected" if risk_score >= 35.0 else "Regular straight-line heading",
        ),
        TopFeature(
            feature="step_speed_variance",
            shap_value=round(0.08 + (risk_score / 300.0), 2),
            human_readable="Velocity entropy elevated" if risk_score >= 65.0 else "Stable locomotive pace",
        ),
        TopFeature(
            feature="distance_from_anchor",
            shap_value=0.12,
            human_readable="Displacement beyond known safe anchor cluster",
        ),
    ]
    explainability = Explainability(top_features=top_features)

    # Predicted lead time (seconds) only when SUSPICIOUS or CRITICAL
    if risk_tier in (RiskTier.SUSPICIOUS, RiskTier.CRITICAL):
        predicted_lead_time_sec = round(max(240.0, 900.0 - (risk_score - 65.0) * 15.0), 1)
    else:
        predicted_lead_time_sec = None

    return MockRiskScoreOutput(
        user_id=telemetry.user_id,
        timestamp=ts_utc,
        risk_tier=risk_tier,
        risk_score=risk_score,
        polling_tier=polling_tier,
        predicted_lead_time_sec=predicted_lead_time_sec,
        battery_override_active=battery_override_active,
        polling_instruction=polling_instruction,
        location=telemetry.location,
        pdr_tier=pdr_tier_str,
        kinematic_features=kinematic_features,
        trigger_state=trigger_state,
        explainability=explainability,
    )
