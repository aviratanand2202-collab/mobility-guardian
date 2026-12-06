"""
Pydantic models mirroring /shared/schema.json.

These must stay in sync with the JSON Schema contract. If you add/change a
field here, update schema.json too (and tell Person A).
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


def _normalize_datetime_utc(value: Optional[datetime]) -> Optional[datetime]:
    """Normalize naive or offset datetimes consistently to UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def validate_safe_identifier(value: str, field_name: str = "identifier") -> str:
    """Validate an application identifier against blanks, control characters, and path traversal."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    trimmed = value.strip()
    if not trimmed:
        raise ValueError(f"{field_name} must not be empty.")
    if len(trimmed) > 128:
        raise ValueError(f"{field_name} exceeds maximum length of 128 characters.")
    if "/" in trimmed or "\\" in trimmed or ".." in trimmed:
        raise ValueError(f"{field_name} contains unsafe path characters.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in trimmed):
        raise ValueError(f"{field_name} contains invalid control characters.")
    return trimmed


# ---------- Telemetry ----------

class SignalState(str, Enum):
    VALID = "VALID"
    DEGRADED_SIGNAL = "DEGRADED_SIGNAL"


class ActivityType(str, Enum):
    STATIONARY = "STATIONARY"
    WALKING = "WALKING"
    IN_VEHICLE = "IN_VEHICLE"
    UNKNOWN = "UNKNOWN"


class PDRTierState(str, Enum):
    INDOOR_PACING = "INDOOR_PACING"
    ZONE_TRANSITION = "ZONE_TRANSITION"
    UNTRACKED_DISPLACEMENT = "UNTRACKED_DISPLACEMENT"


class Location(BaseModel):
    lat: float = Field(..., ge=-90, le=90, allow_inf_nan=False)
    lng: float = Field(..., ge=-180, le=180, allow_inf_nan=False)
    altitude_m: Optional[float] = Field(None, allow_inf_nan=False)


class SensorMetrics(BaseModel):
    horizontal_accuracy_m: float = Field(..., ge=0, allow_inf_nan=False)
    speed_mps: float = Field(..., ge=0, allow_inf_nan=False)
    heading_deg: float = Field(..., ge=0, le=360, allow_inf_nan=False)
    activity_type: ActivityType = ActivityType.UNKNOWN
    battery_pct: int = Field(..., ge=0, le=100)


class IMUMetrics(BaseModel):
    step_count_since_last_gps: int = Field(..., ge=0)
    net_displacement_m: float = Field(..., ge=0, allow_inf_nan=False)
    pdr_tier_state: PDRTierState


class SignalStatus(BaseModel):
    state: SignalState
    degraded_since: Optional[datetime] = None

    @field_validator("degraded_since")
    @classmethod
    def _normalize_degraded_since(cls, value: Optional[datetime]) -> Optional[datetime]:
        return _normalize_datetime_utc(value)


class WearState(str, Enum):
    ON_WRIST = "ON_WRIST"
    OFF_WRIST = "OFF_WRIST"
    UNKNOWN = "UNKNOWN"


class WearableMetrics(BaseModel):
    heart_rate_bpm: int = Field(..., ge=30, le=250, description="Heart rate reading in beats per minute (30-250)")
    timestamp: datetime
    wear_state: WearState = WearState.UNKNOWN
    sensor_status: Optional[str] = None

    @field_validator("timestamp")
    @classmethod
    def _normalize_wearable_ts(cls, value: datetime) -> datetime:
        return _normalize_datetime_utc(value)


class TelemetryPayload(BaseModel):
    user_id: str
    timestamp: datetime
    location: Location
    sensor_metrics: SensorMetrics
    imu_metrics: Optional[IMUMetrics] = None
    signal_status: SignalStatus
    wearable_metrics: Optional[WearableMetrics] = None

    @field_validator("user_id")
    @classmethod
    def _validate_telemetry_user_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "user_id")

    @field_validator("timestamp")
    @classmethod
    def _normalize_telemetry_ts(cls, value: datetime) -> datetime:
        return _normalize_datetime_utc(value)


# ---------- Risk output (consumed from ML side) ----------

class RiskTier(str, Enum):
    QUIESCENT = "QUIESCENT"
    NORMAL_TRANSIT = "NORMAL_TRANSIT"
    SUSPICIOUS = "SUSPICIOUS"
    CRITICAL = "CRITICAL"


class PollingMode(str, Enum):
    CONTINUOUS = "CONTINUOUS"
    PULSE = "PULSE"
    LAST_GASP = "LAST_GASP"


class PollingInstruction(BaseModel):
    mode: PollingMode
    burst_seconds: Optional[int] = None
    burst_hz: Optional[int] = None
    sleep_seconds: Optional[int] = None


class RiskScoreOutput(BaseModel):
    user_id: str
    timestamp: datetime
    risk_tier: RiskTier
    risk_score: float = Field(..., ge=0, le=100)
    polling_tier: int = Field(..., ge=0, le=3)
    predicted_lead_time_sec: Optional[float] = None
    battery_override_active: bool = False
    polling_instruction: Optional[PollingInstruction] = None
    location: Optional[Location] = None
    ml_evaluation: Optional[dict[str, Any]] = None
    kinematic_features: Optional[dict[str, Any]] = None
    trigger_state: Optional[dict[str, Any]] = None
    explainability: Optional[dict[str, Any]] = None
    wearable_metrics: Optional[WearableMetrics] = None
    sensor_metrics: Optional[SensorMetrics] = None
    signal_state: Optional[SignalState] = None
    geofence_status: Optional[str] = None
    breached_zones: Optional[list[str]] = None
    gps_degraded_duration_sec: Optional[float] = None


# ---------- Alerts ----------

class AlertStatus(str, Enum):
    PENDING = "PENDING"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    DISMISSED_SAFE = "DISMISSED_SAFE"
    ESCALATED = "ESCALATED"
    AUTO_RESOLVED = "AUTO_RESOLVED"


class Dismissal(BaseModel):
    dismissed_at: datetime
    decay_clock_start: datetime
    dismissal_count_in_window: int = Field(..., le=3)


class AlertRecord(BaseModel):
    alert_id: str
    user_id: str
    grid_cell_id: str
    timestamp: datetime
    alert_tier: int = Field(..., ge=2, le=3)
    status: AlertStatus
    dismissal: Optional[Dismissal] = None
    zone_id: Optional[str] = None
    acknowledged_at: Optional[datetime] = None
    acknowledged_by: Optional[str] = None
    escalated_at: Optional[datetime] = None
    escalated_by: Optional[str] = None


class SOSAlertRequest(BaseModel):
    user_id: str
    lat: Optional[float] = Field(None, ge=-90.0, le=90.0)
    lng: Optional[float] = Field(None, ge=-180.0, le=180.0)
    grid_cell_id: Optional[str] = None
    note: Optional[str] = Field(None, max_length=240)

    @field_validator("user_id")
    @classmethod
    def _validate_sos_user_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "user_id")

    @field_validator("grid_cell_id")
    @classmethod
    def _validate_sos_grid_cell(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        return validate_safe_identifier(cleaned, "grid_cell_id")


class EscalateAlertRequest(BaseModel):
    reason: Optional[str] = Field(None, max_length=240)


# ---------- Consent ----------

class GuardianConsent(BaseModel):
    granted: bool
    granted_at: datetime
    guardian_id: str

    @field_validator("guardian_id")
    @classmethod
    def _validate_guardian_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "guardian_id")


class EndUserConsent(BaseModel):
    granted: bool
    granted_at: datetime


class ConsentRecord(BaseModel):
    user_id: str
    guardian_consent: GuardianConsent
    end_user_consent_applicable: bool
    end_user_consent: Optional[EndUserConsent] = None
    data_retention_ack: bool = False

    @field_validator("user_id")
    @classmethod
    def _validate_consent_user_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "user_id")


# ---------- Trusted Companion Mode ----------

class CompanionSessionStatus(str, Enum):
    PENDING_INVITE = "PENDING_INVITE"
    ACTIVE = "ACTIVE"
    ENDED = "ENDED"
    REVOKED = "REVOKED"
    EXPIRED = "EXPIRED"


class AccompanimentStatus(str, Enum):
    WITH_COMPANION = "With Companion"
    SEPARATION_PENDING = "Separation Pending"
    SEPARATED = "Separated"
    REJOINING = "Rejoining"
    LOCATION_UNAVAILABLE = "Location Unavailable"
    ACCOMPANIMENT_UNVERIFIED = "Accompaniment Unverified"


class CompanionSessionCreate(BaseModel):
    patient_id: str
    caregiver_id: str = "caregiver_primary"
    validity_minutes: int = Field(default=60, ge=5, le=1440)
    companion_id: Optional[str] = None
    companion_alias: Optional[str] = None
    relationship: Optional[str] = "family"

    @field_validator("patient_id")
    @classmethod
    def _validate_patient_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "patient_id")

    @field_validator("caregiver_id")
    @classmethod
    def _validate_caregiver_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "caregiver_id")

    @field_validator("companion_id")
    @classmethod
    def _validate_companion_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        return validate_safe_identifier(value, "companion_id")


class CompanionConsentRequest(BaseModel):
    granted: bool
    companion_alias: Optional[str] = "Trusted Companion"


class CompanionLocationUpdate(BaseModel):
    companion_token: str
    lat: float = Field(..., ge=-90, le=90, allow_inf_nan=False)
    lng: float = Field(..., ge=-180, le=180, allow_inf_nan=False)
    accuracy_m: Optional[float] = Field(None, ge=0, allow_inf_nan=False)
    timestamp: Optional[datetime] = None

    @field_validator("timestamp")
    @classmethod
    def _normalize_companion_ts(cls, value: Optional[datetime]) -> Optional[datetime]:
        return _normalize_datetime_utc(value)


class CompanionSessionSummary(BaseModel):
    session_id: str
    patient_id: str
    companion_user_id: Optional[str] = None
    relationship: Optional[str] = "trusted_companion"
    status: CompanionSessionStatus
    invite_token: Optional[str] = None
    created_at: datetime
    expires_at: datetime
    consent_granted: bool
    consent_granted_at: Optional[datetime] = None
    companion_alias: str = "Trusted Companion"
    last_companion_lat: Optional[float] = None
    last_companion_lng: Optional[float] = None
    last_companion_accuracy_m: Optional[float] = None
    last_companion_timestamp: Optional[datetime] = None
    accompaniment_status: Optional[AccompanimentStatus] = None
    separation_distance_m: Optional[float] = None
    is_location_stale: bool = True
    safe_zone_departure_accompanied: Optional[bool] = False
    safe_zone: Optional[dict[str, Any]] = None

# ---------- Geofence Boundary Transitions ----------

class BoundaryState(str, Enum):
    INSIDE = "INSIDE"
    EXIT_PENDING = "EXIT_PENDING"
    BREACHED = "BREACHED"
    REENTRY_PENDING = "REENTRY_PENDING"
    RESOLVED = "RESOLVED"
    OUTSIDE = "OUTSIDE"


class GeofenceEvaluationStatus(str, Enum):
    NORMAL = "NORMAL"
    BREACH_ACTIVE = "BREACH_ACTIVE"
    NO_ZONES_CONFIGURED = "NO_ZONES_CONFIGURED"
    INSUFFICIENT_GPS = "INSUFFICIENT_GPS"


# ---------- Safe Zones ----------

class SafeZoneGeometryType(str, Enum):
    CIRCLE = "circle"
    POLYGON = "polygon"


class SafeZoneCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100, description="Human-readable zone label e.g. Home, Company")
    description: Optional[str] = Field(None, max_length=500)
    geometry_type: SafeZoneGeometryType = SafeZoneGeometryType.CIRCLE
    center_lat: Optional[float] = Field(None, ge=-90, le=90)
    center_lng: Optional[float] = Field(None, ge=-180, le=180)
    radius_m: Optional[float] = Field(None, gt=0, le=50000)
    polygon_vertices: Optional[list[list[float]]] = Field(
        None,
        description="List of [latitude, longitude] pairs defining polygon vertices. Minimum 3 points."
    )
    is_enabled: bool = True


class SafeZoneUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=100)
    description: Optional[str] = Field(None, max_length=500)
    geometry_type: Optional[SafeZoneGeometryType] = None
    center_lat: Optional[float] = Field(None, ge=-90, le=90)
    center_lng: Optional[float] = Field(None, ge=-180, le=180)
    radius_m: Optional[float] = Field(None, gt=0, le=50000)
    polygon_vertices: Optional[list[list[float]]] = None
    is_enabled: Optional[bool] = None


class SafeZoneResponse(BaseModel):
    zone_id: str
    user_id: str
    name: str
    description: Optional[str] = None
    geometry_type: SafeZoneGeometryType
    center_lat: Optional[float] = None
    center_lng: Optional[float] = None
    radius_m: Optional[float] = None
    polygon_vertices: Optional[list[list[float]]] = None
    is_enabled: bool
    created_at: datetime
    updated_at: datetime
