"""
Pydantic models mirroring /shared/schema.json.

These must stay in sync with the JSON Schema contract. If you add/change a
field here, update schema.json too (and tell Person A).
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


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


class IndoorPositioningSource(str, Enum):
    """Hardware source backing indoor metadata; NONE indicates no IPS hardware."""

    NONE = "NONE"
    BLE_BEACON = "BLE_BEACON"
    UWB = "UWB"
    WIFI_RTT = "WIFI_RTT"
    BAROMETRIC_FUSED = "BAROMETRIC_FUSED"


class IndoorLocationContext(BaseModel):
    """
    Optional indoor metadata contract for buildings, floors, rooms, and restricted areas.
    Actual floor/room positioning requires dedicated IPS hardware (BLE/UWB/Wi-Fi RTT);
    floor/room fixes are never inferred from GPS coordinates alone.
    """

    building_id: Optional[str] = Field(None, max_length=128)
    building_name: Optional[str] = Field(None, max_length=128)
    floor_label: Optional[str] = Field(None, max_length=64)
    floor_number: Optional[int] = Field(None, ge=-20, le=200)
    room_id: Optional[str] = Field(None, max_length=128)
    room_label: Optional[str] = Field(None, max_length=128)
    restricted_area: bool = False
    positioning_source: IndoorPositioningSource = IndoorPositioningSource.NONE
    infrastructure_available: bool = False

    @field_validator("building_id", "room_id")
    @classmethod
    def _validate_optional_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        return validate_safe_identifier(value, "indoor_identifier")

    @model_validator(mode="after")
    def _require_ips_hardware_for_floor_room_fixes(self) -> "IndoorLocationContext":
        has_floor_or_room_fix = any(
            x is not None
            for x in (self.floor_number, self.floor_label, self.room_id, self.room_label)
        )
        if has_floor_or_room_fix and (
            not self.infrastructure_available
            or self.positioning_source == IndoorPositioningSource.NONE
        ):
            raise ValueError(
                "Floor/room indoor coordinates require infrastructure_available=true and an active "
                "non-GPS positioning_source (BLE_BEACON, UWB, WIFI_RTT, or BAROMETRIC_FUSED)."
            )
        return self


class TelemetryPayload(BaseModel):
    user_id: str
    timestamp: datetime
    location: Location
    sensor_metrics: SensorMetrics
    imu_metrics: Optional[IMUMetrics] = None
    signal_status: SignalStatus
    wearable_metrics: Optional[WearableMetrics] = None
    indoor_context: Optional[IndoorLocationContext] = None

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
    indoor_context: Optional[IndoorLocationContext] = None


# ---------- Alerts ----------

class AlertStatus(str, Enum):
    PENDING = "PENDING"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    DISMISSED_SAFE = "DISMISSED_SAFE"
    ESCALATED = "ESCALATED"
    AUTO_RESOLVED = "AUTO_RESOLVED"
    RESOLVED = "RESOLVED"


class EventCategory(str, Enum):
    EMERGENCY_SOS = "EMERGENCY_SOS"
    FALL = "FALL"
    GEOFENCE_BREACH = "GEOFENCE_BREACH"
    WANDERING = "WANDERING"
    DISTRESS = "DISTRESS"
    SUDDEN_CONDITION_CHANGE = "SUDDEN_CONDITION_CHANGE"
    MISSED_MEDICATION = "MISSED_MEDICATION"
    DEVICE_OFFLINE = "DEVICE_OFFLINE"
    SIGNAL_DEGRADED = "SIGNAL_DEGRADED"
    ABNORMAL_ROUTINE = "ABNORMAL_ROUTINE"


class UrgencyLevel(str, Enum):
    INFO = "INFO"
    REVIEW = "REVIEW"
    URGENT = "URGENT"
    EMERGENCY = "EMERGENCY"


class AlertSourceType(str, Enum):
    SENSOR = "SENSOR"
    ML_ADVISORY = "ML_ADVISORY"
    CAREGIVER = "CAREGIVER"
    CLINICIAN = "CLINICIAN"
    PATIENT = "PATIENT"


class Dismissal(BaseModel):
    dismissed_at: datetime
    decay_clock_start: datetime
    dismissal_count_in_window: int = Field(..., le=3)


class AlertRecord(BaseModel):
    alert_id: str
    user_id: str
    grid_cell_id: str
    timestamp: datetime
    alert_tier: int = Field(..., ge=1, le=3)
    status: AlertStatus
    dismissal: Optional[Dismissal] = None
    zone_id: Optional[str] = None
    acknowledged_at: Optional[datetime] = None
    acknowledged_by: Optional[str] = None
    escalated_at: Optional[datetime] = None
    escalated_by: Optional[str] = None
    event_category: Optional[EventCategory] = None
    urgency_level: Optional[UrgencyLevel] = None
    source_type: Optional[AlertSourceType] = None
    title: Optional[str] = None
    evidence_summary: Optional[str] = None
    assigned_responder_id: Optional[str] = None
    resolved_at: Optional[datetime] = None
    resolved_by: Optional[str] = None
    resolution_notes: Optional[str] = None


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


class AlertResolveRequest(BaseModel):
    resolution_notes: Optional[str] = Field(None, max_length=500)
    assigned_responder_id: Optional[str] = Field(None, max_length=128)


class SafetyIncidentCreate(BaseModel):
    user_id: str
    event_category: EventCategory
    urgency_level: UrgencyLevel
    title: str = Field(..., min_length=1, max_length=140)
    evidence_summary: Optional[str] = Field(None, max_length=600)
    lat: Optional[float] = Field(None, ge=-90.0, le=90.0)
    lng: Optional[float] = Field(None, ge=-180.0, le=180.0)
    zone_id: Optional[str] = Field(None, max_length=128)

    @field_validator("user_id")
    @classmethod
    def _validate_incident_user_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "user_id")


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


class SafeZoneCategory(str, Enum):
    HOME = "home"
    SCHOOL = "school"
    HOSPITAL = "hospital"
    RELATIVES_HOME = "relatives_home"
    CUSTOM = "custom"


_SAFE_ZONE_CATEGORY_ALIASES: dict[str, SafeZoneCategory] = {
    "home": SafeZoneCategory.HOME,
    "school": SafeZoneCategory.SCHOOL,
    "hospital": SafeZoneCategory.HOSPITAL,
    "relatives_home": SafeZoneCategory.RELATIVES_HOME,
    "relatives home": SafeZoneCategory.RELATIVES_HOME,
    "relatives' home": SafeZoneCategory.RELATIVES_HOME,
    "relatives-home": SafeZoneCategory.RELATIVES_HOME,
    "relative_home": SafeZoneCategory.RELATIVES_HOME,
    "relative home": SafeZoneCategory.RELATIVES_HOME,
    "custom": SafeZoneCategory.CUSTOM,
}


def normalize_safe_zone_category(
    value: Any,
    *,
    allow_fallback: bool = False,
) -> SafeZoneCategory:
    """Normalize a safe-zone / saved-place category enum or label."""
    if isinstance(value, SafeZoneCategory):
        return value
    if value is None:
        return SafeZoneCategory.CUSTOM
    if isinstance(value, str):
        cleaned = " ".join(value.strip().lower().split())
        if not cleaned:
            return SafeZoneCategory.CUSTOM
        mapped = _SAFE_ZONE_CATEGORY_ALIASES.get(cleaned)
        if mapped is not None:
            return mapped
    if allow_fallback:
        return SafeZoneCategory.CUSTOM
    raise ValueError(
        "Unsupported safe zone category. Must be one of: home, school, hospital, relatives_home, custom."
    )


class SafeZoneCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100, description="Human-readable zone label e.g. Home, School")
    description: Optional[str] = Field(None, max_length=500)
    category: SafeZoneCategory = SafeZoneCategory.CUSTOM
    geometry_type: SafeZoneGeometryType = SafeZoneGeometryType.CIRCLE
    center_lat: Optional[float] = Field(None, ge=-90, le=90, allow_inf_nan=False)
    center_lng: Optional[float] = Field(None, ge=-180, le=180, allow_inf_nan=False)
    radius_m: Optional[float] = Field(None, gt=0, le=50000, allow_inf_nan=False)
    polygon_vertices: Optional[list[list[float]]] = Field(
        None,
        description="List of [latitude, longitude] pairs defining polygon vertices. Minimum 3 points."
    )
    is_enabled: bool = True

    @field_validator("name")
    @classmethod
    def _validate_zone_name(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Safe zone name must not be empty.")
        return trimmed

    @field_validator("category", mode="before")
    @classmethod
    def _validate_category(cls, value: Any) -> SafeZoneCategory:
        return normalize_safe_zone_category(value, allow_fallback=False)


class SafeZoneUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=100)
    description: Optional[str] = Field(None, max_length=500)
    category: Optional[SafeZoneCategory] = None
    geometry_type: Optional[SafeZoneGeometryType] = None
    center_lat: Optional[float] = Field(None, ge=-90, le=90, allow_inf_nan=False)
    center_lng: Optional[float] = Field(None, ge=-180, le=180, allow_inf_nan=False)
    radius_m: Optional[float] = Field(None, gt=0, le=50000, allow_inf_nan=False)
    polygon_vertices: Optional[list[list[float]]] = None
    is_enabled: Optional[bool] = None

    @field_validator("name")
    @classmethod
    def _validate_optional_zone_name(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Safe zone name must not be empty.")
        return trimmed

    @field_validator("category", mode="before")
    @classmethod
    def _validate_optional_category(cls, value: Any) -> Optional[SafeZoneCategory]:
        if value is None:
            return None
        return normalize_safe_zone_category(value, allow_fallback=False)


class SafeZoneResponse(BaseModel):
    zone_id: str
    user_id: str
    name: str
    description: Optional[str] = None
    category: SafeZoneCategory = SafeZoneCategory.CUSTOM
    geometry_type: SafeZoneGeometryType
    center_lat: Optional[float] = None
    center_lng: Optional[float] = None
    radius_m: Optional[float] = None
    polygon_vertices: Optional[list[list[float]]] = None
    is_enabled: bool
    created_at: datetime
    updated_at: datetime


# ---------- Phase 1: Patient Care Profile, Clinical Records & Consent Revocation ----------

class ConsentRevokeScope(str, Enum):
    TELEMETRY = "telemetry"
    ALL = "all"


class ConsentRevokeRequest(BaseModel):
    user_id: str
    scope: ConsentRevokeScope = ConsentRevokeScope.TELEMETRY
    reason: Optional[str] = Field(None, max_length=240)

    @field_validator("user_id")
    @classmethod
    def _validate_revoke_user_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "user_id")


class EmergencyContactItem(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    relationship: str = Field(..., min_length=1, max_length=80)
    phone: str = Field(..., min_length=3, max_length=40)
    notes: Optional[str] = Field(None, max_length=200)


class AllergyItem(BaseModel):
    allergen: str = Field(..., min_length=1, max_length=120)
    reaction: Optional[str] = Field(None, max_length=200)
    severity: Optional[str] = Field(None, max_length=40)


class PatientCareProfileUpsert(BaseModel):
    emergency_contacts: list[EmergencyContactItem] = Field(default_factory=list, max_length=20)
    allergies: list[AllergyItem] = Field(default_factory=list, max_length=50)
    comorbidities: list[str] = Field(default_factory=list, max_length=50)
    communication_needs: Optional[str] = Field(None, max_length=600)
    preferred_language: Optional[str] = Field(None, max_length=80)
    baseline_cognition_notes: Optional[str] = Field(None, max_length=1000)
    baseline_mobility_notes: Optional[str] = Field(None, max_length=1000)
    mobility_aids: Optional[str] = Field(None, max_length=300)
    supervision_requirement: Optional[str] = Field(None, max_length=300)
    known_triggers: list[str] = Field(default_factory=list, max_length=50)
    calming_strategies: list[str] = Field(default_factory=list, max_length=50)
    safety_instructions: Optional[str] = Field(None, max_length=1500)


class PatientCareProfileResponse(PatientCareProfileUpsert):
    patient_id: str
    updated_by: Optional[str] = None
    updated_at: Optional[datetime] = None


class ClinicalRecordType(str, Enum):
    DIAGNOSIS = "DIAGNOSIS"
    DEMENTIA_STAGE = "DEMENTIA_STAGE"
    MEDICAL_INSTRUCTION = "MEDICAL_INSTRUCTION"
    CLINICAL_NOTE = "CLINICAL_NOTE"


class ClinicalCertaintyStatus(str, Enum):
    CLINICIAN_CONFIRMED = "CLINICIAN_CONFIRMED"
    SUSPECTED = "SUSPECTED"
    CAREGIVER_REPORTED = "CAREGIVER_REPORTED"
    TRANSCRIBED_FROM_CLINICIAN_DOCUMENT = "TRANSCRIBED_FROM_CLINICIAN_DOCUMENT"


class ClinicalRecordCreate(BaseModel):
    record_type: ClinicalRecordType
    title: str = Field(..., min_length=1, max_length=200)
    clinical_stage: Optional[str] = Field(None, max_length=120)
    certainty_status: ClinicalCertaintyStatus
    details: Optional[str] = Field(None, max_length=2000)
    source_label: Optional[str] = Field(None, max_length=200)
    effective_from: Optional[datetime] = None
    supersedes_record_id: Optional[str] = Field(None, max_length=128)

    @field_validator("effective_from")
    @classmethod
    def _normalize_effective_from(cls, value: Optional[datetime]) -> Optional[datetime]:
        return _normalize_datetime_utc(value)


class ClinicalRecordResponse(BaseModel):
    record_id: str
    patient_id: str
    record_type: ClinicalRecordType
    title: str
    clinical_stage: Optional[str] = None
    certainty_status: ClinicalCertaintyStatus
    details: Optional[str] = None
    source_label: Optional[str] = None
    effective_from: datetime
    superseded_at: Optional[datetime] = None
    superseded_by_record_id: Optional[str] = None
    author_id: str
    author_role: str
    created_at: datetime


# ---------- Phase 2: Care Plans, Discharge, Medications, Tasks & Clinician Access ----------

class CarePlanCreate(BaseModel):
    supervision_requirement: Optional[str] = Field(None, max_length=600)
    safety_precautions: Optional[str] = Field(None, max_length=1200)
    care_instructions: Optional[str] = Field(None, max_length=1500)
    mobility_requirements: Optional[str] = Field(None, max_length=600)
    communication_guidance: Optional[str] = Field(None, max_length=600)
    effective_from: Optional[datetime] = None

    @field_validator("effective_from")
    @classmethod
    def _normalize_plan_eff(cls, value: Optional[datetime]) -> Optional[datetime]:
        return _normalize_datetime_utc(value)


class ReadinessItem(BaseModel):
    item_id: str = Field(..., min_length=1, max_length=64)
    description: str = Field(..., min_length=1, max_length=300)
    required: bool = True
    responsible_person: Optional[str] = Field(None, max_length=120)
    status: str = Field(default="PENDING", pattern="^(PENDING|DONE|NA)$")
    completed_at: Optional[datetime] = None
    acknowledged_by: Optional[str] = Field(None, max_length=128)


class FollowUpAppointmentItem(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    scheduled_at: Optional[datetime] = None
    provider: Optional[str] = Field(None, max_length=120)
    location: Optional[str] = Field(None, max_length=200)
    notes: Optional[str] = Field(None, max_length=300)


class DischargePlanUpsert(BaseModel):
    care_plan_id: Optional[str] = Field(None, max_length=128)
    discharge_date: Optional[datetime] = None
    destination: Optional[str] = Field(None, max_length=200)
    discharge_summary: Optional[str] = Field(None, max_length=2000)
    home_care_instructions: Optional[str] = Field(None, max_length=2000)
    equipment_required: list[str] = Field(default_factory=list, max_length=30)
    follow_up_appointments: list[FollowUpAppointmentItem] = Field(default_factory=list, max_length=30)
    readiness_items: list[ReadinessItem] = Field(default_factory=list, max_length=40)

    @field_validator("discharge_date")
    @classmethod
    def _normalize_discharge_dt(cls, value: Optional[datetime]) -> Optional[datetime]:
        return _normalize_datetime_utc(value)


class MedicationReconciliationStatus(str, Enum):
    CONTINUED = "CONTINUED"
    NEW = "NEW"
    CHANGED = "CHANGED"
    HELD = "HELD"
    DISCONTINUED = "DISCONTINUED"


class MedicationCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=160)
    prescribed_dose: str = Field(..., min_length=1, max_length=120)
    route: str = Field(..., min_length=1, max_length=80)
    frequency_text: str = Field(..., min_length=1, max_length=160)
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    reconciliation_status: MedicationReconciliationStatus = MedicationReconciliationStatus.CONTINUED
    instructions: Optional[str] = Field(None, max_length=600)
    source_label: Optional[str] = Field(None, max_length=200)
    is_high_risk: bool = False


class MedicationScheduleType(str, Enum):
    RECURRING = "RECURRING"
    PRN = "PRN"


class MedicationScheduleCreate(BaseModel):
    schedule_type: MedicationScheduleType = MedicationScheduleType.RECURRING
    time_slots: list[str] = Field(default_factory=list, max_length=12)
    timezone: str = Field(default="UTC", min_length=1, max_length=64)
    prn_min_interval_minutes: Optional[int] = Field(None, ge=15, le=10080)
    prn_max_daily_doses: Optional[int] = Field(None, ge=1, le=24)
    responsible_caregiver_id: Optional[str] = Field(None, max_length=128)

    @field_validator("time_slots")
    @classmethod
    def _validate_time_slots(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in value:
            s = (raw or "").strip()
            parts = s.split(":")
            if len(parts) != 2 or len(parts[0]) != 2 or len(parts[1]) != 2 or not (parts[0].isdigit() and parts[1].isdigit()):
                raise ValueError(f"Invalid 24-hour time slot '{raw}'. Expected HH:MM.")
            hh, mm = int(parts[0]), int(parts[1])
            if not (0 <= hh <= 23 and 0 <= mm <= 59):
                raise ValueError(f"Time slot '{raw}' out of 24-hour range (00:00-23:59).")
            norm = f"{hh:02d}:{mm:02d}"
            if norm not in seen:
                seen.add(norm)
                cleaned.append(norm)
        return sorted(cleaned)


class MedicationAdminStatus(str, Enum):
    GIVEN = "GIVEN"
    MISSED = "MISSED"
    REFUSED = "REFUSED"
    HELD = "HELD"


class MedicationAdministrationCreate(BaseModel):
    schedule_id: str = Field(..., min_length=1, max_length=128)
    scheduled_for: Optional[datetime] = None
    scheduled_date: Optional[str] = Field(None, max_length=10)
    time_slot: Optional[str] = Field(None, max_length=5)
    status: MedicationAdminStatus
    notes: Optional[str] = Field(None, max_length=400)

    @field_validator("scheduled_for")
    @classmethod
    def _normalize_scheduled_for(cls, value: Optional[datetime]) -> Optional[datetime]:
        return _normalize_datetime_utc(value)


class CareTaskStatus(str, Enum):
    OPEN = "OPEN"
    DONE = "DONE"
    SKIPPED = "SKIPPED"


class CareTaskCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    category: str = Field(default="DAILY_CARE", min_length=1, max_length=60)
    care_plan_id: Optional[str] = Field(None, max_length=128)
    responsible_caregiver_id: Optional[str] = Field(None, max_length=128)
    due_at: Optional[datetime] = None
    handover_notes: Optional[str] = Field(None, max_length=600)

    @field_validator("due_at")
    @classmethod
    def _normalize_due_at(cls, value: Optional[datetime]) -> Optional[datetime]:
        return _normalize_datetime_utc(value)


class CareTaskUpdate(BaseModel):
    status: Optional[CareTaskStatus] = None
    handover_notes: Optional[str] = Field(None, max_length=600)
    responsible_caregiver_id: Optional[str] = Field(None, max_length=128)


class ClinicianAccessAssign(BaseModel):
    clinician_id: str = Field(..., min_length=1, max_length=128)
    can_read_medical: bool = True
    can_write_clinical: bool = False
    can_author_plans: bool = False
    can_read_emergency: bool = True

    @field_validator("clinician_id")
    @classmethod
    def _validate_clin_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "clinician_id")


# ---------- Phase 3: Typed Daily Care Observations ----------

class ObservationSourceKind(str, Enum):
    CAREGIVER = "CAREGIVER"
    CLINICIAN = "CLINICIAN"
    PATIENT = "PATIENT"
    SENSOR = "SENSOR"


class ObservationSeverity(str, Enum):
    INFO = "INFO"
    CONCERN = "CONCERN"
    URGENT = "URGENT"


class FallIncidentDetails(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observation_type: Literal["FALL_INCIDENT"]
    location_context: Optional[str] = Field(None, max_length=120)
    witnessed: bool = False
    suspected_injury: bool = False
    head_impact: bool = False
    assistance_needed: bool = False


class BehaviouralDetails(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observation_type: Literal["BEHAVIOURAL"]
    symptom: Literal["AGITATION", "CONFUSION", "DISTRESS", "WANDERING_ATTEMPT", "REPEATED_QUESTIONS"]
    trigger_noted: Optional[str] = Field(None, max_length=200)
    calming_response: Optional[str] = Field(None, max_length=200)


class MobilityDetails(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observation_type: Literal["MOBILITY"]
    mobility_status: Literal["INDEPENDENT", "ASSISTED", "UNSTEADY", "UNABLE"]
    aid_used: Optional[str] = Field(None, max_length=120)


class HydrationNutritionDetails(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observation_type: Literal["HYDRATION_NUTRITION"]
    intake_kind: Literal["FLUIDS", "MEAL"]
    amount: Literal["ADEQUATE", "REDUCED", "REFUSED"]


class SleepDetails(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observation_type: Literal["SLEEP"]
    duration_hours: float = Field(..., ge=0.0, le=24.0)
    disturbance_count: int = Field(default=0, ge=0, le=50)
    night_wandering: bool = False


CareObservationDetailsUnion = Annotated[
    Union[
        FallIncidentDetails,
        BehaviouralDetails,
        MobilityDetails,
        HydrationNutritionDetails,
        SleepDetails,
    ],
    Field(discriminator="observation_type"),
]


class CareObservationCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observed_at: Optional[datetime] = None
    source_kind: ObservationSourceKind = ObservationSourceKind.CAREGIVER
    severity: ObservationSeverity = ObservationSeverity.INFO
    details: CareObservationDetailsUnion
    notes: Optional[str] = Field(None, max_length=500)
    supersedes_obs_id: Optional[str] = Field(None, max_length=128)

    @field_validator("observed_at")
    @classmethod
    def _normalize_obs_at(cls, value: Optional[datetime]) -> Optional[datetime]:
        return _normalize_datetime_utc(value)
