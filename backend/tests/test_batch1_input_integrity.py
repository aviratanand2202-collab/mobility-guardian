"""Batch 1 regression tests for Pydantic telemetry and companion input integrity."""

from datetime import datetime, timezone
import math

import pytest
from pydantic import ValidationError

from backend.app.models import (
    CompanionLocationUpdate,
    IMUMetrics,
    Location,
    PDRTierState,
    SensorMetrics,
    SignalState,
    SignalStatus,
    TelemetryPayload,
    WearableMetrics,
)


def _valid_telemetry_kwargs() -> dict:
    return {
        "user_id": "patient_batch1",
        "timestamp": "2026-10-11T12:00:00Z",
        "location": {"lat": 39.98, "lng": 116.31, "altitude_m": 42.0},
        "sensor_metrics": {
            "horizontal_accuracy_m": 5.0,
            "speed_mps": 1.2,
            "heading_deg": 90.0,
            "battery_pct": 85,
        },
        "signal_status": {"state": SignalState.VALID},
    }


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_location_rejects_non_finite_values(bad_val):
    with pytest.raises(ValidationError):
        Location(lat=bad_val, lng=116.31, altitude_m=10.0)
    with pytest.raises(ValidationError):
        Location(lat=39.98, lng=bad_val, altitude_m=10.0)
    with pytest.raises(ValidationError):
        Location(lat=39.98, lng=116.31, altitude_m=bad_val)


def test_location_allows_negative_altitude_and_boundary_coords():
    loc = Location(lat=-90.0, lng=180.0, altitude_m=-15.5)
    assert loc.lat == -90.0
    assert loc.lng == 180.0
    assert loc.altitude_m == -15.5


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf, -0.01])
def test_sensor_metrics_rejects_non_finite_or_negative(bad_val):
    with pytest.raises(ValidationError):
        SensorMetrics(
            horizontal_accuracy_m=bad_val,
            speed_mps=1.0,
            heading_deg=90.0,
            battery_pct=80,
        )
    with pytest.raises(ValidationError):
        SensorMetrics(
            horizontal_accuracy_m=5.0,
            speed_mps=bad_val,
            heading_deg=90.0,
            battery_pct=80,
        )


@pytest.mark.parametrize("bad_heading", [math.nan, math.inf, -math.inf, -1.0, 360.1])
def test_sensor_metrics_rejects_invalid_heading(bad_heading):
    with pytest.raises(ValidationError):
        SensorMetrics(
            horizontal_accuracy_m=5.0,
            speed_mps=1.0,
            heading_deg=bad_heading,
            battery_pct=80,
        )


@pytest.mark.parametrize("bad_disp", [math.nan, math.inf, -math.inf, -1.0])
def test_imu_metrics_rejects_non_finite_or_negative_displacement(bad_disp):
    with pytest.raises(ValidationError):
        IMUMetrics(
            step_count_since_last_gps=10,
            net_displacement_m=bad_disp,
            pdr_tier_state=PDRTierState.INDOOR_PACING,
        )


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_companion_location_rejects_non_finite_and_negative_accuracy(bad_val):
    with pytest.raises(ValidationError):
        CompanionLocationUpdate(companion_token="tok", lat=bad_val, lng=116.31, accuracy_m=5.0)
    with pytest.raises(ValidationError):
        CompanionLocationUpdate(companion_token="tok", lat=39.98, lng=bad_val, accuracy_m=5.0)
    with pytest.raises(ValidationError):
        CompanionLocationUpdate(companion_token="tok", lat=39.98, lng=116.31, accuracy_m=bad_val)
    with pytest.raises(ValidationError):
        CompanionLocationUpdate(companion_token="tok", lat=39.98, lng=116.31, accuracy_m=-1.0)


def test_timestamps_normalize_naive_and_offsets_to_utc():
    naive_payload = _valid_telemetry_kwargs()
    naive_payload["timestamp"] = "2026-10-11T12:00:00"
    naive_payload["signal_status"] = {
        "state": SignalState.DEGRADED_SIGNAL,
        "degraded_since": "2026-10-11T17:29:00+05:30",
    }
    naive_payload["wearable_metrics"] = {
        "heart_rate_bpm": 78,
        "timestamp": "2026-10-11T17:30:00+05:30",
    }

    model = TelemetryPayload(**naive_payload)
    assert model.timestamp.tzinfo == timezone.utc
    assert model.timestamp == datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    assert model.signal_status.degraded_since == datetime(2026, 10, 11, 11, 59, 0, tzinfo=timezone.utc)
    assert model.wearable_metrics.timestamp == datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)

    comp = CompanionLocationUpdate(
        companion_token="tok_comp_1",
        lat=39.98,
        lng=116.31,
        accuracy_m=0.0,
        timestamp="2026-10-11T08:00:00-04:00",
    )
    assert comp.timestamp == datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
