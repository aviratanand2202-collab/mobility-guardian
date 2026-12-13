"""
Risk history query router.

Provides endpoints to query a patient's historical risk trend line
and inspect full raw RiskScoreOutput payloads.
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
import json
from typing import Any, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import select

from app.db import async_session, RiskScoreHistoryRow
from app.models import Location, validate_safe_identifier
from app.routers.consent import is_consented
from app.services.auth_service import (
    AuthenticatedActor,
    authorize_patient_access,
    get_current_actor,
)
from app.services.movement_summary import (
    DailyMovementSummary,
    compute_daily_movement_summary,
)

router = APIRouter()


def _validate_path_id(value: str, field_name: str = "user_id") -> str:
    try:
        return validate_safe_identifier(value, field_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))


class RiskHistoryEntry(BaseModel):
    id: int
    timestamp: datetime
    risk_tier: str
    risk_score: float
    polling_tier: int
    grid_cell_id: Optional[str] = None
    location: Optional[Location] = None
    ml_evaluation: Optional[dict[str, Any]] = None
    sensor_metrics: Optional[dict[str, Any]] = None
    wearable_metrics: Optional[dict[str, Any]] = None
    polling_instruction: Optional[dict[str, Any]] = None
    battery_override_active: Optional[bool] = None
    explainability: Optional[dict[str, Any]] = None
    signal_state: Optional[str] = None
    pdr_tier: Optional[str] = None
    geofence_status: Optional[str] = None
    breached_zones: Optional[list[str]] = None
    gps_degraded_duration_sec: Optional[float] = None


def _parse_raw_dict(raw_json: Optional[str]) -> Optional[dict[str, Any]]:
    """Safely deserialize stored raw_output_json into a dict."""
    if not raw_json:
        return None
    try:
        data = json.loads(raw_json)
        if isinstance(data, dict):
            return data
    except Exception:
        return None
    return None


def _extract_dict_field(data: Optional[dict[str, Any]], key: str) -> Optional[dict[str, Any]]:
    if not data:
        return None
    val = data.get(key)
    return val if isinstance(val, dict) else None


def _extract_ml_evaluation(raw_json: Optional[str], data: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """Extract ml_evaluation dict from raw_output_json if present."""
    parsed = data if data is not None else _parse_raw_dict(raw_json)
    return _extract_dict_field(parsed, "ml_evaluation")


def _extract_location(raw_json: Optional[str], data: Optional[dict[str, Any]] = None) -> Optional[Location]:
    """
    Extract Location model from raw_output_json if present.
    Returns None gracefully if raw_json is missing, invalid JSON,
    or predates the addition of the location field.
    """
    parsed = data if data is not None else _parse_raw_dict(raw_json)
    loc_data = _extract_dict_field(parsed, "location")
    if loc_data:
        lat = loc_data.get("lat")
        lng = loc_data.get("lng")
        if lat is not None and lng is not None:
            try:
                return Location(
                    lat=lat,
                    lng=lng,
                    altitude_m=loc_data.get("altitude_m"),
                )
            except Exception:
                return None
    return None


def _parse_datetime(val: Optional[str], default: Optional[datetime] = None) -> Optional[datetime]:
    if val is None or not val.strip():
        return default
    try:
        cleaned = val.strip().replace(" ", "+")
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid ISO datetime format: '{val}'. Expected ISO-8601 string.",
        )


@router.get("/{user_id}", response_model=List[RiskHistoryEntry])
async def get_user_risk_history(
    user_id: str,
    start: Optional[str] = Query(None, description="Start timestamp (ISO-8601 UTC)"),
    end: Optional[str] = Query(None, description="End timestamp (ISO-8601 UTC)"),
    limit: int = Query(500, description="Max results (default 500, capped at 2000)"),
    actor: AuthenticatedActor = Depends(get_current_actor),
) -> List[RiskHistoryEntry]:
    """
    Retrieve lightweight historical risk records for a patient over a time range,
    ordered ascending by timestamp for efficient trend line visualization.
    """
    start_dt = _parse_datetime(start, default=None)
    end_dt = _parse_datetime(end, default=None)
    user_id = _validate_path_id(user_id, "user_id")
    await authorize_patient_access(actor, user_id, action="read_patient_data")
    if not actor.is_legacy_dev and not await is_consented(user_id):
        raise HTTPException(status_code=403, detail="Consent not granted or revoked for this patient.")

    # Respect and cap limit between 1 and 2000
    capped_limit = max(1, min(limit, 2000))

    async with async_session() as session:
        stmt = select(RiskScoreHistoryRow).where(RiskScoreHistoryRow.user_id == user_id)
        if start_dt is not None:
            stmt = stmt.where(RiskScoreHistoryRow.timestamp >= start_dt)
        if end_dt is not None:
            stmt = stmt.where(RiskScoreHistoryRow.timestamp <= end_dt)

        if start_dt is None:
            # When start is not specified, fetch the most recent records up to capped_limit
            # and sort ascending so the result is chronological
            stmt = stmt.order_by(RiskScoreHistoryRow.timestamp.desc(), RiskScoreHistoryRow.id.desc()).limit(capped_limit)
            result = await session.execute(stmt)
            rows = list(reversed(result.scalars().all()))
        else:
            stmt = stmt.order_by(RiskScoreHistoryRow.timestamp.asc(), RiskScoreHistoryRow.id.asc()).limit(capped_limit)
            result = await session.execute(stmt)
            rows = result.scalars().all()

    entries: List[RiskHistoryEntry] = []
    for row in rows:
        raw_data = _parse_raw_dict(row.raw_output_json)
        entries.append(
            RiskHistoryEntry(
                id=row.id,
                timestamp=(
                    row.timestamp
                    if row.timestamp.tzinfo is not None
                    else row.timestamp.replace(tzinfo=timezone.utc)
                ),
                risk_tier=row.risk_tier,
                risk_score=row.risk_score,
                polling_tier=row.polling_tier,
                grid_cell_id=row.grid_cell_id,
                location=_extract_location(row.raw_output_json, raw_data),
                ml_evaluation=_extract_ml_evaluation(row.raw_output_json, raw_data),
                sensor_metrics=_extract_dict_field(raw_data, "sensor_metrics"),
                wearable_metrics=_extract_dict_field(raw_data, "wearable_metrics"),
                polling_instruction=_extract_dict_field(raw_data, "polling_instruction"),
                battery_override_active=(
                    raw_data.get("battery_override_active")
                    if raw_data and isinstance(raw_data.get("battery_override_active"), bool)
                    else None
                ),
                explainability=_extract_dict_field(raw_data, "explainability"),
                signal_state=(
                    str(raw_data["signal_state"])
                    if raw_data and raw_data.get("signal_state") is not None
                    else None
                ),
                pdr_tier=(
                    str(raw_data["pdr_tier"])
                    if raw_data and raw_data.get("pdr_tier") is not None
                    else None
                ),
                geofence_status=(
                    str(raw_data["geofence_status"])
                    if raw_data and raw_data.get("geofence_status") is not None
                    else None
                ),
                breached_zones=(
                    raw_data.get("breached_zones")
                    if raw_data and isinstance(raw_data.get("breached_zones"), list)
                    else None
                ),
                gps_degraded_duration_sec=(
                    float(raw_data["gps_degraded_duration_sec"])
                    if raw_data and isinstance(raw_data.get("gps_degraded_duration_sec"), (int, float))
                    else None
                ),
            )
        )
    return entries


@router.get("/{user_id}/daily-summary", response_model=DailyMovementSummary)
async def get_user_daily_movement_summary(
    user_id: str,
    date: Optional[str] = Query(
        None,
        description="Local calendar date (YYYY-MM-DD) in `tz`; defaults to current date in `tz`.",
    ),
    tz: str = Query(
        "UTC",
        description="Selected IANA timezone (e.g. 'America/New_York', 'Asia/Kolkata') or fixed offset ('+05:30') used to bound the local calendar day.",
    ),
    actor: AuthenticatedActor = Depends(get_current_actor),
) -> DailyMovementSummary:
    """
    Read-only daily movement summary aggregating verified distance, frequently visited
    saved places, inside/outside/unverified safe-zone durations, and unusual alert events.
    """
    user_id = _validate_path_id(user_id, "user_id")
    await authorize_patient_access(actor, user_id, action="read_patient_data")
    if not await is_consented(user_id):
        raise HTTPException(status_code=403, detail="Consent not granted or revoked for this patient.")

    try:
        return await compute_daily_movement_summary(
            user_id,
            date_str=date,
            tz_name=tz,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/{user_id}/{history_id}/raw")
async def get_user_risk_history_raw(
    user_id: str,
    history_id: int,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """
    Retrieve and return the full deserialized RiskScoreOutput JSON for a specific
    historical record, including kinematic_features, trigger_state, and explainability.
    """
    user_id = _validate_path_id(user_id, "user_id")
    await authorize_patient_access(actor, user_id, action="read_patient_data")
    if not actor.is_legacy_dev and not await is_consented(user_id):
        raise HTTPException(status_code=403, detail="Consent not granted or revoked for this patient.")
    async with async_session() as session:
        result = await session.execute(
            select(RiskScoreHistoryRow).where(
                RiskScoreHistoryRow.id == history_id,
                RiskScoreHistoryRow.user_id == user_id,
            )
        )
        row = result.scalar_one_or_none()

    if row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Risk history record {history_id} not found for user {user_id}",
        )

    try:
        return json.loads(row.raw_output_json)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Corrupted raw history JSON")
