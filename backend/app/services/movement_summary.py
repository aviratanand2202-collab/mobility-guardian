"""
Read-Only Daily Movement Summary Aggregation Service (Batch A2).

Computes daily patient movement insights strictly from persisted SQLite records
(`RiskScoreHistoryRow`, `SafeZoneRow`, `AlertRecordRow`) without mutating telemetry,
risk scores, alerts, or inventing unverified movement across signal/GPS outages.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date as date_cls, datetime, time, timedelta, timezone, tzinfo
import json
import math
import re
from typing import Any, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import AlertRecordRow, RiskScoreHistoryRow, SafeZoneRow, async_session
from app.models import SafeZoneCategory, normalize_safe_zone_category
from app.services.safe_zone_service import safe_zone_row_to_geometry
from ml.src.geofence import CircularSafeArea, PolygonSafeArea
from ml.src.profile import haversine_distance

MAX_CONTINUOUS_SEGMENT_GAP_SEC: float = 300.0
MAX_HORIZONTAL_ACCURACY_M: float = 25.0
MAX_PLAUSIBLE_SPEED_MPS: float = 45.0

_STRICT_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FIXED_OFFSET_RE = re.compile(r"^([+-])(\d{2}):(\d{2})$")


def _normalize_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def resolve_patient_timezone(tz_name: Optional[str]) -> tuple[str, tzinfo]:
    """Resolve an IANA timezone name or fixed UTC offset string (`+HH:MM`)."""
    cleaned = (tz_name or "UTC").strip()
    if not cleaned:
        cleaned = "UTC"
    if cleaned.upper() in ("UTC", "Z", "ETC/UTC"):
        return "UTC", timezone.utc

    off_match = _FIXED_OFFSET_RE.match(cleaned)
    if off_match:
        sign = 1 if off_match.group(1) == "+" else -1
        hours = int(off_match.group(2))
        minutes = int(off_match.group(3))
        total_minutes = sign * (hours * 60 + minutes)
        if minutes >= 60 or total_minutes < -12 * 60 or total_minutes > 14 * 60:
            raise ValueError(f"UTC offset out of valid range (-12:00 to +14:00): '{cleaned}'.")
        return cleaned, timezone(timedelta(minutes=total_minutes))

    try:
        zi = ZoneInfo(cleaned)
    except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
        raise ValueError(f"Unknown or invalid timezone identifier: '{cleaned}'.") from exc
    return cleaned, zi


def resolve_local_day_window(
    date_str: Optional[str],
    tz_name: Optional[str],
) -> tuple[str, str, datetime, datetime]:
    """Resolve local calendar date window `[utc_start, utc_end)` respecting DST transitions."""
    canonical_tz, tz_obj = resolve_patient_timezone(tz_name)
    if date_str is None or not date_str.strip():
        target_date = datetime.now(tz_obj).date()
    else:
        raw_date = date_str.strip()
        if not _STRICT_DATE_RE.match(raw_date):
            raise ValueError(f"Invalid date '{date_str}'. Expected strict YYYY-MM-DD format.")
        try:
            target_date = date_cls.fromisoformat(raw_date)
        except ValueError as exc:
            raise ValueError(f"Invalid calendar date '{date_str}'.") from exc

    local_start = datetime.combine(target_date, time.min, tzinfo=tz_obj)
    local_next_day = datetime.combine(target_date + timedelta(days=1), time.min, tzinfo=tz_obj)
    utc_start = local_start.astimezone(timezone.utc)
    utc_end = local_next_day.astimezone(timezone.utc)
    return target_date.isoformat(), canonical_tz, utc_start, utc_end


def _parse_raw_dict(raw_json: Optional[str]) -> Optional[dict[str, Any]]:
    if not raw_json:
        return None
    try:
        parsed = json.loads(raw_json)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


@dataclass(frozen=True)
class _ParsedPoint:
    ts: datetime
    lat: Optional[float]
    lng: Optional[float]
    signal_state: str
    accuracy_m: Optional[float]
    is_valid_fix: bool


def _parse_history_point(row: RiskScoreHistoryRow) -> _ParsedPoint:
    ts = _normalize_utc(row.timestamp)
    raw = _parse_raw_dict(row.raw_output_json) or {}

    signal_state = str(raw.get("signal_state") or "VALID").upper()
    sensor = raw.get("sensor_metrics") if isinstance(raw.get("sensor_metrics"), dict) else {}
    raw_acc = sensor.get("horizontal_accuracy_m")
    acc_m: Optional[float] = None
    if isinstance(raw_acc, (int, float)) and not isinstance(raw_acc, bool) and math.isfinite(float(raw_acc)):
        acc_m = float(raw_acc)

    loc = raw.get("location") if isinstance(raw.get("location"), dict) else {}
    raw_lat = loc.get("lat")
    raw_lng = loc.get("lng")
    lat: Optional[float] = None
    lng: Optional[float] = None
    if (
        isinstance(raw_lat, (int, float))
        and not isinstance(raw_lat, bool)
        and isinstance(raw_lng, (int, float))
        and not isinstance(raw_lng, bool)
    ):
        f_lat = float(raw_lat)
        f_lng = float(raw_lng)
        if math.isfinite(f_lat) and math.isfinite(f_lng) and -90.0 <= f_lat <= 90.0 and -180.0 <= f_lng <= 180.0:
            lat = f_lat
            lng = f_lng

    is_valid = (
        lat is not None
        and lng is not None
        and signal_state == "VALID"
        and (acc_m is None or acc_m <= MAX_HORIZONTAL_ACCURACY_M)
    )
    return _ParsedPoint(
        ts=ts,
        lat=lat,
        lng=lng,
        signal_state=signal_state,
        accuracy_m=acc_m,
        is_valid_fix=is_valid,
    )


def _classify_alert_event_type(zone_id: Optional[str], alert_tier: int) -> Optional[str]:
    if zone_id == "loop_detection":
        return "loop_detection"
    if zone_id == "behavioral_escalation":
        return "behavioral_escalation"
    if zone_id == "group_separation":
        return "group_separation"
    if zone_id and zone_id.startswith("zone_"):
        return "geofence_departure"
    if zone_id in (None, "") and alert_tier >= 2:
        return "unusual_movement"
    return None


class VisitedPlaceSummary(BaseModel):
    zone_id: str
    name: str
    category: SafeZoneCategory = SafeZoneCategory.CUSTOM
    visit_count: int = Field(ge=1)
    total_dwell_sec: float = Field(ge=0.0)
    first_seen_at: datetime
    last_seen_at: datetime
    is_brief_pass_through: bool = False


class UnusualEventItem(BaseModel):
    alert_id: str
    event_type: str
    zone_id: Optional[str] = None
    zone_name: Optional[str] = None
    alert_tier: int
    status: str
    timestamp: datetime


class UnusualEventsSummary(BaseModel):
    total_count: int = 0
    loop_events: int = 0
    behavioral_events: int = 0
    geofence_events: int = 0
    separation_events: int = 0
    unusual_movement_events: int = 0
    signal_continuity_events: int = 0
    sos_events: int = 0
    events: list[UnusualEventItem] = Field(default_factory=list)


class DataCoverageSummary(BaseModel):
    total_points: int = 0
    valid_points: int = 0
    degraded_or_invalid_points: int = 0
    valid_segments: int = 0
    skipped_gap_segments: int = 0
    skipped_unreliable_segments: int = 0
    skipped_jump_segments: int = 0
    safe_zone_configured: bool = False
    coverage_status: str = "NO_DATA"  # NO_DATA | INSUFFICIENT_EVIDENCE | PARTIAL | GOOD
    observed_span_sec: float = 0.0
    caveats: list[str] = Field(default_factory=list)


class DailyMovementSummary(BaseModel):
    user_id: str
    date: str
    timezone: str
    window_start_utc: datetime
    window_end_utc: datetime
    distance_travelled_m: Optional[float] = None
    time_inside_safe_zones_sec: Optional[float] = None
    time_outside_safe_zones_sec: Optional[float] = None
    unverified_time_sec: float = 0.0
    frequently_visited_places: list[VisitedPlaceSummary] = Field(default_factory=list)
    unusual_events: UnusualEventsSummary = Field(default_factory=UnusualEventsSummary)
    data_coverage: DataCoverageSummary = Field(default_factory=DataCoverageSummary)


def _format_duration_short(seconds: float) -> str:
    mins = max(1, round(seconds / 60.0))
    if mins < 60:
        return f"{mins}m"
    hours = mins // 60
    rem = mins % 60
    return f"{hours}h {rem}m" if rem else f"{hours}h"


async def compute_daily_movement_summary(
    user_id: str,
    *,
    date_str: Optional[str] = None,
    tz_name: Optional[str] = "UTC",
    session: Optional[AsyncSession] = None,
) -> DailyMovementSummary:
    """
    Aggregate a single calendar day's verified distance, saved-place visits,
    safe-zone vs unverified durations, and alert events for `user_id`.
    """
    iso_date, canonical_tz, utc_start, utc_end = resolve_local_day_window(date_str, tz_name)

    async def _query(db_sess: AsyncSession):
        hist_rows = (
            await db_sess.execute(
                select(RiskScoreHistoryRow)
                .where(
                    RiskScoreHistoryRow.user_id == user_id,
                    RiskScoreHistoryRow.timestamp >= utc_start,
                    RiskScoreHistoryRow.timestamp < utc_end,
                )
                .order_by(RiskScoreHistoryRow.timestamp.asc(), RiskScoreHistoryRow.id.asc())
            )
        ).scalars().all()

        sz_rows = (
            await db_sess.execute(
                select(SafeZoneRow).where(SafeZoneRow.user_id == user_id)
            )
        ).scalars().all()

        alert_rows = (
            await db_sess.execute(
                select(AlertRecordRow)
                .where(
                    AlertRecordRow.user_id == user_id,
                    AlertRecordRow.timestamp >= utc_start,
                    AlertRecordRow.timestamp < utc_end,
                )
                .order_by(AlertRecordRow.timestamp.desc(), AlertRecordRow.alert_id.asc())
            )
        ).scalars().all()
        return hist_rows, sz_rows, alert_rows

    if session is not None:
        hist_rows, sz_rows, alert_rows = await _query(session)
    else:
        async with async_session() as own_session:
            hist_rows, sz_rows, alert_rows = await _query(own_session)

    zone_name_by_id: dict[str, str] = {z.zone_id: z.name for z in sz_rows}
    enabled_zones: list[tuple[SafeZoneRow, CircularSafeArea | PolygonSafeArea]] = []
    for z_row in sz_rows:
        if not bool(z_row.is_enabled):
            continue
        geom = safe_zone_row_to_geometry(z_row)
        if geom is not None:
            enabled_zones.append((z_row, geom))
    has_enabled_zones = len(enabled_zones) > 0

    points = [_parse_history_point(r) for r in hist_rows]
    total_points = len(points)
    valid_points = sum(1 for p in points if p.is_valid_fix)
    degraded_or_invalid_points = total_points - valid_points

    distance_m = 0.0
    valid_segments = 0
    skipped_gap_segments = 0
    skipped_unreliable_segments = 0
    skipped_jump_segments = 0

    inside_sec = 0.0
    outside_sec = 0.0
    unverified_sec = 0.0
    telemetry_gap_sec = 0.0

    # Per-zone visit tracking
    visit_stats: dict[str, dict[str, Any]] = {}
    currently_inside_zones: set[str] = set()

    def _record_zone_presence(pt: _ParsedPoint, dt_since_prev: Optional[float], prev_valid: bool) -> None:
        nonlocal currently_inside_zones
        if not pt.is_valid_fix or pt.lat is None or pt.lng is None or not enabled_zones:
            currently_inside_zones = set()
            return

        new_inside: set[str] = set()
        for z_row, geom in enabled_zones:
            if geom.contains(pt.lat, pt.lng):
                zid = z_row.zone_id
                new_inside.add(zid)
                entry = visit_stats.get(zid)
                if entry is None:
                    visit_stats[zid] = {
                        "zone_id": zid,
                        "name": z_row.name,
                        "category": normalize_safe_zone_category(
                            getattr(z_row, "category", None), allow_fallback=True
                        ),
                        "visit_count": 1,
                        "total_dwell_sec": 0.0,
                        "first_seen_at": pt.ts,
                        "last_seen_at": pt.ts,
                    }
                else:
                    if zid not in currently_inside_zones:
                        entry["visit_count"] += 1
                    elif prev_valid and dt_since_prev is not None and 0.0 < dt_since_prev <= MAX_CONTINUOUS_SEGMENT_GAP_SEC:
                        entry["total_dwell_sec"] += dt_since_prev
                    entry["last_seen_at"] = pt.ts
        currently_inside_zones = new_inside

    if total_points >= 1:
        _record_zone_presence(points[0], None, False)

    for idx in range(1, total_points):
        prev = points[idx - 1]
        curr = points[idx]
        dt_sec = max(0.0, (curr.ts - prev.ts).total_seconds())

        if dt_sec > MAX_CONTINUOUS_SEGMENT_GAP_SEC:
            skipped_gap_segments += 1
            telemetry_gap_sec += dt_sec
            unverified_sec += dt_sec
            currently_inside_zones = set()
            _record_zone_presence(curr, None, False)
            continue

        _record_zone_presence(curr, dt_sec, prev.is_valid_fix)

        if not (prev.is_valid_fix and curr.is_valid_fix and prev.lat is not None and prev.lng is not None and curr.lat is not None and curr.lng is not None):
            skipped_unreliable_segments += 1
            unverified_sec += dt_sec
            continue

        # Valid continuous segment -> check speed sanity before adding distance
        seg_dist = float(haversine_distance(prev.lat, prev.lng, curr.lat, curr.lng))
        if dt_sec > 0.0 and (seg_dist / dt_sec) > MAX_PLAUSIBLE_SPEED_MPS:
            skipped_jump_segments += 1
            unverified_sec += dt_sec
            continue

        distance_m += seg_dist
        valid_segments += 1

        if not has_enabled_zones:
            unverified_sec += dt_sec
        else:
            prev_in = any(geom.contains(prev.lat, prev.lng) for _, geom in enabled_zones)
            curr_in = any(geom.contains(curr.lat, curr.lng) for _, geom in enabled_zones)
            if prev_in and curr_in:
                inside_sec += dt_sec
            elif not prev_in and not curr_in:
                outside_sec += dt_sec
            else:
                inside_sec += 0.5 * dt_sec
                outside_sec += 0.5 * dt_sec

    observed_span_sec = (
        max(0.0, (points[-1].ts - points[0].ts).total_seconds()) if total_points >= 2 else 0.0
    )

    visited_list = [
        VisitedPlaceSummary(
            zone_id=v["zone_id"],
            name=v["name"],
            category=v["category"],
            visit_count=v["visit_count"],
            total_dwell_sec=round(v["total_dwell_sec"], 1),
            first_seen_at=v["first_seen_at"],
            last_seen_at=v["last_seen_at"],
            is_brief_pass_through=(v["total_dwell_sec"] <= 0.0),
        )
        for v in visit_stats.values()
    ]
    visited_list.sort(key=lambda item: (-item.total_dwell_sec, -item.visit_count, item.name.lower()))

    # Alert events aggregation
    ev_summary = UnusualEventsSummary()
    for a in alert_rows:
        z_id = getattr(a, "zone_id", None)
        if z_id == "sos_emergency":
            ev_summary.sos_events += 1
            continue
        if z_id in ("gps_degradation", "telemetry_silence"):
            ev_summary.signal_continuity_events += 1
            continue
        classified = _classify_alert_event_type(z_id, int(a.alert_tier))
        if classified is None:
            continue
        ev_summary.total_count += 1
        if classified == "loop_detection":
            ev_summary.loop_events += 1
        elif classified == "behavioral_escalation":
            ev_summary.behavioral_events += 1
        elif classified == "geofence_departure":
            ev_summary.geofence_events += 1
        elif classified == "group_separation":
            ev_summary.separation_events += 1
        elif classified == "unusual_movement":
            ev_summary.unusual_movement_events += 1

        if len(ev_summary.events) < 25:
            ev_summary.events.append(
                UnusualEventItem(
                    alert_id=a.alert_id,
                    event_type=classified,
                    zone_id=z_id,
                    zone_name=zone_name_by_id.get(z_id) if z_id else None,
                    alert_tier=int(a.alert_tier),
                    status=str(a.status),
                    timestamp=_normalize_utc(a.timestamp),
                )
            )

    # Coverage classification & honest caveats
    caveats: list[str] = []
    if total_points == 0:
        coverage_status = "NO_DATA"
        caveats.append("No movement telemetry was recorded on this date.")
        out_distance: Optional[float] = None
        out_inside: Optional[float] = None
        out_outside: Optional[float] = None
    elif valid_points < 2 or valid_segments == 0:
        coverage_status = "INSUFFICIENT_EVIDENCE"
        caveats.append(
            "Fewer than 2 continuous valid GPS fixes exist for this date; distance and dwell durations cannot be reliably estimated."
        )
        out_distance = None
        out_inside = round(inside_sec, 1) if has_enabled_zones and inside_sec > 0 else None
        out_outside = round(outside_sec, 1) if has_enabled_zones and outside_sec > 0 else None
    else:
        has_partial = bool(
            skipped_gap_segments > 0
            or skipped_unreliable_segments > 0
            or skipped_jump_segments > 0
            or not has_enabled_zones
        )
        coverage_status = "PARTIAL" if has_partial else "GOOD"
        out_distance = round(distance_m, 1)
        out_inside = round(inside_sec, 1) if has_enabled_zones else None
        out_outside = round(outside_sec, 1) if has_enabled_zones else None

    if not has_enabled_zones:
        caveats.append(
            "No enabled safe zones are configured for this patient; inside/outside duration and visited saved places cannot be determined."
        )
    if skipped_gap_segments > 0:
        caveats.append(
            f"Excluded {skipped_gap_segments} telemetry gap(s) exceeding 5m ({_format_duration_short(telemetry_gap_sec)} unverified); straight-line jumps were not fabricated."
        )
    if skipped_unreliable_segments > 0 or degraded_or_invalid_points > 0:
        caveats.append(
            f"Excluded {degraded_or_invalid_points} low-accuracy (>25m) or degraded-signal reading(s) from distance and boundary time calculations."
        )
    if skipped_jump_segments > 0:
        caveats.append(
            f"Excluded {skipped_jump_segments} implausible GPS jump segment(s) (>45 m/s)."
        )

    coverage = DataCoverageSummary(
        total_points=total_points,
        valid_points=valid_points,
        degraded_or_invalid_points=degraded_or_invalid_points,
        valid_segments=valid_segments,
        skipped_gap_segments=skipped_gap_segments,
        skipped_unreliable_segments=skipped_unreliable_segments,
        skipped_jump_segments=skipped_jump_segments,
        safe_zone_configured=has_enabled_zones,
        coverage_status=coverage_status,
        observed_span_sec=round(observed_span_sec, 1),
        caveats=caveats,
    )

    return DailyMovementSummary(
        user_id=user_id,
        date=iso_date,
        timezone=canonical_tz,
        window_start_utc=utc_start,
        window_end_utc=utc_end,
        distance_travelled_m=out_distance,
        time_inside_safe_zones_sec=out_inside,
        time_outside_safe_zones_sec=out_outside,
        unverified_time_sec=round(unverified_sec, 1),
        frequently_visited_places=visited_list[:10],
        unusual_events=ev_summary,
        data_coverage=coverage,
    )
