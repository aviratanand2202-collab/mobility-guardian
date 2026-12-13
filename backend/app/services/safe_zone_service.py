"""
Authoritative Safe-Zone Resolution Service.

Provides a single source-of-truth reader over persisted SafeZoneRow records in
SQLite so Geofence evaluation, ML shadow geospatial context, Behavioral
escalation, and Trusted Companion endpoints observe identical safe-zone state.

Precedence contract:
1. If SQLite `safe_zones` contains any rows for `user_id`, DB state is strictly
   authoritative:
   - `"DB_ACTIVE"`: >=1 enabled row with valid geometry -> SafeAreaBoundary(zones=[...])
   - `"DB_DISABLED"`: >=1 rows in DB, all `is_enabled=False` -> empty SafeAreaBoundary(zones=[])
     (prevents stale fallback to in-memory or legacy JSON profile boundaries)
   - `"DB_INVALID"`: >=1 enabled rows, none with valid geometry -> empty SafeAreaBoundary(zones=[])
   - `"DB_REMOVED"`: DB-managed safe zones were all permanently deleted -> empty SafeAreaBoundary(zones=[])
2. If SQLite `safe_zones` contains 0 rows for `user_id` (`source == "NONE"`),
   `boundary` is `None`, allowing ML/Companion callers to fall back to
   legacy `ml/models/profiles/{user_id}.json` or explicit in-memory test overrides.
3. On unexpected DB read errors (`source == "DB_ERROR"`), callers receive an
   empty `SafeAreaBoundary(zones=[])` + error metadata (never `INSIDE_SAFE_AREA`
   and never a stale fallback).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import sys
from typing import Any, Optional, Union

from sqlalchemy import select

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.db import ConsentRecordRow, SafeZoneRow, async_session, init_db
from app.models import SafeZoneGeometryType
from ml.src.geofence import CircularSafeArea, PolygonSafeArea, SafeAreaBoundary

logger = logging.getLogger(__name__)

ZoneGeometry = Union[CircularSafeArea, PolygonSafeArea]


@dataclass(frozen=True)
class ResolvedSafeZones:
    source: str  # "DB_ACTIVE" | "DB_DISABLED" | "DB_INVALID" | "NONE" | "DB_ERROR"
    boundary: Optional[SafeAreaBoundary]
    valid_zones: list[ZoneGeometry] = field(default_factory=list)
    invalid_count: int = 0
    error: Optional[str] = None


def safe_zone_row_to_geometry(row: SafeZoneRow) -> Optional[ZoneGeometry]:
    """Convert a SafeZoneRow into a validated CircularSafeArea or PolygonSafeArea."""
    try:
        if row.geometry_type == SafeZoneGeometryType.CIRCLE.value:
            if row.center_lat is None or row.center_lng is None or row.radius_m is None:
                logger.warning(
                    f"SafeZoneRow '{row.zone_id}' missing required circular coordinates or radius_m."
                )
                return None
            return CircularSafeArea(
                name=row.name,
                center_latitude=float(row.center_lat),
                center_longitude=float(row.center_lng),
                radius_m=float(row.radius_m),
                safe_area_id=row.zone_id,
            )
        if row.geometry_type == SafeZoneGeometryType.POLYGON.value:
            if not row.polygon_vertices_json:
                logger.warning(
                    f"SafeZoneRow '{row.zone_id}' missing polygon_vertices_json."
                )
                return None
            verts = json.loads(row.polygon_vertices_json)
            tuples = [(float(v[0]), float(v[1])) for v in verts]
            return PolygonSafeArea(
                name=row.name,
                vertices=tuples,
                safe_area_id=row.zone_id,
            )
        logger.warning(
            f"SafeZoneRow '{row.zone_id}' has unsupported geometry_type={row.geometry_type!r}."
        )
    except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError) as exc:
        logger.warning(
            f"Ignoring invalid SafeZoneRow '{getattr(row, 'zone_id', '?')}' geometry: {exc}"
        )
    return None


async def resolve_db_safe_zones(user_id: str) -> ResolvedSafeZones:
    """Load and validate caregiver-configured SafeZoneRow records for `user_id`."""
    try:
        async with async_session() as session:
            rows = (
                await session.execute(
                    select(SafeZoneRow).where(SafeZoneRow.user_id == user_id)
                )
            ).scalars().all()
            safe_zones_managed = (
                await session.execute(
                    select(ConsentRecordRow.safe_zones_managed).where(
                        ConsentRecordRow.user_id == user_id
                    )
                )
            ).scalar_one_or_none()
    except Exception as exc:
        if "no such table" in str(exc).lower():
            try:
                await init_db()
                async with async_session() as session:
                    rows = (
                        await session.execute(
                            select(SafeZoneRow).where(SafeZoneRow.user_id == user_id)
                        )
                    ).scalars().all()
                    safe_zones_managed = (
                        await session.execute(
                            select(ConsentRecordRow.safe_zones_managed).where(
                                ConsentRecordRow.user_id == user_id
                            )
                        )
                    ).scalar_one_or_none()
            except Exception as retry_exc:
                logger.warning(
                    f"Safe-zone DB read failed for user '{user_id}' after init_db: {retry_exc}"
                )
                return ResolvedSafeZones(
                    source="DB_ERROR",
                    boundary=SafeAreaBoundary(zones=[]),
                    error=str(retry_exc),
                )
        else:
            logger.warning(f"Safe-zone DB read failed for user '{user_id}': {exc}")
            return ResolvedSafeZones(
                source="DB_ERROR",
                boundary=SafeAreaBoundary(zones=[]),
                error=str(exc),
            )

    if not rows:
        if safe_zones_managed:
            return ResolvedSafeZones(
                source="DB_REMOVED",
                boundary=SafeAreaBoundary(zones=[]),
            )
        return ResolvedSafeZones(source="NONE", boundary=None)

    enabled_rows = [r for r in rows if bool(r.is_enabled)]
    if not enabled_rows:
        return ResolvedSafeZones(source="DB_DISABLED", boundary=SafeAreaBoundary(zones=[]))

    valid_zones: list[ZoneGeometry] = []
    invalid_count = 0
    for row in enabled_rows:
        geom = safe_zone_row_to_geometry(row)
        if geom is None:
            invalid_count += 1
        else:
            valid_zones.append(geom)

    if not valid_zones:
        return ResolvedSafeZones(
            source="DB_INVALID",
            boundary=SafeAreaBoundary(zones=[]),
            invalid_count=invalid_count,
            error="All enabled safe zones for this patient contain invalid geometry.",
        )

    return ResolvedSafeZones(
        source="DB_ACTIVE",
        boundary=SafeAreaBoundary(zones=valid_zones),
        valid_zones=valid_zones,
        invalid_count=invalid_count,
    )


def boundary_to_companion_info(boundary: SafeAreaBoundary) -> dict[str, Any]:
    """Build backward-compatible companion `safe_zone` summary dict for one or more zones."""
    zone = boundary.zones[0]
    if isinstance(zone, CircularSafeArea):
        info: dict[str, Any] = {
            "configured": True,
            "name": zone.name,
            "type": "circle",
            "center": [zone.center_latitude, zone.center_longitude],
            "radius_m": zone.radius_m,
        }
    elif isinstance(zone, PolygonSafeArea):
        info = {
            "configured": True,
            "name": zone.name,
            "type": "polygon",
            "vertices": [[lat, lon] for lat, lon in zone.vertices],
        }
    else:
        info = {
            "configured": True,
            "name": getattr(zone, "name", "Configured Safe Zone"),
            "type": "custom",
        }
    info["zone_count"] = len(boundary.zones)
    info["zones"] = [z.to_dict() for z in boundary.zones]
    return info
