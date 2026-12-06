"""
Per-Patient, Per-Zone Boundary Transition State Machine (Phase 2).

Manages geofence boundary states (INSIDE, EXIT_PENDING, BREACHED, REENTRY_PENDING, RESOLVED)
with configurable GPS accuracy filtering, debouncing, and hysteresis to prevent
false alarms caused by location jitter.

Integrates with AlertRecord lifecycle:
- Confirmed breach creates/updates one persistent AlertRecord.
- Continued movement across H3 cells updates the active alert location without alert duplication.
- Confirmed re-entry auto-resolves the active breach and notifies WebSocket clients.
- Multi-zone support (e.g. Home & Company) resolves transit breaches upon entering another safe zone.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
import math
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import async_session, SafeZoneRow, GeofenceStateRow, AlertRecordRow
from app.models import (
    AlertRecord,
    AlertStatus,
    BoundaryState,
    GeofenceEvaluationStatus,
    SafeZoneGeometryType,
)
from app.services.geospatial import location_to_h3_cell
from app.services.safe_zone_service import safe_zone_row_to_geometry
from app.websocket.risk_stream import push_alert_update
from ml.src.geofence import CircularSafeArea, PolygonSafeArea
from ml.src.profile import haversine_distance

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GeofenceBoundaryConfig:
    """Configurable thresholds for geofence debouncing and hysteresis."""

    exit_consecutive_readings: int = 2
    """Number of consecutive outside readings required to confirm a boundary exit."""

    reentry_consecutive_readings: int = 2
    """Number of consecutive inside readings required to confirm safe re-entry."""

    max_horizontal_accuracy_m: float = 25.0
    """GPS accuracy worse than this is considered degraded/insufficient evidence for state transitions."""

    hysteresis_buffer_m: float = 15.0
    """Tolerance buffer beyond boundary edge to avoid chatter around perimeter."""

    alert_tier: int = 3
    """Default alert tier for safe-zone breach alerts (Tier 3 = CRITICAL)."""


DEFAULT_GEOFENCE_CONFIG = GeofenceBoundaryConfig()


@dataclass
class GeofenceEvaluationResult:
    """Evaluation summary returned after processing a telemetry coordinate against safe zones."""

    status: GeofenceEvaluationStatus
    active_breaches: List[Dict[str, Any]] = field(default_factory=list)
    zone_states: List[Dict[str, Any]] = field(default_factory=list)
    alerts_triggered: List[AlertRecord] = field(default_factory=list)
    alerts_updated: List[AlertRecord] = field(default_factory=list)
    alerts_resolved: List[AlertRecord] = field(default_factory=list)
    message: str = ""
    pending_ws_alerts: List[Dict[str, Any]] = field(default_factory=list, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "active_breaches": self.active_breaches,
            "zone_states": self.zone_states,
            "alerts_triggered_count": len(self.alerts_triggered),
            "alerts_updated_count": len(self.alerts_updated),
            "alerts_resolved_count": len(self.alerts_resolved),
            "message": self.message,
        }


def _safe_zone_row_to_geometry(row: SafeZoneRow) -> Optional[CircularSafeArea | PolygonSafeArea]:
    """Convert a persisted SafeZoneRow into a validated ml.src.geofence boundary object."""
    return safe_zone_row_to_geometry(row)


def _segments_intersect(
    a1: Tuple[float, float],
    a2: Tuple[float, float],
    b1: Tuple[float, float],
    b2: Tuple[float, float],
) -> bool:
    """Return True if two planar lat/lng line segments intersect or touch."""
    def _orient(p: Tuple[float, float], q: Tuple[float, float], r: Tuple[float, float]) -> float:
        return (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])

    def _on_seg(p: Tuple[float, float], q: Tuple[float, float], r: Tuple[float, float]) -> bool:
        return (
            min(p[0], r[0]) - 1e-12 <= q[0] <= max(p[0], r[0]) + 1e-12
            and min(p[1], r[1]) - 1e-12 <= q[1] <= max(p[1], r[1]) + 1e-12
        )

    o1 = _orient(a1, a2, b1)
    o2 = _orient(a1, a2, b2)
    o3 = _orient(b1, b2, a1)
    o4 = _orient(b1, b2, a2)

    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    if abs(o1) <= 1e-12 and _on_seg(a1, b1, a2):
        return True
    if abs(o2) <= 1e-12 and _on_seg(a1, b2, a2):
        return True
    if abs(o3) <= 1e-12 and _on_seg(b1, a1, b2):
        return True
    if abs(o4) <= 1e-12 and _on_seg(b1, a2, b2):
        return True
    return False


def _zones_overlap(
    g1: CircularSafeArea | PolygonSafeArea,
    g2: CircularSafeArea | PolygonSafeArea,
) -> bool:
    """Return True if two safe-zone geometries physically intersect or contain one another."""
    if isinstance(g1, CircularSafeArea) and isinstance(g2, CircularSafeArea):
        center_dist = float(
            haversine_distance(
                g1.center_latitude,
                g1.center_longitude,
                g2.center_latitude,
                g2.center_longitude,
            )
        )
        return center_dist <= (g1.radius_m + g2.radius_m)

    if isinstance(g1, CircularSafeArea) and isinstance(g2, PolygonSafeArea):
        return g2.contains(g1.center_latitude, g1.center_longitude, buffer_m=g1.radius_m)

    if isinstance(g1, PolygonSafeArea) and isinstance(g2, CircularSafeArea):
        return g1.contains(g2.center_latitude, g2.center_longitude, buffer_m=g2.radius_m)

    if isinstance(g1, PolygonSafeArea) and isinstance(g2, PolygonSafeArea):
        if any(g2.contains(lat, lng) for lat, lng in g1.vertices):
            return True
        if any(g1.contains(lat, lng) for lat, lng in g2.vertices):
            return True
        n1, n2 = len(g1.vertices), len(g2.vertices)
        for i in range(n1):
            a1, a2 = g1.vertices[i], g1.vertices[(i + 1) % n1]
            for j in range(n2):
                b1, b2 = g2.vertices[j], g2.vertices[(j + 1) % n2]
                if _segments_intersect(a1, a2, b1, b2):
                    return True
    return False


def calculate_signed_distance_to_zone(
    zone_geom: CircularSafeArea | PolygonSafeArea,
    lat: float,
    lng: float,
) -> float:
    """
    Calculate signed distance to safe-zone boundary in meters:
    - Negative: point is INSIDE boundary.
    - Positive: point is OUTSIDE boundary.
    """
    if isinstance(zone_geom, CircularSafeArea):
        return float(zone_geom.distance_to_boundary_m(lat, lng))
    elif isinstance(zone_geom, PolygonSafeArea):
        is_inside = zone_geom.contains(lat, lng)
        d_edge = float(zone_geom.distance_to_boundary_m(lat, lng))
        return -d_edge if is_inside else d_edge
    return 0.0


@asynccontextmanager
async def _borrow_or_create_session(shared_session: Optional[AsyncSession]):
    if shared_session is not None:
        yield shared_session, False
    else:
        async with async_session() as own_session:
            yield own_session, True


async def _resolve_alert_if_pending(
    tx_session: AsyncSession,
    alert_id: Optional[str],
    timestamp: datetime,
    alerts_resolved: List[AlertRecord],
    pending_ws_alerts: List[Dict[str, Any]],
) -> None:
    """Auto-resolve a linked alert ONLY when still PENDING (preserving DISMISSED_SAFE)."""
    if not alert_id:
        return
    alert_res = await tx_session.execute(
        select(AlertRecordRow).where(AlertRecordRow.alert_id == alert_id)
    )
    alert_row = alert_res.scalar_one_or_none()
    if alert_row and alert_row.status == AlertStatus.PENDING.value:
        existing_ts = alert_row.timestamp
        if existing_ts is not None:
            if existing_ts.tzinfo is None:
                existing_ts = existing_ts.replace(tzinfo=timezone.utc)
            resolved_ts = timestamp if timestamp >= existing_ts else existing_ts
        else:
            resolved_ts = timestamp
        alert_row.status = AlertStatus.AUTO_RESOLVED.value
        alert_row.timestamp = resolved_ts
        resolved_rec = _db_row_to_alert_record(alert_row)
        alerts_resolved.append(resolved_rec)
        pending_ws_alerts.append(resolved_rec.model_dump(mode="json"))


async def reconcile_inactive_zone_states(
    tx_session: AsyncSession,
    user_id: str,
    enabled_zone_ids: set[str],
    timestamp: datetime,
    alerts_resolved: Optional[List[AlertRecord]] = None,
    pending_ws_alerts: Optional[List[Dict[str, Any]]] = None,
) -> bool:
    """Reset persisted GeofenceStateRows and auto-resolve PENDING alerts for disabled/deleted zones."""
    states = (
        await tx_session.execute(
            select(GeofenceStateRow).where(GeofenceStateRow.user_id == user_id)
        )
    ).scalars().all()
    resolved_list = alerts_resolved if alerts_resolved is not None else []
    ws_list = pending_ws_alerts if pending_ws_alerts is not None else []
    mutated = False
    for st in states:
        if st.zone_id in enabled_zone_ids:
            continue
        if st.active_alert_id:
            await _resolve_alert_if_pending(
                tx_session, st.active_alert_id, timestamp, resolved_list, ws_list
            )
            st.active_alert_id = None
            mutated = True
        if (
            st.state != BoundaryState.OUTSIDE.value
            or st.consecutive_outside != 0
            or st.consecutive_inside != 0
        ):
            st.state = BoundaryState.OUTSIDE.value
            st.consecutive_outside = 0
            st.consecutive_inside = 0
            st.updated_at = datetime.now(timezone.utc)
            mutated = True
    return mutated


async def _push_pending_ws_alerts_safe(
    user_id: str, pending_ws_alerts: List[Dict[str, Any]]
) -> None:
    """Deliver alert notifications best-effort so transport errors never corrupt persisted state."""
    for alert_payload in pending_ws_alerts:
        try:
            await push_alert_update(user_id, alert_payload)
        except Exception as ws_exc:
            logger.warning(f"Failed geofence alert WebSocket push for '{user_id}': {ws_exc}")


async def evaluate_patient_geofence_boundaries(
    user_id: str,
    lat: float,
    lng: float,
    accuracy_m: float,
    timestamp: datetime,
    is_signal_degraded: bool = False,
    config: GeofenceBoundaryConfig = DEFAULT_GEOFENCE_CONFIG,
    session: Optional[AsyncSession] = None,
    defer_ws: bool = False,
) -> GeofenceEvaluationResult:
    """
    Evaluate telemetry coordinates against all enabled safe zones for a patient.
    Updates boundary state machines, creates/updates breach alerts, and resolves breaches upon re-entry.
    """
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)

    # Validate GPS evidence and numeric coordinates before touching any state machine
    valid_coords = (
        isinstance(lat, (int, float))
        and isinstance(lng, (int, float))
        and isinstance(accuracy_m, (int, float))
        and math.isfinite(lat)
        and math.isfinite(lng)
        and -90.0 <= float(lat) <= 90.0
        and -180.0 <= float(lng) <= 180.0
        and math.isfinite(accuracy_m)
        and float(accuracy_m) >= 0.0
    )
    if is_signal_degraded or not valid_coords or float(accuracy_m) > config.max_horizontal_accuracy_m:
        acc_label = f"{float(accuracy_m):.1f}m" if valid_coords else "invalid"
        return GeofenceEvaluationResult(
            status=GeofenceEvaluationStatus.INSUFFICIENT_GPS,
            message=(
                f"GPS accuracy ({acc_label}) exceeds threshold ({config.max_horizontal_accuracy_m}m) "
                "or signal is degraded/invalid. Boundary state transitions held to prevent false alarms."
            ),
        )

    lat = float(lat)
    lng = float(lng)
    accuracy_m = float(accuracy_m)

    async def _evaluate_with_tx(tx_session: AsyncSession, owns_tx: bool) -> GeofenceEvaluationResult:
        result = await tx_session.execute(
            select(SafeZoneRow).where(
                SafeZoneRow.user_id == user_id,
                SafeZoneRow.is_enabled.is_(True),
            )
        )
        zone_rows = result.scalars().all()
        enabled_zone_ids = {z.zone_id for z in zone_rows}
        alerts_triggered: List[AlertRecord] = []
        alerts_updated: List[AlertRecord] = []
        alerts_resolved: List[AlertRecord] = []
        active_breaches: List[Dict[str, Any]] = []
        zone_states_summary: List[Dict[str, Any]] = []
        pending_ws_alerts: List[Dict[str, Any]] = []

        # Requirement 9: Report absence of configured zones explicitly (while resolving orphaned breaches)
        if not zone_rows:
            reconciled = await reconcile_inactive_zone_states(
                tx_session,
                user_id,
                set(),
                timestamp,
                alerts_resolved=alerts_resolved,
                pending_ws_alerts=pending_ws_alerts,
            )
            if reconciled:
                if owns_tx:
                    await tx_session.commit()
                else:
                    await tx_session.flush()
            if not defer_ws and session is None and pending_ws_alerts:
                await _push_pending_ws_alerts_safe(user_id, pending_ws_alerts)
                pending_ws_alerts.clear()
            return GeofenceEvaluationResult(
                status=GeofenceEvaluationStatus.NO_ZONES_CONFIGURED,
                alerts_resolved=alerts_resolved,
                message=f"No enabled safe zones configured for patient '{user_id}'.",
                pending_ws_alerts=pending_ws_alerts if (defer_ws or session is not None) else [],
            )

        grid_cell_id = location_to_h3_cell(lat, lng)

        # Map valid enabled zones and compute signed distances
        zone_evaluations: List[Tuple[SafeZoneRow, CircularSafeArea | PolygonSafeArea, float, bool]] = []
        any_zone_inside = False

        for z_row in zone_rows:
            geom = _safe_zone_row_to_geometry(z_row)
            if geom is None:
                continue
            signed_dist = calculate_signed_distance_to_zone(geom, lat, lng)
            is_inside = signed_dist <= 0.0
            if is_inside:
                any_zone_inside = True
            zone_evaluations.append((z_row, geom, signed_dist, is_inside))

        if not zone_evaluations:
            reconciled = await reconcile_inactive_zone_states(
                tx_session,
                user_id,
                set(),
                timestamp,
                alerts_resolved=alerts_resolved,
                pending_ws_alerts=pending_ws_alerts,
            )
            if reconciled:
                if owns_tx:
                    await tx_session.commit()
                else:
                    await tx_session.flush()
            if not defer_ws and session is None and pending_ws_alerts:
                await _push_pending_ws_alerts_safe(user_id, pending_ws_alerts)
                pending_ws_alerts.clear()
            return GeofenceEvaluationResult(
                status=GeofenceEvaluationStatus.NO_ZONES_CONFIGURED,
                alerts_resolved=alerts_resolved,
                message=f"No valid enabled safe zones configured for patient '{user_id}'.",
                pending_ws_alerts=pending_ws_alerts if (defer_ws or session is not None) else [],
            )

        effective_buffer = max(config.hysteresis_buffer_m, min(accuracy_m, 20.0))

        # Reconcile any state rows left over from disabled/deleted zones
        await reconcile_inactive_zone_states(
            tx_session,
            user_id,
            enabled_zone_ids,
            timestamp,
            alerts_resolved=alerts_resolved,
            pending_ws_alerts=pending_ws_alerts,
        )

        # Pass 1: Load/initialize per-zone states, enforce timestamp ordering, and apply primary transitions
        loaded_entries: List[Dict[str, Any]] = []
        for z_row, geom, signed_dist, is_inside in zone_evaluations:
            state_res = await tx_session.execute(
                select(GeofenceStateRow).where(
                    GeofenceStateRow.user_id == user_id,
                    GeofenceStateRow.zone_id == z_row.zone_id,
                )
            )
            state_row = state_res.scalar_one_or_none()
            is_new_state = state_row is None
            if state_row is None:
                initial_state = BoundaryState.INSIDE if is_inside else BoundaryState.OUTSIDE
                state_row = GeofenceStateRow(
                    user_id=user_id,
                    zone_id=z_row.zone_id,
                    state=initial_state.value,
                    consecutive_outside=0,
                    consecutive_inside=0,
                    last_distance_m=round(signed_dist, 1),
                    last_evaluated_at=timestamp,
                    active_alert_id=None,
                    updated_at=datetime.now(timezone.utc),
                )
                tx_session.add(state_row)
                await tx_session.flush()

            last_eval = state_row.last_evaluated_at
            if last_eval is not None and last_eval.tzinfo is None:
                last_eval = last_eval.replace(tzinfo=timezone.utc)

            if not is_new_state and last_eval is not None and timestamp <= last_eval:
                held_dist = state_row.last_distance_m if state_row.last_distance_m is not None else round(signed_dist, 1)
                loaded_entries.append({
                    "z_row": z_row,
                    "geom": geom,
                    "state_row": state_row,
                    "signed_dist": held_dist,
                    "is_inside": is_inside,
                    "held": True,
                })
                continue

            curr_state = BoundaryState(state_row.state)

            if is_inside:
                state_row.consecutive_inside += 1
                state_row.consecutive_outside = 0

                if curr_state in (BoundaryState.BREACHED, BoundaryState.REENTRY_PENDING):
                    if state_row.consecutive_inside >= config.reentry_consecutive_readings:
                        await _resolve_alert_if_pending(
                            tx_session,
                            state_row.active_alert_id,
                            timestamp,
                            alerts_resolved,
                            pending_ws_alerts,
                        )
                        state_row.active_alert_id = None
                        state_row.state = BoundaryState.INSIDE.value
                    else:
                        state_row.state = BoundaryState.REENTRY_PENDING.value
                else:
                    state_row.state = BoundaryState.INSIDE.value
            elif any_zone_inside:
                # Patient is safely inside another enabled zone (overlapping exit or transit arrival):
                # keep non-occupied zones calmly OUTSIDE and resolve any active departure alert.
                state_row.consecutive_outside = 0
                state_row.consecutive_inside = 0
                if state_row.active_alert_id:
                    await _resolve_alert_if_pending(
                        tx_session,
                        state_row.active_alert_id,
                        timestamp,
                        alerts_resolved,
                        pending_ws_alerts,
                    )
                    state_row.active_alert_id = None
                state_row.state = BoundaryState.OUTSIDE.value
            else:
                state_row.consecutive_outside += 1
                state_row.consecutive_inside = 0

                if curr_state == BoundaryState.INSIDE:
                    state_row.state = BoundaryState.EXIT_PENDING.value
                    if (
                        config.exit_consecutive_readings <= 1
                        and signed_dist > effective_buffer
                    ):
                        state_row.state = BoundaryState.BREACHED.value
                elif curr_state == BoundaryState.EXIT_PENDING:
                    if (
                        state_row.consecutive_outside >= config.exit_consecutive_readings
                        and signed_dist > effective_buffer
                    ):
                        state_row.state = BoundaryState.BREACHED.value
                elif curr_state == BoundaryState.REENTRY_PENDING:
                    state_row.state = BoundaryState.BREACHED.value

            loaded_entries.append({
                "z_row": z_row,
                "geom": geom,
                "state_row": state_row,
                "signed_dist": signed_dist,
                "is_inside": is_inside,
                "held": False,
            })

        # Pass 2: If patient is outside ALL enabled zones and NO zone is already tracking a
        # departure/breach (e.g. monitoring started outside, new zone created while outside, or
        # the previously occupied zone was disabled/deleted), track departure via closest zone.
        if not any_zone_inside:
            has_active_tracking = any(
                entry["state_row"].state
                in (
                    BoundaryState.INSIDE.value,
                    BoundaryState.EXIT_PENDING.value,
                    BoundaryState.BREACHED.value,
                    BoundaryState.REENTRY_PENDING.value,
                )
                for entry in loaded_entries
            )
            outside_candidates = [
                entry
                for entry in loaded_entries
                if not entry["held"] and entry["state_row"].state == BoundaryState.OUTSIDE.value
            ]
            if not has_active_tracking and outside_candidates:
                nearest = min(outside_candidates, key=lambda e: e["signed_dist"])
                st = nearest["state_row"]
                st.state = BoundaryState.EXIT_PENDING.value
                if (
                    st.consecutive_outside >= config.exit_consecutive_readings
                    and nearest["signed_dist"] > effective_buffer
                ):
                    st.state = BoundaryState.BREACHED.value

        # Pass 3: Persist breach alerts (deduplicating overlapping simultaneous exits across zones & H3 cells)
        handled_alert_ids_this_tick: set[str] = set()
        active_breach_alerts: List[Tuple[CircularSafeArea | PolygonSafeArea, AlertRecordRow]] = []

        # Process existing-alert breached zones first so newly breaching overlapping zones can link to them,
        # then process newly breaching zones ordered from nearest boundary edge outward.
        breached_non_held = [
            entry
            for entry in loaded_entries
            if not entry["held"] and entry["state_row"].state == BoundaryState.BREACHED.value
        ]
        breached_non_held.sort(
            key=lambda e: (
                0 if e["state_row"].active_alert_id else 1,
                float(e["signed_dist"]),
                str(e["z_row"].zone_id),
            )
        )

        for entry in breached_non_held:
            z_row = entry["z_row"]
            geom = entry["geom"]
            state_row = entry["state_row"]
            signed_dist = entry["signed_dist"]

            existing_alert = None
            if state_row.active_alert_id:
                alert_res = await tx_session.execute(
                    select(AlertRecordRow).where(
                        AlertRecordRow.alert_id == state_row.active_alert_id
                    )
                )
                existing_alert = alert_res.scalar_one_or_none()
                if existing_alert is None or (
                    existing_alert.status == AlertStatus.AUTO_RESOLVED.value
                    and existing_alert.zone_id != z_row.zone_id
                    and existing_alert.zone_id not in enabled_zone_ids
                ):
                    state_row.active_alert_id = None
                    existing_alert = None

            if not state_row.active_alert_id:
                shared_alert = next(
                    (other_alert for other_geom, other_alert in active_breach_alerts if _zones_overlap(geom, other_geom)),
                    None,
                )
                if shared_alert is not None:
                    state_row.active_alert_id = shared_alert.alert_id
                else:
                    new_alert_id = uuid4().hex
                    new_alert_row = AlertRecordRow(
                        alert_id=new_alert_id,
                        user_id=user_id,
                        grid_cell_id=grid_cell_id,
                        timestamp=timestamp,
                        alert_tier=config.alert_tier,
                        status=AlertStatus.PENDING.value,
                        zone_id=z_row.zone_id,
                    )
                    tx_session.add(new_alert_row)
                    state_row.active_alert_id = new_alert_id
                    await tx_session.flush()

                    created_rec = _db_row_to_alert_record(new_alert_row)
                    alerts_triggered.append(created_rec)
                    pending_ws_alerts.append(created_rec.model_dump(mode="json"))
                    handled_alert_ids_this_tick.add(new_alert_id)
                    active_breach_alerts.append((geom, new_alert_row))
            else:
                assert existing_alert is not None
                active_breach_alerts.append((geom, existing_alert))
                if (
                    existing_alert.status in (
                        AlertStatus.PENDING.value,
                        AlertStatus.ACKNOWLEDGED.value,
                        AlertStatus.ESCALATED.value,
                    )
                    and existing_alert.alert_id not in handled_alert_ids_this_tick
                ):
                    # Breach continues: update existing alert location (deduplication across H3 cells)
                    existing_alert.grid_cell_id = grid_cell_id
                    existing_alert.timestamp = timestamp
                    await tx_session.flush()
                    updated_rec = _db_row_to_alert_record(existing_alert)
                    alerts_updated.append(updated_rec)
                    pending_ws_alerts.append(updated_rec.model_dump(mode="json"))
                    handled_alert_ids_this_tick.add(existing_alert.alert_id)

        for entry in loaded_entries:
            z_row = entry["z_row"]
            state_row = entry["state_row"]
            signed_dist = entry["signed_dist"]
            if entry["held"]:
                if state_row.state == BoundaryState.BREACHED.value:
                    active_breaches.append({
                        "zone_id": z_row.zone_id,
                        "name": z_row.name,
                        "distance_m": signed_dist,
                    })
                zone_states_summary.append({
                    "zone_id": z_row.zone_id,
                    "name": z_row.name,
                    "state": state_row.state,
                    "distance_m": signed_dist,
                    "consecutive_outside": state_row.consecutive_outside,
                    "consecutive_inside": state_row.consecutive_inside,
                    "active_alert_id": state_row.active_alert_id,
                })
                continue

            if state_row.state == BoundaryState.BREACHED.value:
                active_breaches.append({
                    "zone_id": z_row.zone_id,
                    "name": z_row.name,
                    "distance_m": round(signed_dist, 1),
                })

            state_row.last_distance_m = round(signed_dist, 1)
            state_row.last_evaluated_at = timestamp
            state_row.updated_at = datetime.now(timezone.utc)

            zone_states_summary.append({
                "zone_id": z_row.zone_id,
                "name": z_row.name,
                "state": state_row.state,
                "distance_m": round(signed_dist, 1),
                "consecutive_outside": state_row.consecutive_outside,
                "consecutive_inside": state_row.consecutive_inside,
                "active_alert_id": state_row.active_alert_id,
            })

        if owns_tx:
            await tx_session.commit()
        else:
            await tx_session.flush()

        if not defer_ws and session is None and pending_ws_alerts:
            await _push_pending_ws_alerts_safe(user_id, pending_ws_alerts)
            pending_ws_alerts.clear()

        overall_status = (
            GeofenceEvaluationStatus.BREACH_ACTIVE
            if active_breaches
            else GeofenceEvaluationStatus.NORMAL
        )
        msg = (
            f"Active boundary breach in {len(active_breaches)} zone(s)."
            if active_breaches
            else "All configured safe zones within normal operating boundaries."
        )
        return GeofenceEvaluationResult(
            status=overall_status,
            active_breaches=active_breaches,
            zone_states=zone_states_summary,
            alerts_triggered=alerts_triggered,
            alerts_updated=alerts_updated,
            alerts_resolved=alerts_resolved,
            message=msg,
            pending_ws_alerts=pending_ws_alerts if (defer_ws or session is not None) else [],
        )

    try:
        async with _borrow_or_create_session(session) as (tx_session, owns_tx):
            return await _evaluate_with_tx(tx_session, owns_tx)
    except Exception as e:
        if "no such table" in str(e).lower() and session is None:
            from app.db import init_db
            await init_db()
            async with async_session() as retry_session:
                return await _evaluate_with_tx(retry_session, True)
        raise


def _db_row_to_alert_record(row: AlertRecordRow) -> AlertRecord:
    """Helper converting AlertRecordRow to Pydantic AlertRecord."""
    ts = row.timestamp
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    ack_at = getattr(row, "acknowledged_at", None)
    if ack_at is not None and ack_at.tzinfo is None:
        ack_at = ack_at.replace(tzinfo=timezone.utc)
    esc_at = getattr(row, "escalated_at", None)
    if esc_at is not None and esc_at.tzinfo is None:
        esc_at = esc_at.replace(tzinfo=timezone.utc)
    return AlertRecord(
        alert_id=row.alert_id,
        user_id=row.user_id,
        grid_cell_id=row.grid_cell_id,
        timestamp=ts,
        alert_tier=row.alert_tier,
        status=AlertStatus(row.status),
        zone_id=getattr(row, "zone_id", None),
        dismissal=None,
        acknowledged_at=ack_at,
        acknowledged_by=getattr(row, "acknowledged_by", None),
        escalated_at=esc_at,
        escalated_by=getattr(row, "escalated_by", None),
    )
