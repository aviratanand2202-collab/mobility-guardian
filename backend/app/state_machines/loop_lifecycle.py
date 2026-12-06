"""Persistent Trajectory Looping Alert Lifecycle & Session State Machine (Phase 3).

Manages the lifecycle of persistent looping alerts:
1. Session Tracking: Tracks active looping events per patient to prevent alert duplication.
2. Cross-Cell Deduplication: Continued movement across H3 cells while looping updates
   the active alert's location and timestamp rather than generating new alerts.
3. Physiological Escalation: If physiological arousal (elevated resting heart rate) occurs
   during an ongoing loop, the active alert tier is escalated from Tier 2 (SUSPICIOUS)
   to Tier 3 (CRITICAL).
4. Auto-Resolution: When looping ceases (consecutive non-looping observations, return to a safe zone,
   or progressive linear transit), the active alert is auto-resolved cleanly and connected
   clients are notified over WebSockets.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from typing import Any, Dict, Optional
from uuid import uuid4

from sqlalchemy import select, update
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import async_session, init_db, AlertRecordRow, LoopStateRow
from app.models import AlertRecord, AlertStatus
from app.services.geospatial import location_to_h3_cell
from app.websocket.risk_stream import push_alert_update

logger = logging.getLogger(__name__)


def _normalize_utc(value: Optional[datetime]) -> Optional[datetime]:
    """Normalize naive or offset datetimes consistently to UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _alert_row_to_record(
    row: AlertRecordRow,
    *,
    status_override: Optional[AlertStatus] = None,
) -> AlertRecord:
    return AlertRecord(
        alert_id=row.alert_id,
        user_id=row.user_id,
        grid_cell_id=row.grid_cell_id,
        timestamp=_normalize_utc(row.timestamp) or row.timestamp,
        alert_tier=row.alert_tier,
        status=status_override or AlertStatus(row.status),
        zone_id=getattr(row, "zone_id", None),
        acknowledged_at=_normalize_utc(getattr(row, "acknowledged_at", None)),
        acknowledged_by=getattr(row, "acknowledged_by", None),
        escalated_at=_normalize_utc(getattr(row, "escalated_at", None)),
        escalated_by=getattr(row, "escalated_by", None),
    )


@dataclass
class LoopLifecycleResult:
    """Outcome of evaluating trajectory loop evidence against active alert sessions."""

    is_looping: bool
    active_alert_id: Optional[str]
    action: str  # "NONE", "ALERT_TRIGGERED", "ALERT_UPDATED", "ALERT_RESOLVED"
    alert_tier: Optional[int]
    consecutive_non_looping: int
    message: str
    pending_ws_alert: Optional[Dict[str, Any]] = field(default=None, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_looping": self.is_looping,
            "active_alert_id": self.active_alert_id,
            "action": self.action,
            "alert_tier": self.alert_tier,
            "consecutive_non_looping": self.consecutive_non_looping,
            "message": self.message,
        }


@asynccontextmanager
async def _borrow_or_create_loop_session(shared_session: Optional[AsyncSession]):
    if shared_session is not None:
        yield shared_session, False
    else:
        async with async_session() as own_session:
            yield own_session, True


async def evaluate_loop_alert_lifecycle(
    user_id: str,
    lat: float,
    lng: float,
    timestamp: datetime,
    loop_evidence: Optional[Dict[str, Any]] = None,
    hr_evidence: Optional[Dict[str, Any]] = None,
    is_inside_safe_zone: bool = False,
    session: Optional[AsyncSession] = None,
    defer_ws: bool = False,
) -> LoopLifecycleResult:
    """Evaluate trajectory loop evidence and manage persistent AlertRecord lifecycle."""
    try:
        return await _evaluate_loop_lifecycle_inner(
            user_id=user_id,
            lat=lat,
            lng=lng,
            timestamp=timestamp,
            loop_evidence=loop_evidence,
            hr_evidence=hr_evidence,
            is_inside_safe_zone=is_inside_safe_zone,
            session=session,
            defer_ws=defer_ws,
        )
    except Exception as exc:
        if "no such table" in str(exc).lower() and session is None:
            logger.info("Database table missing; initializing tables and retrying.")
            await init_db()
            return await _evaluate_loop_lifecycle_inner(
                user_id=user_id,
                lat=lat,
                lng=lng,
                timestamp=timestamp,
                loop_evidence=loop_evidence,
                hr_evidence=hr_evidence,
                is_inside_safe_zone=is_inside_safe_zone,
                session=session,
                defer_ws=defer_ws,
            )
        raise


async def _evaluate_loop_lifecycle_inner(
    user_id: str,
    lat: float,
    lng: float,
    timestamp: datetime,
    loop_evidence: Optional[Dict[str, Any]] = None,
    hr_evidence: Optional[Dict[str, Any]] = None,
    is_inside_safe_zone: bool = False,
    session: Optional[AsyncSession] = None,
    defer_ws: bool = False,
) -> LoopLifecycleResult:
    event_ts = _normalize_utc(timestamp) or datetime.now(timezone.utc)
    grid_cell_id = location_to_h3_cell(lat, lng)

    is_looping = bool(loop_evidence and loop_evidence.get("is_looping"))
    is_corroborated = bool(hr_evidence and hr_evidence.get("is_corroborating_risk"))
    target_tier = 3 if is_corroborated else 2
    loop_pattern = loop_evidence.get("pattern", "NONE") if loop_evidence else "NONE"

    max_cas_attempts = 1 if session is not None else 5
    for attempt in range(max_cas_attempts):
        # 1. Read snapshot (and ensure row exists only if missing) in a separate session
        #    when unshared so no SQLite write lock is held before the atomic CAS write transaction.
        async with _borrow_or_create_loop_session(session) as (read_session, owns_read):
            res = await read_session.execute(
                select(LoopStateRow).where(LoopStateRow.user_id == user_id)
            )
            state_row = res.scalar_one_or_none()
            if state_row is None:
                await read_session.execute(
                    sqlite_insert(LoopStateRow)
                    .values(
                        user_id=user_id,
                        is_looping=False,
                        active_alert_id=None,
                        consecutive_non_looping=0,
                        last_pattern=loop_pattern,
                        alert_tier=target_tier,
                        last_evaluated_at=None,
                        updated_at=datetime.now(timezone.utc),
                    )
                    .on_conflict_do_nothing(index_elements=[LoopStateRow.user_id])
                )
                if owns_read:
                    await read_session.commit()
                else:
                    await read_session.flush()
                res = await read_session.execute(
                    select(LoopStateRow)
                    .where(LoopStateRow.user_id == user_id)
                    .execution_options(populate_existing=True)
                )
                state_row = res.scalar_one()

            expected_watermark = state_row.last_evaluated_at
            last_eval_utc = _normalize_utc(expected_watermark)
            cur_is_looping = bool(state_row.is_looping)
            cur_active_alert_id = state_row.active_alert_id
            cur_consec_non_looping = state_row.consecutive_non_looping
            cur_alert_tier = state_row.alert_tier

            # Reject duplicate and out-of-order events without mutating state or alerts
            if last_eval_utc is not None and event_ts <= last_eval_utc:
                return LoopLifecycleResult(
                    is_looping=cur_is_looping,
                    active_alert_id=cur_active_alert_id,
                    action="NONE",
                    alert_tier=cur_alert_tier if cur_is_looping else None,
                    consecutive_non_looping=cur_consec_non_looping,
                    message="Duplicate or out-of-order telemetry timestamp ignored; loop state held.",
                )

            existing_alert_id: Optional[str] = None
            existing_alert_status: Optional[str] = None
            existing_alert_tier: Optional[int] = None
            existing_alert_zone_id: Optional[str] = None
            if cur_active_alert_id:
                alert_res = await read_session.execute(
                    select(AlertRecordRow).where(
                        AlertRecordRow.alert_id == cur_active_alert_id
                    )
                )
                existing_alert = alert_res.scalar_one_or_none()
                if existing_alert is not None:
                    existing_alert_id = existing_alert.alert_id
                    existing_alert_status = existing_alert.status
                    existing_alert_tier = existing_alert.alert_tier
                    existing_alert_zone_id = getattr(existing_alert, "zone_id", None)

        action = "NONE"
        message = "No active looping condition."
        new_is_looping = cur_is_looping
        new_active_alert_id = cur_active_alert_id
        new_consec_non_looping = cur_consec_non_looping
        new_alert_tier = cur_alert_tier
        alert_op: Optional[tuple[Any, ...]] = None

        # 2. Case: Confirmed persistent looping
        if is_looping:
            new_is_looping = True
            new_consec_non_looping = 0

            if is_inside_safe_zone:
                if existing_alert_id and existing_alert_status == AlertStatus.PENDING.value:
                    alert_op = ("resolve", existing_alert_id)
                new_active_alert_id = None
                action = "LOOP_SUPPRESSED"
                message = "Repetitive looping detected but suppressed inside designated safe zone."
            elif existing_alert_id and existing_alert_status in (
                AlertStatus.PENDING.value,
                AlertStatus.ACKNOWLEDGED.value,
                AlertStatus.ESCALATED.value,
            ):
                assert existing_alert_tier is not None
                escalated_tier = max(existing_alert_tier, target_tier)
                new_alert_tier = escalated_tier
                new_active_alert_id = existing_alert_id
                alert_op = (
                    "update",
                    existing_alert_id,
                    grid_cell_id,
                    event_ts,
                    escalated_tier,
                    existing_alert_zone_id or "loop_detection",
                )
                action = "ALERT_UPDATED"
                message = f"Persistent looping alert updated across grid cell {grid_cell_id}."
            elif existing_alert_id and existing_alert_status == AlertStatus.DISMISSED_SAFE.value:
                # Preserve caregiver dismissal for the duration of the uninterrupted loop episode
                new_active_alert_id = existing_alert_id
                action = "NONE"
                message = "Loop alert dismissed for active episode; suppressing duplicate alert until episode resolves."
            else:
                new_alert_id = uuid4().hex
                new_active_alert_id = new_alert_id
                new_alert_tier = target_tier
                alert_op = (
                    "create",
                    new_alert_id,
                    grid_cell_id,
                    event_ts,
                    target_tier,
                )
                action = "ALERT_TRIGGERED"
                message = (
                    f"Persistent looping alert triggered (Tier {target_tier})."
                    if not cur_active_alert_id
                    else f"New persistent looping alert triggered (Tier {target_tier})."
                )

        # 3. Case: Movement is NOT looping
        else:
            if cur_active_alert_id:
                next_non_looping = cur_consec_non_looping + 1
                should_resolve = (
                    is_inside_safe_zone
                    or loop_pattern == "PROGRESSIVE_TRANSIT"
                    or next_non_looping >= 2
                )
                if should_resolve:
                    if existing_alert_id and existing_alert_status == AlertStatus.PENDING.value:
                        alert_op = ("resolve", existing_alert_id)
                        action = "ALERT_RESOLVED"
                        message = "Persistent looping condition resolved (safe zone entered or transit resumed)."
                    else:
                        action = "NONE"
                        message = "Looping episode closed."
                    new_is_looping = False
                    new_consec_non_looping = 0
                    new_active_alert_id = None
                else:
                    new_consec_non_looping = next_non_looping
                    message = f"Loop resolution pending ({next_non_looping}/2 non-looping readings)."
            else:
                new_is_looping = False
                new_consec_non_looping = 0

        # 4. Write session: start directly with compare-and-set UPDATE on LoopStateRow
        ws_record: Optional[AlertRecord] = None
        async with _borrow_or_create_loop_session(session) as (write_session, owns_write):
            watermark_cond = (
                LoopStateRow.last_evaluated_at.is_(None)
                if expected_watermark is None
                else (LoopStateRow.last_evaluated_at == expected_watermark)
            )
            cas_res = await write_session.execute(
                update(LoopStateRow)
                .where(LoopStateRow.user_id == user_id, watermark_cond)
                .values(
                    is_looping=new_is_looping,
                    active_alert_id=new_active_alert_id,
                    consecutive_non_looping=new_consec_non_looping,
                    last_pattern=loop_pattern,
                    alert_tier=new_alert_tier,
                    last_evaluated_at=event_ts,
                    updated_at=datetime.now(timezone.utc),
                )
            )
            if cas_res.rowcount == 0:
                if owns_write:
                    await write_session.rollback()
                if attempt + 1 < max_cas_attempts:
                    continue
                raise RuntimeError(
                    f"Concurrent loop state contention persisted for user '{user_id}' after {max_cas_attempts} attempts."
                )

            # 5. Holding SQLite write lock after CAS win: apply AlertRecordRow mutation
            if alert_op is not None:
                op_kind = alert_op[0]
                if op_kind == "create":
                    _, new_aid, cell_id, op_ts, tier_val = alert_op
                    new_alert_row = AlertRecordRow(
                        alert_id=new_aid,
                        user_id=user_id,
                        grid_cell_id=cell_id,
                        timestamp=op_ts,
                        alert_tier=tier_val,
                        status=AlertStatus.PENDING.value,
                        zone_id="loop_detection",
                    )
                    write_session.add(new_alert_row)
                    ws_record = _alert_row_to_record(new_alert_row)
                elif op_kind == "update":
                    _, aid, cell_id, op_ts, tier_val, zid = alert_op
                    upd_res = await write_session.execute(
                        update(AlertRecordRow)
                        .where(
                            AlertRecordRow.alert_id == aid,
                            AlertRecordRow.status.in_([
                                AlertStatus.PENDING.value,
                                AlertStatus.ACKNOWLEDGED.value,
                                AlertStatus.ESCALATED.value,
                            ]),
                        )
                        .values(
                            grid_cell_id=cell_id,
                            timestamp=op_ts,
                            alert_tier=tier_val,
                            zone_id=zid,
                        )
                    )
                    if upd_res.rowcount == 1:
                        updated_row = (
                            await write_session.execute(
                                select(AlertRecordRow)
                                .where(AlertRecordRow.alert_id == aid)
                                .execution_options(populate_existing=True)
                            )
                        ).scalar_one()
                        ws_record = _alert_row_to_record(updated_row)
                    else:
                        action = "NONE"
                        message = "Loop alert dismissed concurrently; update suppressed."
                elif op_kind == "resolve":
                    _, aid = alert_op
                    res_upd = await write_session.execute(
                        update(AlertRecordRow)
                        .where(
                            AlertRecordRow.alert_id == aid,
                            AlertRecordRow.status.in_([
                                AlertStatus.PENDING.value,
                                AlertStatus.ACKNOWLEDGED.value,
                                AlertStatus.ESCALATED.value,
                            ]),
                        )
                        .values(
                            status=AlertStatus.AUTO_RESOLVED.value,
                            timestamp=event_ts,
                        )
                    )
                    if res_upd.rowcount == 1:
                        resolved_row = (
                            await write_session.execute(
                                select(AlertRecordRow)
                                .where(AlertRecordRow.alert_id == aid)
                                .execution_options(populate_existing=True)
                            )
                        ).scalar_one()
                        ws_record = _alert_row_to_record(
                            resolved_row,
                            status_override=AlertStatus.AUTO_RESOLVED,
                        )
                    elif action == "ALERT_RESOLVED":
                        action = "NONE"
                        message = "Loop alert already closed externally."

            if owns_write:
                await write_session.commit()
            else:
                await write_session.flush()

        ws_payload = ws_record.model_dump(mode="json") if ws_record is not None else None
        if ws_payload is not None and not defer_ws and session is None:
            await push_alert_update(user_id, ws_payload)

        return LoopLifecycleResult(
            is_looping=new_is_looping,
            active_alert_id=new_active_alert_id,
            action=action,
            alert_tier=new_alert_tier if is_looping else None,
            consecutive_non_looping=new_consec_non_looping,
            message=message,
            pending_ws_alert=ws_payload if (defer_ws or session is not None) else None,
        )
