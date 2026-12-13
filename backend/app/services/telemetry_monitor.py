"""
Backend Telemetry Silence Monitor (Batch 5A Continuation).

Detects prolonged complete telemetry silence (> 45s matching frontend CaregiverDashboard
freshness contract) independently of incoming HTTP requests or open caregiver dashboards,
persists deduplicated Tier-2 `telemetry_silence` operational alerts in SQLite, survives
process restarts via persisted `ConsentRecordRow.last_telemetry_received_at`, and recovers
cleanly only on strictly newer, fresh live telemetry.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import logging
import threading
from typing import Any, Optional
from uuid import uuid4
import weakref

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_alert_auto_escalation_after_sec
from app.db import (
    AlertRecordRow,
    CaregiverPatientLinkRow,
    ConsentRecordRow,
    RiskScoreHistoryRow,
    UserRow,
    async_session,
)
from app.models import AlertRecord, AlertStatus
from app.services.geospatial import location_to_h3_cell
from app.websocket.risk_stream import push_alert_update

logger = logging.getLogger(__name__)

TELEMETRY_SILENCE_ZONE_ID = "telemetry_silence"
# Mirrors CaregiverDashboard.jsx stale threshold (telemetryAgeSec > 45)
TELEMETRY_SILENCE_THRESHOLD_SECONDS = 45.0
DEFAULT_MONITOR_POLL_INTERVAL_SECONDS = 15.0

# Event-loop-scoped per-patient lock serializing concurrent telemetry ingest,
# consent revocation/grant, and silence monitor checks for the same patient.
_patient_op_locks: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    dict[str, asyncio.Lock],
] = weakref.WeakKeyDictionary()
_patient_op_locks_guard = threading.Lock()


def get_patient_op_lock(user_id: str) -> asyncio.Lock:
    """Return an asyncio.Lock bound to the running loop for patient-scoped safety mutations."""
    loop = asyncio.get_running_loop()
    with _patient_op_locks_guard:
        loop_map = _patient_op_locks.get(loop)
        if loop_map is None:
            loop_map = {}
            _patient_op_locks[loop] = loop_map
        lock = loop_map.get(user_id)
        if lock is None:
            lock = asyncio.Lock()
            loop_map[user_id] = lock
        return lock


def _normalize_utc(value: Optional[datetime]) -> Optional[datetime]:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _alert_row_to_ws_dict(row: AlertRecordRow) -> dict[str, Any]:
    ts = _normalize_utc(row.timestamp) or datetime.now(timezone.utc)
    rec = AlertRecord(
        alert_id=row.alert_id,
        user_id=row.user_id,
        grid_cell_id=row.grid_cell_id,
        timestamp=ts,
        alert_tier=row.alert_tier,
        status=AlertStatus(row.status),
        dismissal=None,
        zone_id=getattr(row, "zone_id", None),
        acknowledged_at=_normalize_utc(getattr(row, "acknowledged_at", None)),
        acknowledged_by=getattr(row, "acknowledged_by", None),
        escalated_at=_normalize_utc(getattr(row, "escalated_at", None)),
        escalated_by=getattr(row, "escalated_by", None),
    )
    return rec.model_dump(mode="json")


async def _resolve_last_known_cell_id(
    session: AsyncSession,
    consent_row: ConsentRecordRow,
) -> str:
    """Resolve the patient's most recent known H3 cell from persisted stream outputs or history."""
    candidates: list[tuple[datetime, Optional[str]]] = []
    valid_ts = _normalize_utc(consent_row.last_valid_evaluated_at)
    deg_ts = _normalize_utc(consent_row.last_degraded_evaluated_at)
    if consent_row.last_valid_output_json:
        candidates.append((valid_ts or datetime.min.replace(tzinfo=timezone.utc), consent_row.last_valid_output_json))
    if consent_row.last_degraded_output_json:
        candidates.append((deg_ts or datetime.min.replace(tzinfo=timezone.utc), consent_row.last_degraded_output_json))
    candidates.sort(key=lambda item: item[0], reverse=True)

    for _ts, raw_json in candidates:
        if not raw_json:
            continue
        try:
            data = json.loads(raw_json)
            loc = data.get("location") or {}
            lat = loc.get("lat")
            lng = loc.get("lng")
            if isinstance(lat, (int, float)) and isinstance(lng, (int, float)):
                return location_to_h3_cell(float(lat), float(lng))
        except Exception:
            continue

    hist_cell = (
        await session.execute(
            select(RiskScoreHistoryRow.grid_cell_id)
            .where(
                RiskScoreHistoryRow.user_id == consent_row.user_id,
                RiskScoreHistoryRow.grid_cell_id.is_not(None),
            )
            .order_by(RiskScoreHistoryRow.timestamp.desc(), RiskScoreHistoryRow.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    return hist_cell or "unknown"


async def resolve_telemetry_silence_in_session(
    session: AsyncSession,
    user_id: str,
    event_ts: datetime,
    *,
    allow_resolve: bool,
) -> Optional[dict[str, Any]]:
    """
    Auto-resolve an active PENDING `telemetry_silence` alert inside the caller's transaction
    only when `allow_resolve` confirms the incoming telemetry is fresh and strictly in-order.
    """
    if not allow_resolve:
        return None

    pending_alert = (
        await session.execute(
            select(AlertRecordRow)
            .where(
                AlertRecordRow.user_id == user_id,
                AlertRecordRow.zone_id == TELEMETRY_SILENCE_ZONE_ID,
                AlertRecordRow.status == AlertStatus.PENDING.value,
            )
            .order_by(AlertRecordRow.timestamp.desc(), AlertRecordRow.alert_id.asc())
        )
    ).scalars().first()
    if pending_alert is None:
        return None

    existing_ts = _normalize_utc(pending_alert.timestamp) or event_ts
    resolved_ts = event_ts if event_ts >= existing_ts else existing_ts
    upd = await session.execute(
        update(AlertRecordRow)
        .where(
            AlertRecordRow.alert_id == pending_alert.alert_id,
            AlertRecordRow.status == AlertStatus.PENDING.value,
        )
        .values(
            status=AlertStatus.AUTO_RESOLVED.value,
            timestamp=resolved_ts,
        )
    )
    if upd.rowcount != 1:
        return None
    refreshed = (
        await session.execute(
            select(AlertRecordRow)
            .where(AlertRecordRow.alert_id == pending_alert.alert_id)
            .execution_options(populate_existing=True)
        )
    ).scalar_one()
    return _alert_row_to_ws_dict(refreshed)


async def check_telemetry_silence_once(
    *,
    now: Optional[datetime] = None,
    threshold_seconds: float = TELEMETRY_SILENCE_THRESHOLD_SECONDS,
) -> dict[str, Any]:
    """
    Scan consented monitored patients once and emit deduplicated Tier-2 `telemetry_silence`
    alerts for any patient whose `last_telemetry_received_at` is older than `threshold_seconds`.

    Each candidate patient is serialized via `get_patient_op_lock(user_id)` and re-validated
    inside its own committed transaction so concurrent ingest or consent revocation never
    races to produce stale or duplicate PENDING alerts.
    """
    check_now = _normalize_utc(now) or datetime.now(timezone.utc)
    cutoff = check_now - timedelta(seconds=float(threshold_seconds))
    pending_ws: list[tuple[str, dict[str, Any]]] = []
    checked_count = 0
    triggered_alerts: list[str] = []

    async with async_session() as session:
        candidate_uids = (
            await session.execute(
                select(ConsentRecordRow.user_id).where(
                    ConsentRecordRow.guardian_granted.is_(True),
                    ConsentRecordRow.end_user_consent_applicable.is_(False)
                    | ConsentRecordRow.end_user_granted.is_(True),
                    ConsentRecordRow.last_telemetry_received_at.is_not(None),
                    ConsentRecordRow.last_telemetry_received_at < cutoff,
                )
            )
        ).scalars().all()

    for target_uid in candidate_uids:
        try:
            async with get_patient_op_lock(target_uid):
                async with async_session() as session:
                    c_row = (
                        await session.execute(
                            select(ConsentRecordRow)
                            .where(ConsentRecordRow.user_id == target_uid)
                            .execution_options(populate_existing=True)
                        )
                    ).scalar_one_or_none()
                    if c_row is None or not c_row.guardian_granted:
                        continue
                    if c_row.end_user_consent_applicable and not c_row.end_user_granted:
                        continue

                    checked_count += 1
                    last_rx = _normalize_utc(c_row.last_telemetry_received_at)
                    if last_rx is None or (check_now - last_rx).total_seconds() <= threshold_seconds:
                        continue

                    existing_pending = (
                        await session.execute(
                            select(AlertRecordRow)
                            .where(
                                AlertRecordRow.user_id == target_uid,
                                AlertRecordRow.zone_id == TELEMETRY_SILENCE_ZONE_ID,
                                AlertRecordRow.status.in_([
                                    AlertStatus.PENDING.value,
                                    AlertStatus.ACKNOWLEDGED.value,
                                    AlertStatus.ESCALATED.value,
                                ]),
                            )
                            .order_by(AlertRecordRow.timestamp.desc(), AlertRecordRow.alert_id.asc())
                        )
                    ).scalars().first()
                    if existing_pending is not None:
                        continue

                    # Keep caregiver DISMISSED_SAFE suppressed during the same uninterrupted silence episode
                    existing_dismissed = (
                        await session.execute(
                            select(AlertRecordRow)
                            .where(
                                AlertRecordRow.user_id == target_uid,
                                AlertRecordRow.zone_id == TELEMETRY_SILENCE_ZONE_ID,
                                AlertRecordRow.status == AlertStatus.DISMISSED_SAFE.value,
                            )
                            .order_by(AlertRecordRow.timestamp.desc(), AlertRecordRow.alert_id.asc())
                        )
                    ).scalars().first()
                    if existing_dismissed is not None:
                        dis_ts = _normalize_utc(existing_dismissed.timestamp)
                        if dis_ts is not None and dis_ts >= last_rx:
                            continue

                    grid_cell_id = await _resolve_last_known_cell_id(session, c_row)
                    alert_id = uuid4().hex
                    new_alert = AlertRecordRow(
                        alert_id=alert_id,
                        user_id=target_uid,
                        grid_cell_id=grid_cell_id,
                        timestamp=check_now,
                        alert_tier=2,
                        status=AlertStatus.PENDING.value,
                        zone_id=TELEMETRY_SILENCE_ZONE_ID,
                    )
                    session.add(new_alert)
                    try:
                        await session.commit()
                    except IntegrityError:
                        await session.rollback()
                        continue

                    ws_payload = _alert_row_to_ws_dict(new_alert)
                    pending_ws.append((target_uid, ws_payload))
                    triggered_alerts.append(alert_id)
        except Exception as exc:
            logger.warning(f"Telemetry silence check skipped cleanly for '{target_uid}': {exc}")

    for target_uid, ws_payload in pending_ws:
        try:
            await push_alert_update(target_uid, ws_payload)
        except Exception as ws_exc:
            logger.warning(f"Failed telemetry_silence WS broadcast for '{target_uid}': {ws_exc}")

    return {
        "checked_at": check_now.isoformat(),
        "stale_patients_checked": checked_count,
        "alerts_triggered": triggered_alerts,
    }


async def check_unacknowledged_alert_escalation_once(
    now: Optional[datetime] = None,
    *,
    after_seconds: Optional[int] = None,
) -> dict[str, Any]:
    """
    Opt-in, restart-safe primary-to-secondary escalation pass:
    When `ALERT_AUTO_ESCALATION_AFTER_SEC` (or `after_seconds`) is explicitly configured,
    promotes overdue Tier-3 PENDING alerts to ESCALATED (`escalated_by='system_auto_escalation'`)
    strictly for consented patients who have at least one ACTIVE secondary caregiver link.
    """
    check_now = _normalize_utc(now) or datetime.now(timezone.utc)
    threshold_sec = after_seconds if after_seconds is not None else get_alert_auto_escalation_after_sec()
    if threshold_sec is None or threshold_sec <= 0:
        return {
            "checked_at": check_now.isoformat(),
            "enabled": False,
            "escalated_alerts": [],
        }

    cutoff = check_now - timedelta(seconds=int(threshold_sec))
    async with async_session() as session:
        candidates = (
            await session.execute(
                select(AlertRecordRow.alert_id, AlertRecordRow.user_id)
                .where(
                    AlertRecordRow.status == AlertStatus.PENDING.value,
                    AlertRecordRow.alert_tier == 3,
                    AlertRecordRow.timestamp <= cutoff,
                )
                .order_by(AlertRecordRow.timestamp.asc(), AlertRecordRow.alert_id.asc())
            )
        ).all()

    escalated_alerts: list[str] = []
    pending_ws: list[tuple[str, dict[str, Any]]] = []

    for alert_id, target_uid in candidates:
        try:
            async with get_patient_op_lock(target_uid):
                async with async_session() as session:
                    c_row = (
                        await session.execute(
                            select(ConsentRecordRow)
                            .where(ConsentRecordRow.user_id == target_uid)
                            .execution_options(populate_existing=True)
                        )
                    ).scalar_one_or_none()
                    if c_row is None or not c_row.guardian_granted:
                        continue
                    if c_row.end_user_consent_applicable and not c_row.end_user_granted:
                        continue

                    sec_exists = (
                        await session.execute(
                            select(CaregiverPatientLinkRow.caregiver_id)
                            .join(UserRow, UserRow.user_id == CaregiverPatientLinkRow.caregiver_id)
                            .where(
                                CaregiverPatientLinkRow.patient_id == target_uid,
                                CaregiverPatientLinkRow.access_level == "secondary_caregiver",
                                CaregiverPatientLinkRow.status == "ACTIVE",
                                UserRow.is_active == True,  # noqa: E712
                            )
                            .limit(1)
                        )
                    ).scalar_one_or_none()
                    if sec_exists is None:
                        continue

                    upd = await session.execute(
                        update(AlertRecordRow)
                        .where(
                            AlertRecordRow.alert_id == alert_id,
                            AlertRecordRow.status == AlertStatus.PENDING.value,
                            AlertRecordRow.alert_tier == 3,
                            AlertRecordRow.timestamp <= cutoff,
                        )
                        .values(
                            status=AlertStatus.ESCALATED.value,
                            escalated_at=check_now,
                            escalated_by="system_auto_escalation",
                        )
                    )
                    if upd.rowcount != 1:
                        await session.rollback()
                        continue

                    escalated_row = (
                        await session.execute(
                            select(AlertRecordRow)
                            .where(AlertRecordRow.alert_id == alert_id)
                            .execution_options(populate_existing=True)
                        )
                    ).scalar_one()
                    await session.commit()

                    ws_payload = _alert_row_to_ws_dict(escalated_row)
                    pending_ws.append((target_uid, ws_payload))
                    escalated_alerts.append(alert_id)
        except Exception as exc:
            logger.warning(f"Auto-escalation check skipped cleanly for alert '{alert_id}': {exc}")

    for target_uid, ws_payload in pending_ws:
        try:
            await push_alert_update(target_uid, ws_payload)
        except Exception as ws_exc:
            logger.warning(f"Failed auto-escalation WS broadcast for '{target_uid}': {ws_exc}")

    return {
        "checked_at": check_now.isoformat(),
        "enabled": True,
        "after_seconds": int(threshold_sec),
        "escalated_alerts": escalated_alerts,
    }


class TelemetrySilenceMonitor:
    """Singleton lifecycle-managed background monitor detecting complete telemetry silence."""

    def __init__(self) -> None:
        self._task: Optional[asyncio.Task] = None
        self._stop_event: Optional[asyncio.Event] = None
        self._last_scan_at: Optional[datetime] = None
        self._last_error: Optional[str] = None
        self._scan_count: int = 0
        self._consecutive_failures: int = 0
        self._degraded_notified: bool = False

    @property
    def is_running(self) -> bool:
        if self._task is None or self._task.done():
            return False
        try:
            running_loop = asyncio.get_running_loop()
            return self._task.get_loop() is running_loop
        except RuntimeError:
            return not self._task.done()

    def status_snapshot(self) -> dict[str, Any]:
        """Return sanitized operational diagnostics (no PII, secrets, or error tracebacks)."""
        running = self.is_running
        err_type = self._last_error.split(":", 1)[0] if self._last_error else None
        return {
            "running": running,
            "healthy": bool(running and self._consecutive_failures < 3),
            "last_scan_at": self._last_scan_at.isoformat() if self._last_scan_at else None,
            "scan_count": int(self._scan_count),
            "consecutive_failures": int(self._consecutive_failures),
            "last_error_type": err_type,
        }

    def _on_task_done(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        try:
            exc = task.exception()
        except Exception:
            exc = None
        if exc is not None:
            self._last_error = f"{type(exc).__name__}: {exc}"
            logger.error("TelemetrySilenceMonitor background task crashed unexpectedly: %s", exc, exc_info=exc)

    def start(self, interval_sec: float = DEFAULT_MONITOR_POLL_INTERVAL_SECONDS) -> asyncio.Task:
        """Start background silence monitoring idempotently on the running event loop."""
        running_loop = asyncio.get_running_loop()
        if self._task is not None and not self._task.done() and self._task.get_loop() is running_loop:
            return self._task
        if self._stop_event is not None:
            try:
                self._stop_event.set()
            except Exception:
                pass
        stop_event = asyncio.Event()
        self._stop_event = stop_event
        task = asyncio.create_task(
            self._run_loop(stop_event, max(0.05, float(interval_sec))),
            name="telemetry-silence-monitor",
        )
        task.add_done_callback(self._on_task_done)
        self._task = task
        return task

    async def stop(self, timeout_sec: float = 5.0) -> None:
        """Signal shutdown and await clean background task termination without leaks."""
        if self._stop_event is not None:
            try:
                self._stop_event.set()
            except Exception:
                pass
        task = self._task
        self._task = None
        self._stop_event = None
        if task is None:
            return
        running_loop = asyncio.get_running_loop()
        if task.get_loop() is not running_loop:
            if not task.done():
                try:
                    task.get_loop().call_soon_threadsafe(task.cancel)
                except Exception:
                    pass
            return
        if not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=timeout_sec)
            except asyncio.TimeoutError:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(f"TelemetrySilenceMonitor task ended with error during stop: {exc}")
        else:
            # Consume exception if task terminated unexpectedly so loop shutdown stays clean
            try:
                task.result()
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(f"TelemetrySilenceMonitor task ended with error: {exc}")

    async def _run_loop(self, stop_event: asyncio.Event, interval_sec: float) -> None:
        from app.services.external_monitoring import external_notifier

        while not stop_event.is_set():
            try:
                await check_telemetry_silence_once()
                await check_unacknowledged_alert_escalation_once()
                self._last_scan_at = datetime.now(timezone.utc)
                self._scan_count += 1
                was_degraded = self._degraded_notified
                self._consecutive_failures = 0
                self._last_error = None
                if was_degraded:
                    self._degraded_notified = False
                    external_notifier.notify_monitor_health_nonblocking("recovered", self.status_snapshot())
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._consecutive_failures += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
                logger.warning(f"TelemetrySilenceMonitor scan failed cleanly: {exc}")
                if self._consecutive_failures >= 3 and not self._degraded_notified:
                    self._degraded_notified = True
                    external_notifier.notify_monitor_health_nonblocking("degraded", self.status_snapshot())

            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval_sec)
            except asyncio.TimeoutError:
                continue


telemetry_silence_monitor = TelemetrySilenceMonitor()
