"""
Non-Blocking External Monitoring & Alert Notification Boundary.

Design, Reliability & Failure Isolation Guarantees:
1. Best-effort in-memory asynchronous delivery (NOT a durable outbox): notifications not yet
   delivered across a process crash or exceeding pending queue bounds are not replayed from disk;
   SQLite `alert_records` and `/api/alerts` + WebSocket hydration remain the durable safety record.
2. Bounded resources: caps concurrent deliveries (`MAX_CONCURRENT_DELIVERIES = 4`), max pending
   tasks (`MAX_PENDING_TASKS = 64`), and dedupe cache size (`MAX_DEDUPE_CACHE_ENTRIES = 512`).
3. Duplicate storm protection: coalesces repeated alerts/health transitions within a bounded
   dedupe window (`EXTERNAL_ALERT_DEDUPE_WINDOW_SEC`, default `30.0s`).
4. Bounded retry with exponential backoff on transient transport/timeout/429/5xx errors; fails
   immediately without retry on permanent 4xx client/auth errors.
5. Zero coordinates, credentials, URLs, or secrets in outbound payloads or `GET /ready` metrics.
6. Safe shutdown: `flush_pending(cancel_on_timeout=True)` drains briefly and cancels stragglers.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import time
from typing import Any, Optional, Protocol
import weakref

import httpx

from app.config import get_external_alert_webhook_settings

logger = logging.getLogger(__name__)

MAX_CONCURRENT_DELIVERIES = 4
MAX_PENDING_TASKS = 64
MAX_DEDUPE_CACHE_ENTRIES = 512
DEFAULT_MAX_RETRIES = 2  # up to 3 total attempts (1 initial + 2 retries)
DEFAULT_BACKOFF_BASE_SEC = 0.2
MAX_BACKOFF_SLEEP_SEC = 2.0
DEFAULT_DEDUPE_WINDOW_SEC = 30.0


class NotificationTransport(Protocol):
    """Protocol boundary for external monitoring/alert delivery backends."""

    async def send(self, payload: dict[str, Any], settings: dict[str, Any]) -> None:
        ...


class HttpxWebhookTransport:
    """Default async JSON webhook transport with bounded timeout and optional Bearer auth."""

    async def send(self, payload: dict[str, Any], settings: dict[str, Any]) -> None:
        url = str(settings["url"])
        timeout_sec = float(settings.get("timeout_sec") or 3.0)
        headers = {"Content-Type": "application/json"}
        token = settings.get("bearer_token")
        if token:
            headers["Authorization"] = f"Bearer {token}"

        async with httpx.AsyncClient(timeout=timeout_sec) as client:
            resp = await client.post(url, json=payload, headers=headers)
            resp.raise_for_status()


def _sanitize_alert_event(alert_payload: dict[str, Any]) -> dict[str, Any]:
    """Build minimal non-coordinate, non-credential alert notification payload."""
    sanitized: dict[str, Any] = {
        "event_type": "safety_alert",
        "alert_id": alert_payload.get("alert_id"),
        "patient_id": alert_payload.get("user_id"),
        "alert_tier": alert_payload.get("alert_tier"),
        "status": alert_payload.get("status"),
        "zone_id": alert_payload.get("zone_id"),
        "grid_cell_id": alert_payload.get("grid_cell_id"),
        "timestamp": alert_payload.get("timestamp"),
        "emitted_at": datetime.now(timezone.utc).isoformat(),
    }
    if alert_payload.get("escalated_at") is not None:
        sanitized["escalated_at"] = alert_payload.get("escalated_at")
    if alert_payload.get("escalated_by") is not None:
        sanitized["escalated_by"] = alert_payload.get("escalated_by")
    return sanitized


def _sanitize_health_event(state: str, monitor_snapshot: dict[str, Any]) -> dict[str, Any]:
    return {
        "event_type": "telemetry_monitor_health",
        "state": state,
        "running": bool(monitor_snapshot.get("running")),
        "healthy": bool(monitor_snapshot.get("healthy")),
        "consecutive_failures": int(monitor_snapshot.get("consecutive_failures") or 0),
        "last_error_type": monitor_snapshot.get("last_error_type"),
        "emitted_at": datetime.now(timezone.utc).isoformat(),
    }


def _is_transient_error(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code if exc.response is not None else 0
        return code == 429 or 500 <= code < 600
    return isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.TransportError,
            TimeoutError,
            ConnectionError,
            OSError,
        ),
    )


class ExternalMonitoringNotifier:
    """Bounded, non-blocking, retry-capable external dispatcher with storm suppression."""

    def __init__(
        self,
        transport: Optional[NotificationTransport] = None,
        *,
        max_concurrent: int = MAX_CONCURRENT_DELIVERIES,
        max_pending: int = MAX_PENDING_TASKS,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_sec: float = DEFAULT_BACKOFF_BASE_SEC,
        dedupe_window_sec: float = DEFAULT_DEDUPE_WINDOW_SEC,
        max_dedupe_entries: int = MAX_DEDUPE_CACHE_ENTRIES,
    ) -> None:
        self._default_transport: NotificationTransport = HttpxWebhookTransport()
        self._custom_transport: Optional[NotificationTransport] = transport
        self._max_concurrent = max(1, int(max_concurrent))
        self._max_pending = max(1, int(max_pending))
        self._max_retries = max(0, int(max_retries))
        self._backoff_base_sec = max(0.0, float(backoff_base_sec))
        self._dedupe_window_sec = max(0.0, float(dedupe_window_sec))
        self._max_dedupe_entries = max(16, int(max_dedupe_entries))

        self._semaphores: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
            weakref.WeakKeyDictionary()
        )
        self._pending_tasks: set[asyncio.Task[Any]] = set()
        self._recent_dedupe: dict[str, float] = {}

        self._dispatched_count: int = 0
        self._failures_total: int = 0
        self._retries_total: int = 0
        self._suppressed_duplicates_total: int = 0
        self._dropped_overflow_total: int = 0
        self._last_delivery_ok: Optional[bool] = None
        self._last_delivery_at: Optional[datetime] = None
        self._last_error_type: Optional[str] = None

    def set_transport(self, transport: Optional[NotificationTransport]) -> None:
        """Install or reset a custom transport boundary (primarily for tests/adapters)."""
        self._custom_transport = transport

    def configure_bounds(
        self,
        *,
        max_concurrent: Optional[int] = None,
        max_pending: Optional[int] = None,
        max_retries: Optional[int] = None,
        backoff_base_sec: Optional[float] = None,
        dedupe_window_sec: Optional[float] = None,
    ) -> None:
        if max_concurrent is not None:
            self._max_concurrent = max(1, int(max_concurrent))
            self._semaphores.clear()
        if max_pending is not None:
            self._max_pending = max(1, int(max_pending))
        if max_retries is not None:
            self._max_retries = max(0, int(max_retries))
        if backoff_base_sec is not None:
            self._backoff_base_sec = max(0.0, float(backoff_base_sec))
        if dedupe_window_sec is not None:
            self._dedupe_window_sec = max(0.0, float(dedupe_window_sec))

    def reset_metrics(self) -> None:
        self._pending_tasks.clear()
        self._recent_dedupe.clear()
        self._semaphores.clear()
        self._dispatched_count = 0
        self._failures_total = 0
        self._retries_total = 0
        self._suppressed_duplicates_total = 0
        self._dropped_overflow_total = 0
        self._last_delivery_ok = None
        self._last_delivery_at = None
        self._last_error_type = None

    def _get_loop_semaphore(self, loop: asyncio.AbstractEventLoop) -> asyncio.Semaphore:
        sem = self._semaphores.get(loop)
        if sem is None:
            sem = asyncio.Semaphore(self._max_concurrent)
            self._semaphores[loop] = sem
        return sem

    def _is_duplicate_storm(self, dedupe_key: Optional[str]) -> bool:
        if not dedupe_key or self._dedupe_window_sec <= 0.0:
            return False
        now_m = time.monotonic()
        # Evict expired entries lazily to guarantee bounded cache memory
        cutoff = now_m - self._dedupe_window_sec
        expired = [k for k, ts in self._recent_dedupe.items() if ts <= cutoff]
        for k in expired:
            del self._recent_dedupe[k]

        prev = self._recent_dedupe.get(dedupe_key)
        if prev is not None and (now_m - prev) < self._dedupe_window_sec:
            return True

        while len(self._recent_dedupe) >= self._max_dedupe_entries:
            oldest_key = min(self._recent_dedupe, key=self._recent_dedupe.get)  # type: ignore[arg-type]
            del self._recent_dedupe[oldest_key]
        self._recent_dedupe[dedupe_key] = now_m
        return False

    def status_snapshot(self) -> dict[str, Any]:
        """Return sanitized external notification status without leaking URLs or Bearer tokens."""
        try:
            cfg = get_external_alert_webhook_settings()
            configured = bool(cfg.get("configured"))
        except Exception:
            configured = False

        return {
            "configured": configured,
            "mode": "webhook_best_effort" if configured else "unconfigured_no_op",
            "pending_tasks": len(self._pending_tasks),
            "max_pending_tasks": self._max_pending,
            "max_concurrent": self._max_concurrent,
            "dispatched_count": int(self._dispatched_count),
            "retries_total": int(self._retries_total),
            "failures_total": int(self._failures_total),
            "suppressed_duplicates_total": int(self._suppressed_duplicates_total),
            "dropped_overflow_total": int(self._dropped_overflow_total),
            "last_delivery_ok": self._last_delivery_ok,
            "last_delivery_at": self._last_delivery_at.isoformat() if self._last_delivery_at else None,
            "last_error_type": self._last_error_type,
        }

    async def _deliver_with_guard(
        self,
        payload: dict[str, Any],
        settings: dict[str, Any],
        transport: NotificationTransport,
        semaphore: asyncio.Semaphore,
    ) -> None:
        max_attempts = 1 + self._max_retries
        for attempt in range(max_attempts):
            try:
                async with semaphore:
                    await transport.send(payload, settings)
                self._dispatched_count += 1
                self._last_delivery_ok = True
                self._last_delivery_at = datetime.now(timezone.utc)
                self._last_error_type = None
                return
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                is_last = (attempt + 1) >= max_attempts
                if not is_last and _is_transient_error(exc):
                    self._retries_total += 1
                    sleep_sec = min(MAX_BACKOFF_SLEEP_SEC, self._backoff_base_sec * (2 ** attempt))
                    if sleep_sec > 0:
                        await asyncio.sleep(sleep_sec)
                    continue

                self._failures_total += 1
                self._last_delivery_ok = False
                self._last_delivery_at = datetime.now(timezone.utc)
                self._last_error_type = type(exc).__name__
                logger.warning(
                    "External monitoring notification failed cleanly (%s, attempt=%d/%d); safety processing unaffected.",
                    type(exc).__name__,
                    attempt + 1,
                    max_attempts,
                )
                return

    def _schedule(self, payload: dict[str, Any], *, dedupe_key: Optional[str] = None) -> bool:
        try:
            settings = get_external_alert_webhook_settings()
        except Exception as exc:
            self._failures_total += 1
            self._last_delivery_ok = False
            self._last_error_type = type(exc).__name__
            logger.warning("External monitoring settings invalid (%s); notification skipped.", type(exc).__name__)
            return False

        transport = self._custom_transport
        if not settings.get("configured") and transport is None:
            return False

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False

        # Prune finished tasks before checking pending cap
        done = [t for t in self._pending_tasks if t.done()]
        for t in done:
            self._pending_tasks.discard(t)

        if len(self._pending_tasks) >= self._max_pending:
            self._dropped_overflow_total += 1
            self._last_error_type = "PendingQueueOverflow"
            logger.warning(
                "External monitoring notification dropped: pending queue full (%d/%d).",
                len(self._pending_tasks),
                self._max_pending,
            )
            return False

        if self._is_duplicate_storm(dedupe_key):
            self._suppressed_duplicates_total += 1
            return False

        sem = self._get_loop_semaphore(loop)
        active_transport = transport or self._default_transport
        task = loop.create_task(self._deliver_with_guard(payload, settings, active_transport, sem))
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return True

    def notify_safety_alert_nonblocking(self, alert_payload: dict[str, Any]) -> bool:
        """Schedule notification for PENDING or ESCALATED Tier 2/3 safety alerts if configured/adapted."""
        try:
            status_val = str(alert_payload.get("status") or "").upper()
            tier_val = int(alert_payload.get("alert_tier") or 0)
        except Exception:
            return False
        if status_val not in ("PENDING", "ESCALATED") or tier_val < 2:
            return False

        pid = str(alert_payload.get("user_id") or "")
        scope = str(alert_payload.get("zone_id") or alert_payload.get("alert_id") or "")
        dedupe_key = f"alert:{pid}:{scope}:{tier_val}:{status_val}"
        return self._schedule(_sanitize_alert_event(alert_payload), dedupe_key=dedupe_key)

    def notify_monitor_health_nonblocking(self, state: str, monitor_snapshot: dict[str, Any]) -> bool:
        """Schedule notification for TelemetrySilenceMonitor health transitions if configured."""
        return self._schedule(
            _sanitize_health_event(state, monitor_snapshot),
            dedupe_key=f"health:{state}",
        )

    async def flush_pending(self, timeout_sec: float = 2.0, *, cancel_on_timeout: bool = True) -> None:
        """Await in-flight notification tasks briefly and cancel stragglers on shutdown."""
        if not self._pending_tasks:
            return
        tasks = list(self._pending_tasks)
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        same_loop_tasks = [t for t in tasks if running_loop is None or t.get_loop() is running_loop]
        if not same_loop_tasks:
            return

        _done, pending = await asyncio.wait(same_loop_tasks, timeout=timeout_sec)
        if pending and cancel_on_timeout:
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for t in pending:
                self._pending_tasks.discard(t)
            logger.warning("Cancelled %d pending external monitoring notification(s) on shutdown.", len(pending))


external_notifier = ExternalMonitoringNotifier()
