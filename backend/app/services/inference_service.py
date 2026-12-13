"""Inference service bridging FastAPI backend to the ML RiskInferenceEngine in Shadow Mode.

Maintains singleton inference engine instance, evaluates real-time telemetry
in observational shadow mode, and preserves existing operational risk scoring and alert lifecycles.
"""
from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import sys
import threading
from typing import TYPE_CHECKING, Any, Optional
import weakref

from sqlalchemy import select

from app.config import is_ml_inference_enabled
from app.db import RiskScoreHistoryRow, async_session
from app.models import RiskScoreOutput, SignalState, TelemetryPayload
from app.services.safe_zone_service import resolve_db_safe_zones
from app.websocket.risk_stream import push_risk_update

# Ensure repository root is on sys.path so ml.src is importable regardless of launch directory
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.src.decision import EvaluationStatus

if TYPE_CHECKING:
    from ml.src.inference import InferenceConfig, RiskInferenceEngine

logger = logging.getLogger(__name__)

_engine: Optional[RiskInferenceEngine] = None
_engine_init_lock = threading.Lock()
_user_locks_by_loop: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[str, asyncio.Lock]
] = weakref.WeakKeyDictionary()
_user_thread_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()
_thread_locks_guard = threading.Lock()

_ML_USER_STATE_ATTRS: tuple[str, ...] = (
    "point_buffers",
    "window_histories",
    "prediction_histories",
    "last_risk_outputs",
    "user_segment_indices",
    "segment_start_timestamps",
    "trajectory_history_buffers",
    "last_valid_timestamps",
)


@dataclass
class StagedMLUpdate:
    """Per-user staged ML state delta deferred until the database transaction commits."""

    user_id: str
    event_ts: datetime
    expected_last_ts: Any
    after_state: dict[str, tuple[bool, Any]]
    payload_dict: dict[str, Any]
    safe_area: Any
    engine: Any


def get_inference_engine() -> RiskInferenceEngine:
    """Lazy initialize singleton RiskInferenceEngine with paths anchored to repo root."""
    global _engine
    if _engine is None:
        with _engine_init_lock:
            if _engine is None:
                from ml.src.inference import InferenceConfig, RiskInferenceEngine

                cfg = InferenceConfig(
                    model_dir=str(_REPO_ROOT / "ml" / "models" / "xgboost"),
                    profiles_dir=str(_REPO_ROOT / "ml" / "models" / "profiles"),
                )
                _engine = RiskInferenceEngine(config=cfg)
    return _engine


def reset_inference_engine() -> None:
    """Reset the singleton engine, per-user locks, and behavioral state (useful for testing and isolation)."""
    global _engine
    with _engine_init_lock:
        _engine = None
    with _locks_guard:
        _user_locks_by_loop.clear()
    with _thread_locks_guard:
        _user_thread_locks.clear()
    try:
        from app.state_machines.behavioral_escalation import reset_behavioral_state
        reset_behavioral_state()
    except Exception:
        pass



def warmup_inference_engine() -> bool:
    """Pre-warm singleton RiskInferenceEngine during server startup.

    Guarantees:
    - No-op returning False when ENABLE_ML_INFERENCE_ENGINE is false.
    - Idempotent and thread-safe via _engine_init_lock.
    - Fault-tolerant: if model files are missing or deserialization fails, catches
      the exception, logs a sanitized diagnostic, and returns False.
    - Operational risk calculation and service availability remain independent of ML.
    """
    if not is_ml_inference_enabled():
        return False
    try:
        get_inference_engine()
        logger.info("Shadow ML inference engine successfully pre-warmed.")
        return True
    except Exception as exc:
        logger.warning(
            f"Shadow ML engine pre-warming failed during startup (will fall back gracefully): {exc}",
            exc_info=True,
        )
        return False


def is_inference_engine_warmed_up() -> bool:
    """Return True when the singleton ML inference engine is initialized in-process."""
    return _engine is not None


async def async_warmup_inference_engine() -> bool:
    """Asynchronously pre-warm the ML inference engine off the main event loop thread."""
    if not is_ml_inference_enabled():
        return False
    return await asyncio.to_thread(warmup_inference_engine)


async def _get_user_lock(user_id: str) -> asyncio.Lock:
    """Retrieve or create an event-loop-scoped asyncio.Lock for the specified user."""
    loop = asyncio.get_running_loop()
    with _locks_guard:
        loop_locks = _user_locks_by_loop.get(loop)
        if loop_locks is None:
            loop_locks = {}
            _user_locks_by_loop[loop] = loop_locks
        lock = loop_locks.get(user_id)
        if lock is None:
            lock = asyncio.Lock()
            loop_locks[user_id] = lock
        return lock


def _snapshot_user_ml_state(engine: Any, user_id: str) -> dict[str, tuple[bool, Any]]:
    """Deep-copy only `user_id`'s entries from RiskInferenceEngine's mutable per-user dicts."""
    snapshot: dict[str, tuple[bool, Any]] = {}
    for attr in _ML_USER_STATE_ATTRS:
        store = getattr(engine, attr, None)
        if isinstance(store, dict):
            if user_id in store:
                snapshot[attr] = (True, copy.deepcopy(store[user_id]))
            else:
                snapshot[attr] = (False, None)
    return snapshot


def _restore_user_ml_state(
    engine: Any,
    user_id: str,
    snapshot: dict[str, tuple[bool, Any]],
) -> None:
    """Restore only `user_id`'s entries in RiskInferenceEngine's per-user dicts."""
    for attr, (present, val) in snapshot.items():
        store = getattr(engine, attr, None)
        if isinstance(store, dict):
            if present:
                store[user_id] = copy.deepcopy(val)
            else:
                store.pop(user_id, None)


def _to_utc_datetime(val: Any) -> Optional[datetime]:
    """Normalize datetime, pandas.Timestamp, or ISO-8601 string to timezone-aware UTC datetime."""
    if val is None:
        return None
    if hasattr(val, "to_pydatetime"):
        val = val.to_pydatetime()
    elif isinstance(val, str):
        try:
            val = datetime.fromisoformat(val.replace("Z", "+00:00"))
        except ValueError:
            return None
    if isinstance(val, datetime):
        return val.replace(tzinfo=timezone.utc) if val.tzinfo is None else val.astimezone(timezone.utc)
    return None


def _get_user_thread_lock(user_id: str) -> threading.Lock:
    """Retrieve or create a threading.Lock for synchronous thread-level mutual exclusion."""
    if user_id not in _user_thread_locks:
        with _thread_locks_guard:
            if user_id not in _user_thread_locks:
                _user_thread_locks[user_id] = threading.Lock()
    return _user_thread_locks[user_id]


def _error_ml_evaluation(engine_status: str, error_msg: str) -> dict[str, Any]:
    """Return a standardized redacted error payload for failed or timed-out ML execution."""
    return {
        "engine_status": engine_status,
        "evidence_status": EvaluationStatus.ERROR.value,
        "evaluation_status": EvaluationStatus.ERROR.value,
        "is_fresh_evaluation": False,
        "is_carried_forward": False,
        "calibrated_probability": None,
        "raw_probability": None,
        "ml_risk_score": None,
        "ml_risk_tier": None,
        "evaluation_timestamp": None,
        "window_id": None,
        "source_window_id": None,
        "source_segment_id": None,
        "source_window_index": None,
        "window_start_time": None,
        "window_end_time": None,
        "error": error_msg,
    }


def _safe_optional_float(
    val: Any,
    *,
    min_val: Optional[float] = None,
    max_val: Optional[float] = None,
) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = float(val)
    except (ValueError, TypeError):
        return None
    if not math.isfinite(parsed):
        return None
    if min_val is not None and parsed < min_val:
        return None
    if max_val is not None and parsed > max_val:
        return None
    return parsed


def _is_valid_window_id(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


async def evaluate_shadow_inference(
    payload: TelemetryPayload,
    timeout_sec: float = 1.0,
) -> Optional[dict[str, Any]]:
    """Execute observational shadow-mode inference against the incoming telemetry payload.

    Guarantees:
    - Returns None immediately when ENABLE_ML_INFERENCE_ENGINE is disabled.
    - Evaluates strictly observational ML output without altering operational risk scores.
    - Serializes inference calls per-user to prevent buffer race conditions.
    - Protects against timeout concurrency: if worker thread continues past timeout,
      subsequent inferences for that user cannot overlap with the running thread.
    - Bounded execution with timeout; handles any engine failure gracefully without raising.
    - Ensures ml_risk_score, calibrated_probability, and raw_probability are null
      when evidence is insufficient or when an error/timeout occurs.
    - Redacts internal error messages/paths from the response, logging diagnostics server-side.
    """
    eval_result, _ = await _evaluate_shadow_inference_impl(
        payload=payload,
        timeout_sec=timeout_sec,
        stage_only=False,
    )
    return eval_result


async def evaluate_shadow_inference_staged(
    payload: TelemetryPayload,
    timeout_sec: float = 1.0,
) -> tuple[Optional[dict[str, Any]], Optional[StagedMLUpdate]]:
    """
    Execute shadow-mode ML inference against `payload` without leaving mutations in
    RiskInferenceEngine's per-user temporal/window buffers until `commit_staged_ml_update()`
    is explicitly called after DB commit succeeds.
    """
    return await _evaluate_shadow_inference_impl(
        payload=payload,
        timeout_sec=timeout_sec,
        stage_only=True,
    )


async def commit_staged_ml_update(staged: Optional[StagedMLUpdate]) -> None:
    """Publish a previously staged per-user ML buffer transition after DB commit.

    Restores all per-user ML buffers atomically if publication raises partway through,
    and never overwrites state when a newer event timestamp has already been published.
    """
    if staged is None:
        return
    if _engine is not None and staged.engine is not _engine:
        return

    engine = staged.engine
    user_lock = await _get_user_lock(staged.user_id)
    thread_lock = _get_user_thread_lock(staged.user_id)
    await user_lock.acquire()
    try:
        def _apply() -> None:
            with thread_lock:
                stores = getattr(engine, "last_valid_timestamps", None)
                current_ts = stores.get(staged.user_id) if isinstance(stores, dict) else None
                current_dt = _to_utc_datetime(current_ts)
                expected_dt = _to_utc_datetime(staged.expected_last_ts)
                if current_dt is not None and current_dt >= staged.event_ts:
                    return
                before_apply = _snapshot_user_ml_state(engine, staged.user_id)
                try:
                    if current_dt == expected_dt:
                        _restore_user_ml_state(engine, staged.user_id, staged.after_state)
                    elif staged.safe_area is None:
                        engine.predict_telemetry_reading(staged.payload_dict)
                    else:
                        engine.predict_telemetry_reading(
                            staged.payload_dict,
                            safe_area=staged.safe_area,
                        )
                except Exception:
                    _restore_user_ml_state(engine, staged.user_id, before_apply)
                    raise

        await asyncio.to_thread(_apply)
    finally:
        user_lock.release()


def _clear_user_ml_state(engine: Any, user_id: str) -> None:
    """Clear only `user_id`'s entries from RiskInferenceEngine's mutable per-user dicts."""
    for attr in _ML_USER_STATE_ATTRS:
        store = getattr(engine, attr, None)
        if isinstance(store, dict):
            store.pop(user_id, None)


async def clear_patient_ml_state(user_id: str) -> None:
    """Thread- and asyncio-lock-safe erasure of per-patient ML buffers and cached safe area."""
    if _engine is None:
        return
    engine = _engine
    user_lock = await _get_user_lock(user_id)
    thread_lock = _get_user_thread_lock(user_id)
    await user_lock.acquire()
    try:
        def _wipe() -> None:
            with thread_lock:
                _clear_user_ml_state(engine, user_id)
                engine.clear_user_safe_area(user_id)

        await asyncio.to_thread(_wipe)
    finally:
        user_lock.release()


def _ml_contains_event_ts(engine: Any, user_id: str, event_dt: datetime) -> bool:
    """Return True if `event_dt` is already represented (or lawfully trimmed by retention) in ML buffers."""
    traj = (getattr(engine, "trajectory_history_buffers", None) or {}).get(user_id)
    if isinstance(traj, list):
        for pt in traj:
            if _to_utc_datetime(pt.get("timestamp")) == event_dt:
                return True

    pts = (getattr(engine, "point_buffers", None) or {}).get(user_id)
    if isinstance(pts, list):
        for pt in pts:
            if _to_utc_datetime(pt.get("timestamp")) == event_dt:
                return True

    win_hist = (getattr(engine, "window_histories", None) or {}).get(user_id)
    if isinstance(win_hist, list):
        for w in win_hist:
            w_start = _to_utc_datetime(w.get("start_time"))
            w_end = _to_utc_datetime(w.get("end_time"))
            if w_start is not None and w_end is not None and w_start <= event_dt <= w_end:
                return True

    # Do not rebuild buffers when an ancient point was legitimately pruned by the 1200s / 500-point cap
    current_dt = _to_utc_datetime((getattr(engine, "last_valid_timestamps", None) or {}).get(user_id))
    if current_dt is not None and isinstance(traj, list) and traj:
        earliest_traj = _to_utc_datetime(traj[0].get("timestamp"))
        if earliest_traj is not None and event_dt < earliest_traj:
            if (current_dt - event_dt).total_seconds() > 1200.0 or len(traj) >= 500:
                return True
    return False


def _history_row_to_valid_payload_dict(row: RiskScoreHistoryRow) -> Optional[dict[str, Any]]:
    """Reconstruct a VALID TelemetryPayload dict from a durable RiskScoreHistoryRow if complete."""
    if not row.raw_output_json:
        return None
    try:
        data = json.loads(row.raw_output_json)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None

    # DEGRADED_SIGNAL rows do not persist imu_metrics displacement; never fabricate it
    ml_eval = data.get("ml_evaluation") if isinstance(data.get("ml_evaluation"), dict) else {}
    if data.get("pdr_tier") is not None or ml_eval.get("evaluation_status") == EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value:
        return None

    loc = data.get("location")
    sensor = data.get("sensor_metrics")
    if not isinstance(loc, dict) or not isinstance(sensor, dict):
        return None
    if loc.get("lat") is None or loc.get("lng") is None:
        return None

    row_ts = _to_utc_datetime(row.timestamp) or _to_utc_datetime(data.get("timestamp"))
    if row_ts is None:
        return None

    payload_dict: dict[str, Any] = {
        "user_id": row.user_id,
        "timestamp": row_ts.isoformat(),
        "location": loc,
        "sensor_metrics": sensor,
        "signal_status": {"state": "VALID", "degraded_since": None},
    }
    if isinstance(data.get("wearable_metrics"), dict):
        payload_dict["wearable_metrics"] = data["wearable_metrics"]
    return payload_dict


async def _load_durable_valid_history_payloads(user_id: str) -> list[dict[str, Any]]:
    """Load deduplicated chronological VALID telemetry inputs from RiskScoreHistoryRow."""
    async with async_session() as session:
        rows = (
            await session.execute(
                select(RiskScoreHistoryRow)
                .where(RiskScoreHistoryRow.user_id == user_id)
                .order_by(RiskScoreHistoryRow.timestamp.asc(), RiskScoreHistoryRow.id.asc())
            )
        ).scalars().all()

    seen_ts: set[datetime] = set()
    payloads: list[dict[str, Any]] = []
    for row in rows:
        row_dt = _to_utc_datetime(row.timestamp)
        if row_dt is None or row_dt in seen_ts:
            continue
        p_dict = _history_row_to_valid_payload_dict(row)
        if p_dict is not None:
            seen_ts.add(row_dt)
            payloads.append(p_dict)
    return payloads


async def _has_durable_valid_history_at(user_id: str, event_dt: datetime) -> bool:
    """Return True if SQLite holds a durable VALID RiskScoreHistoryRow for `(user_id, event_dt)`."""
    async with async_session() as session:
        rows = (
            await session.execute(
                select(RiskScoreHistoryRow).where(
                    RiskScoreHistoryRow.user_id == user_id,
                    RiskScoreHistoryRow.timestamp == event_dt,
                )
            )
        ).scalars().all()
    return any(_history_row_to_valid_payload_dict(r) is not None for r in rows)


async def ensure_ml_published_if_needed(
    payload: TelemetryPayload,
    timeout_sec: float = 1.0,
) -> None:
    """Recover ML buffer publication for an event already committed to DB if needed.

    Handles both:
    - Simple post-commit failure (`engine.last_valid_timestamps < event_dt`): appends missing event(s) in order.
    - Out-of-order recovery (`engine` already published `t_newer > event_dt`, omitting committed `event_dt`):
      reconstructs `user_id`'s VALID stream chronologically from durable `RiskScoreHistoryRow`s without
      regressing `last_valid_timestamps` or duplicating points.
    """
    if not is_ml_inference_enabled():
        return
    if payload.signal_status.state != SignalState.VALID:
        # DEGRADED_SIGNAL rows lack imu_metrics persistence and do not enter ML window prediction history;
        # only advance if engine hasn't reached event_dt yet.
        event_dt = _to_utc_datetime(payload.timestamp)
        if event_dt is None:
            return
        try:
            engine = get_inference_engine()
        except Exception:
            return
        current_dt = _to_utc_datetime((getattr(engine, "last_valid_timestamps", None) or {}).get(payload.user_id))
        if current_dt is not None and current_dt >= event_dt:
            return
    else:
        event_dt = _to_utc_datetime(payload.timestamp)
        if event_dt is None:
            return

    try:
        engine = get_inference_engine()
    except Exception:
        return

    # Fast check before hitting DB if already present and not behind
    current_dt_fast = _to_utc_datetime((getattr(engine, "last_valid_timestamps", None) or {}).get(payload.user_id))
    if (
        payload.signal_status.state == SignalState.VALID
        and current_dt_fast is not None
        and current_dt_fast >= event_dt
        and _ml_contains_event_ts(engine, payload.user_id, event_dt)
    ):
        return

    if payload.signal_status.state == SignalState.VALID and current_dt_fast is not None and current_dt_fast >= event_dt:
        # Only trigger rebuild if `event_dt` genuinely exists in durable VALID history
        if not await _has_durable_valid_history_at(payload.user_id, event_dt):
            return
        durable_payloads = await _load_durable_valid_history_payloads(payload.user_id)
    elif payload.signal_status.state == SignalState.VALID:
        durable_payloads = await _load_durable_valid_history_payloads(payload.user_id)
    else:
        durable_payloads = []

    payload_dict: dict[str, Any] = payload.model_dump(mode="json")
    if isinstance(payload.timestamp, datetime):
        payload_dict["timestamp"] = payload.timestamp.isoformat()
    if payload.signal_status.degraded_since:
        payload_dict["signal_status"]["degraded_since"] = (
            payload.signal_status.degraded_since.isoformat()
        )

    resolved_safe_zones = await resolve_db_safe_zones(payload.user_id)
    safe_area_override = resolved_safe_zones.boundary

    loop = asyncio.get_running_loop()
    user_lock = await _get_user_lock(payload.user_id)
    thread_lock = _get_user_thread_lock(payload.user_id)
    try:
        await asyncio.wait_for(user_lock.acquire(), timeout=timeout_sec)
    except asyncio.TimeoutError:
        return

    thread_dispatched = False
    try:
        def _repair() -> None:
            with thread_lock:
                stores = getattr(engine, "last_valid_timestamps", None)
                current_ts = stores.get(payload.user_id) if isinstance(stores, dict) else None
                current_dt = _to_utc_datetime(current_ts)

                if payload.signal_status.state != SignalState.VALID:
                    if current_dt is not None and current_dt >= event_dt:
                        return
                    before_repair = _snapshot_user_ml_state(engine, payload.user_id)
                    try:
                        if safe_area_override is None:
                            engine.predict_telemetry_reading(payload_dict)
                        else:
                            engine.predict_telemetry_reading(payload_dict, safe_area=safe_area_override)
                    except Exception:
                        _restore_user_ml_state(engine, payload.user_id, before_repair)
                        raise
                    return

                if current_dt is not None and current_dt >= event_dt:
                    if _ml_contains_event_ts(engine, payload.user_id, event_dt):
                        return
                    if not durable_payloads:
                        return
                    before_rebuild = _snapshot_user_ml_state(engine, payload.user_id)
                    try:
                        _clear_user_ml_state(engine, payload.user_id)
                        for p_item in durable_payloads:
                            if safe_area_override is None:
                                engine.predict_telemetry_reading(p_item)
                            else:
                                engine.predict_telemetry_reading(p_item, safe_area=safe_area_override)
                    except Exception:
                        _restore_user_ml_state(engine, payload.user_id, before_rebuild)
                        raise
                    return

                # current_dt is None or current_dt < event_dt: replay any durable events > current_dt in order
                before_repair = _snapshot_user_ml_state(engine, payload.user_id)
                try:
                    for buf_attr in ("point_buffers", "trajectory_history_buffers"):
                        buf_map = getattr(engine, buf_attr, None)
                        if isinstance(buf_map, dict) and isinstance(buf_map.get(payload.user_id), list):
                            buf_map[payload.user_id] = [
                                pt
                                for pt in buf_map[payload.user_id]
                                if current_dt is not None
                                and (_to_utc_datetime(pt.get("timestamp")) or current_dt) <= current_dt
                            ]

                    to_replay = [
                        p_item
                        for p_item in durable_payloads
                        if (
                            (_p_dt := _to_utc_datetime(p_item.get("timestamp"))) is not None
                            and (current_dt is None or _p_dt > current_dt)
                            and _p_dt <= event_dt
                        )
                    ]
                    if not any(
                        _to_utc_datetime(p_item.get("timestamp")) == event_dt
                        for p_item in to_replay
                    ):
                        to_replay.append(payload_dict)

                    for p_item in to_replay:
                        if safe_area_override is None:
                            engine.predict_telemetry_reading(p_item)
                        else:
                            engine.predict_telemetry_reading(p_item, safe_area=safe_area_override)
                except Exception:
                    _restore_user_ml_state(engine, payload.user_id, before_repair)
                    raise

        def _worker_repair() -> None:
            try:
                _repair()
            finally:
                loop.call_soon_threadsafe(user_lock.release)

        fut = loop.run_in_executor(None, _worker_repair)
        thread_dispatched = True
        await asyncio.wait_for(asyncio.shield(fut), timeout=timeout_sec)
    except Exception as exc:
        if not thread_dispatched:
            user_lock.release()
        logger.warning(
            f"ML recovery publication failed for user '{payload.user_id}': {exc}",
            exc_info=True,
        )


async def sync_valid_ml_backlog_if_needed(
    user_id: str,
    watermark_ts: datetime | None,
    timeout_sec: float = 1.0,
) -> None:
    """Before staging a new VALID event t2, ensure prior committed DB event(s) <= watermark are in ML."""
    if not is_ml_inference_enabled() or watermark_ts is None:
        return
    wm_dt = _to_utc_datetime(watermark_ts)
    if wm_dt is None:
        return
    try:
        engine = get_inference_engine()
    except Exception:
        return
    current_dt = _to_utc_datetime((getattr(engine, "last_valid_timestamps", None) or {}).get(user_id))
    if current_dt is not None and current_dt >= wm_dt and _ml_contains_event_ts(engine, user_id, wm_dt):
        return

    durable_payloads = await _load_durable_valid_history_payloads(user_id)
    if not durable_payloads:
        return

    resolved_safe_zones = await resolve_db_safe_zones(user_id)
    safe_area_override = resolved_safe_zones.boundary

    loop = asyncio.get_running_loop()
    user_lock = await _get_user_lock(user_id)
    thread_lock = _get_user_thread_lock(user_id)
    try:
        await asyncio.wait_for(user_lock.acquire(), timeout=timeout_sec)
    except asyncio.TimeoutError:
        return

    thread_dispatched = False
    try:
        def _sync() -> None:
            with thread_lock:
                stores = getattr(engine, "last_valid_timestamps", None)
                curr = _to_utc_datetime(stores.get(user_id) if isinstance(stores, dict) else None)
                if curr is not None and curr >= wm_dt and _ml_contains_event_ts(engine, user_id, wm_dt):
                    return
                before_sync = _snapshot_user_ml_state(engine, user_id)
                try:
                    if curr is not None and curr >= wm_dt:
                        _clear_user_ml_state(engine, user_id)
                        replay = durable_payloads
                    else:
                        replay = [
                            p_item
                            for p_item in durable_payloads
                            if (
                                (_p_dt := _to_utc_datetime(p_item.get("timestamp"))) is not None
                                and (curr is None or _p_dt > curr)
                            )
                        ]
                    for p_item in replay:
                        if safe_area_override is None:
                            engine.predict_telemetry_reading(p_item)
                        else:
                            engine.predict_telemetry_reading(p_item, safe_area=safe_area_override)
                except Exception:
                    _restore_user_ml_state(engine, user_id, before_sync)
                    raise

        def _worker_sync() -> None:
            try:
                _sync()
            finally:
                loop.call_soon_threadsafe(user_lock.release)

        fut = loop.run_in_executor(None, _worker_sync)
        thread_dispatched = True
        await asyncio.wait_for(asyncio.shield(fut), timeout=timeout_sec)
    except Exception as exc:
        if not thread_dispatched:
            user_lock.release()
        logger.warning(f"ML backlog sync failed for user '{user_id}': {exc}", exc_info=True)


async def _evaluate_shadow_inference_impl(
    *,
    payload: TelemetryPayload,
    timeout_sec: float,
    stage_only: bool,
) -> tuple[Optional[dict[str, Any]], Optional[StagedMLUpdate]]:
    if not is_ml_inference_enabled():
        return None, None

    try:
        engine = get_inference_engine()
    except Exception as exc:
        logger.warning(
            f"Shadow ML inference engine initialization encountered error for user '{payload.user_id}': {exc}",
            exc_info=True,
        )
        return (
            _error_ml_evaluation(
                "FAILED", "ML inference execution encountered an unexpected error."
            ),
            None,
        )

    loop = asyncio.get_running_loop()
    start_time = loop.time()
    user_lock = await _get_user_lock(payload.user_id)

    # 1. Bounded acquire of user lock to prevent worker queue pileup
    remaining_time = max(0.0, timeout_sec - (loop.time() - start_time))
    try:
        await asyncio.wait_for(user_lock.acquire(), timeout=remaining_time)
    except asyncio.TimeoutError:
        logger.warning(
            f"Shadow ML inference timed out acquiring per-user lock after {timeout_sec}s for '{payload.user_id}'. "
            "A previous inference is still in progress."
        )
        return (
            _error_ml_evaluation(
                "TIMEOUT", "ML inference execution exceeded time limit."
            ),
            None,
        )

    # Lock is held. Worker must release it upon completion, even if coroutine times out.
    thread_dispatched = False
    staged_holder: dict[str, Any] = {}
    try:

        # Prepare telemetry dictionary matching RiskInferenceEngine input schema
        payload_dict: dict[str, Any] = payload.model_dump(mode="json")
        if isinstance(payload.timestamp, datetime):
            payload_dict["timestamp"] = payload.timestamp.isoformat()
        if payload.signal_status.degraded_since:
            payload_dict["signal_status"]["degraded_since"] = (
                payload.signal_status.degraded_since.isoformat()
            )

        # Resolve authoritative safe zones from SQLite before dispatching worker thread.
        resolved_safe_zones = await resolve_db_safe_zones(payload.user_id)
        safe_area_override = resolved_safe_zones.boundary

        thread_lock = _get_user_thread_lock(payload.user_id)

        def _worker() -> dict[str, Any]:
            try:
                with thread_lock:
                    if not stage_only:
                        if safe_area_override is None:
                            return engine.predict_telemetry_reading(payload_dict)
                        return engine.predict_telemetry_reading(
                            payload_dict,
                            safe_area=safe_area_override,
                        )

                    before_state = _snapshot_user_ml_state(engine, payload.user_id)
                    try:
                        if safe_area_override is None:
                            raw_res = engine.predict_telemetry_reading(payload_dict)
                        else:
                            raw_res = engine.predict_telemetry_reading(
                                payload_dict,
                                safe_area=safe_area_override,
                            )
                        after_state = _snapshot_user_ml_state(engine, payload.user_id)
                        staged_holder["before_ts"] = (
                            before_state.get("last_valid_timestamps", (False, None))[1]
                        )
                        staged_holder["after_state"] = after_state
                        return raw_res
                    finally:
                        _restore_user_ml_state(engine, payload.user_id, before_state)
            finally:
                loop.call_soon_threadsafe(user_lock.release)

        fut = loop.run_in_executor(None, _worker)
        thread_dispatched = True

    except Exception as exc:
        if not thread_dispatched:
            user_lock.release()
        logger.warning(
            f"Shadow ML inference preparation encountered error for user '{payload.user_id}': {exc}",
            exc_info=True,
        )
        return (
            _error_ml_evaluation(
                "FAILED", "ML inference execution encountered an unexpected error."
            ),
            None,
        )

    # 2. Wait for worker future with remaining timeout budget, shielded to avoid cancelling thread
    remaining_time = max(0.0, timeout_sec - (loop.time() - start_time))
    try:
        raw_out: dict[str, Any] = await asyncio.wait_for(
            asyncio.shield(fut),
            timeout=remaining_time,
        )

        trigger_st = raw_out.get("trigger_state", {}) or {}
        if not isinstance(trigger_st, dict):
            trigger_st = {}
        metadata = raw_out.get("metadata", {}) or {}
        if not isinstance(metadata, dict):
            metadata = {}

        raw_top_eval_status = raw_out.get("evaluation_status")
        raw_meta_eval_status = metadata.get("evaluation_status")
        raw_eval_status = (
            raw_top_eval_status
            if isinstance(raw_top_eval_status, str) and raw_top_eval_status.strip()
            else raw_meta_eval_status
        )
        trig_status = trigger_st.get("status")
        meta_ev_status = metadata.get("evidence_status")
        frozen_reason = trigger_st.get("frozen_reason")
        cal_prob_raw = trigger_st.get("calibrated_probability")
        parsed_cal_prob = _safe_optional_float(cal_prob_raw, min_val=0.0, max_val=1.0)
        has_invalid_cal_prob = cal_prob_raw is not None and parsed_cal_prob is None
        has_explicit_freshness = (
            "evaluation_status" in raw_out
            or "evaluation_status" in metadata
            or "is_fresh_evaluation" in raw_out
            or "is_carried_forward" in raw_out
        )

        kin_feats = raw_out.get("kinematic_features", {}) if isinstance(raw_out.get("kinematic_features"), dict) else {}
        behavioral_indicator = kin_feats.get("behavioral_indicator")
        behavioral_confidence = kin_feats.get("behavioral_confidence")
        raw_src_window_id = raw_out.get("source_window_id")
        raw_window_id = raw_src_window_id if raw_src_window_id is not None else metadata.get("window_id")
        window_id = raw_window_id if _is_valid_window_id(raw_window_id) else None
        source_segment_id = raw_out.get("source_segment_id") or metadata.get("segment_id")
        source_window_index = (
            raw_out.get("source_window_index")
            if raw_out.get("source_window_index") is not None
            else metadata.get("window_index")
        )
        window_start_time = metadata.get("start_time")
        window_end_time = metadata.get("end_time")
        safe_area_state = raw_out.get("safe_area_state") or raw_out.get("geospatial_context", {}).get("safe_area_state")
        cf_eval_timestamp = (
            raw_out.get("evaluation_timestamp")
            or trigger_st.get("evaluation_timestamp")
            or metadata.get("evaluation_timestamp")
            or window_end_time
        )

        evidence_status = EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        evaluation_status = EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        is_fresh = False
        is_cf = False
        cal_prob: Optional[float] = None
        raw_prob: Optional[float] = None
        ml_risk_score: Optional[float] = None
        ml_risk_tier: Any = None
        evaluation_timestamp: Any = None

        def _extract_valid_scores() -> tuple[float, Optional[float], Optional[float], Any]:
            assert parsed_cal_prob is not None
            return (
                parsed_cal_prob,
                _safe_optional_float(trigger_st.get("raw_probability")),
                _safe_optional_float(raw_out.get("risk_score")),
                raw_out.get("risk_tier"),
            )

        def _clear_provenance() -> None:
            nonlocal window_id, source_segment_id, source_window_index, evaluation_timestamp
            window_id = None
            source_segment_id = None
            source_window_index = None
            evaluation_timestamp = None

        if has_explicit_freshness:
            explicit_fresh = raw_out.get("is_fresh_evaluation")
            explicit_cf = raw_out.get("is_carried_forward")
            has_explicit_eval_status = isinstance(raw_eval_status, str) and bool(raw_eval_status.strip())

            if raw_eval_status == EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value or (
                not has_explicit_eval_status
                and (
                    trig_status == EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value
                    or frozen_reason == "DEGRADED_SIGNAL_PDR_FALLBACK"
                )
            ):
                evidence_status = EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value
                evaluation_status = EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value
                _clear_provenance()
            elif raw_eval_status == EvaluationStatus.ERROR.value or (
                not has_explicit_eval_status and trig_status == EvaluationStatus.ERROR.value
            ):
                return (
                    _error_ml_evaluation(
                        "FAILED", "ML inference execution encountered an unexpected error."
                    ),
                    None,
                )
            elif raw_eval_status == EvaluationStatus.ACCUMULATING_WINDOW.value:
                if explicit_fresh is not True and explicit_cf is not True:
                    evaluation_status = EvaluationStatus.ACCUMULATING_WINDOW.value
                _clear_provenance()
            elif raw_eval_status == EvaluationStatus.INSUFFICIENT_EVIDENCE.value:
                is_legacy_contradicting = (
                    trig_status in (
                        EvaluationStatus.CARRIED_FORWARD.value,
                        EvaluationStatus.WINDOW_EVALUATED.value,
                        "EVALUATED",
                    )
                    or bool(trigger_st.get("carried_forward"))
                    or meta_ev_status in (
                        EvaluationStatus.CARRIED_FORWARD.value,
                        EvaluationStatus.WINDOW_EVALUATED.value,
                        "EVALUATED",
                    )
                )
                has_modern_non_eval_provenance = (
                    _is_valid_window_id(raw_src_window_id)
                    and not has_invalid_cal_prob
                    and explicit_fresh is not True
                    and explicit_cf is not True
                    and not is_legacy_contradicting
                )
                if has_modern_non_eval_provenance:
                    window_id = raw_src_window_id
                    source_segment_id = (
                        raw_out.get("source_segment_id")
                        if "source_segment_id" in raw_out
                        else metadata.get("segment_id")
                    )
                    source_window_index = (
                        raw_out.get("source_window_index")
                        if raw_out.get("source_window_index") is not None
                        else metadata.get("window_index")
                    )
                    evaluation_timestamp = raw_out.get("evaluation_timestamp")
                else:
                    _clear_provenance()
            elif (
                (
                    raw_eval_status == EvaluationStatus.CARRIED_FORWARD.value
                    or (not has_explicit_eval_status and explicit_cf is True)
                )
                and explicit_cf is not False
                and explicit_fresh is not True
                and parsed_cal_prob is not None
                and window_id is not None
            ):
                evidence_status = EvaluationStatus.CARRIED_FORWARD.value
                evaluation_status = EvaluationStatus.CARRIED_FORWARD.value
                is_cf = True
                cal_prob, raw_prob, ml_risk_score, ml_risk_tier = _extract_valid_scores()
                evaluation_timestamp = cf_eval_timestamp
            elif (
                raw_eval_status == EvaluationStatus.WINDOW_EVALUATED.value
                and explicit_fresh is True
                and explicit_cf is not True
                and parsed_cal_prob is not None
            ):
                evidence_status = EvaluationStatus.WINDOW_EVALUATED.value
                evaluation_status = EvaluationStatus.WINDOW_EVALUATED.value
                is_fresh = True
                cal_prob, raw_prob, ml_risk_score, ml_risk_tier = _extract_valid_scores()
                evaluation_timestamp = (
                    raw_out.get("evaluation_timestamp")
                    or window_end_time
                    or raw_out.get("timestamp")
                )
            else:
                _clear_provenance()
        else:
            # Validated legacy fallback strictly for pre-contract / mock payloads lacking explicit freshness fields
            is_legacy_degraded = frozen_reason == "DEGRADED_SIGNAL_PDR_FALLBACK"
            is_legacy_accumulating = trig_status == EvaluationStatus.ACCUMULATING_WINDOW.value
            is_legacy_error = trig_status == EvaluationStatus.ERROR.value or meta_ev_status == EvaluationStatus.ERROR.value
            is_legacy_insufficient = (
                is_legacy_accumulating
                or trig_status in (
                    EvaluationStatus.INSUFFICIENT_EVIDENCE.value,
                    "IGNORED_DUPLICATE_TIMESTAMP",
                    "IGNORED_OUT_OF_ORDER_TIMESTAMP",
                    "INVALID_SIGNAL_STATE",
                    "INVALID_IMU_METRICS",
                    "INVALID_TIMESTAMP",
                    "MISSING_OR_INVALID_COORDINATES",
                    "INVALID_SENSOR_METRICS",
                )
                or meta_ev_status == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
                or parsed_cal_prob is None
            )
            is_legacy_cf = (
                trig_status == EvaluationStatus.CARRIED_FORWARD.value
                or meta_ev_status == EvaluationStatus.CARRIED_FORWARD.value
            )
            if is_legacy_degraded:
                evidence_status = EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value
                evaluation_status = EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value
                _clear_provenance()
            elif is_legacy_error:
                return (
                    _error_ml_evaluation(
                        "FAILED", "ML inference execution encountered an unexpected error."
                    ),
                    None,
                )
            elif not is_legacy_insufficient and is_legacy_cf and window_id is not None:
                evidence_status = EvaluationStatus.CARRIED_FORWARD.value
                evaluation_status = EvaluationStatus.CARRIED_FORWARD.value
                is_cf = True
                cal_prob, raw_prob, ml_risk_score, ml_risk_tier = _extract_valid_scores()
                evaluation_timestamp = cf_eval_timestamp
            elif (
                not is_legacy_insufficient
                and not is_legacy_cf
                and trig_status in (
                    "EVALUATED",
                    EvaluationStatus.WINDOW_EVALUATED.value,
                    None,
                )
            ):
                evidence_status = EvaluationStatus.WINDOW_EVALUATED.value
                evaluation_status = EvaluationStatus.WINDOW_EVALUATED.value
                is_fresh = True
                cal_prob, raw_prob, ml_risk_score, ml_risk_tier = _extract_valid_scores()
                evaluation_timestamp = window_end_time or raw_out.get("timestamp")
            else:
                evaluation_status = (
                    EvaluationStatus.ACCUMULATING_WINDOW.value
                    if is_legacy_accumulating
                    else EvaluationStatus.INSUFFICIENT_EVIDENCE.value
                )
                _clear_provenance()

        parsed_eval = {
            "engine_status": "ACTIVE",
            "evidence_status": evidence_status,
            "evaluation_status": evaluation_status,
            "is_fresh_evaluation": is_fresh,
            "is_carried_forward": is_cf,
            "calibrated_probability": cal_prob,
            "raw_probability": raw_prob,
            "ml_risk_score": ml_risk_score,
            "ml_risk_tier": ml_risk_tier,
            "decision_state": raw_out.get("decision_state"),
            "display_state": raw_out.get("display_state"),
            "reason": raw_out.get("human_readable_reason"),
            "rejection_reason": trigger_st.get("reason") if evaluation_status == EvaluationStatus.INSUFFICIENT_EVIDENCE.value else None,
            "trigger_state": trigger_st,
            "explainability": raw_out.get("explainability"),
            "location": raw_out.get("location"),
            "loop_evidence": raw_out.get("loop_evidence"),
            "heart_rate_evidence": raw_out.get("heart_rate_evidence"),
            "decision": raw_out.get("decision"),
            "behavioral_indicator": behavioral_indicator,
            "behavioral_confidence": behavioral_confidence,
            "window_id": window_id,
            "source_window_id": window_id,
            "source_segment_id": source_segment_id,
            "source_window_index": source_window_index,
            "evaluation_timestamp": evaluation_timestamp,
            "current_telemetry_timestamp": payload_dict.get("timestamp") or raw_out.get("timestamp"),
            "window_start_time": window_start_time,
            "window_end_time": window_end_time,
            "active_window_progress": raw_out.get("active_window_progress") or {
                "segment_id": metadata.get("active_segment_id"),
                "window_index": metadata.get("active_window_index"),
                "points_accumulated": metadata.get("points_accumulated", kin_feats.get("points_accumulated")),
                "buffer_duration_sec": metadata.get("buffer_duration_sec", kin_feats.get("buffer_duration_sec")),
            },
            "safe_area_state": safe_area_state,
            "safe_zone_source": resolved_safe_zones.source,
            "safe_zone_error": resolved_safe_zones.error,
            "kinematic_features": kin_feats,
        }

        staged_obj: Optional[StagedMLUpdate] = None
        if stage_only and "after_state" in staged_holder:
            event_dt = _to_utc_datetime(payload.timestamp)
            if event_dt is None:
                event_dt = datetime.now(timezone.utc)
            before_ts = staged_holder.get("before_ts")
            before_dt = _to_utc_datetime(before_ts)
            trig_reason = trigger_st.get("status")
            is_ml_ignored = trig_reason in (
                "IGNORED_DUPLICATE_TIMESTAMP",
                "IGNORED_OUT_OF_ORDER_TIMESTAMP",
                "INVALID_SIGNAL_STATE",
                "INVALID_IMU_METRICS",
                "INVALID_TIMESTAMP",
                "MISSING_OR_INVALID_COORDINATES",
                "INVALID_SENSOR_METRICS",
            )
            if not is_ml_ignored and (before_dt is None or event_dt > before_dt):
                staged_obj = StagedMLUpdate(
                    user_id=payload.user_id,
                    event_ts=event_dt,
                    expected_last_ts=before_ts,
                    after_state=staged_holder["after_state"],
                    payload_dict=payload_dict,
                    safe_area=safe_area_override,
                    engine=engine,
                )

        return parsed_eval, staged_obj

    except asyncio.TimeoutError:
        logger.warning(
            f"Shadow ML inference execution timed out after {timeout_sec}s for user '{payload.user_id}'. "
            "Worker thread will finish in background without allowing overlapping inferences."
        )
        return (
            _error_ml_evaluation(
                "TIMEOUT", "ML inference execution exceeded time limit."
            ),
            None,
        )
    except Exception as exc:
        logger.warning(
            f"Shadow ML inference encountered error for user '{payload.user_id}': {exc}",
            exc_info=True,
        )
        return (
            _error_ml_evaluation(
                "FAILED", "ML inference execution encountered an unexpected error."
            ),
            None,
        )


async def process_telemetry(payload: TelemetryPayload) -> RiskScoreOutput:
    """Process incoming TelemetryPayload and return schema-valid RiskScoreOutput.

    Retained for backward compatibility with existing tests and callers.
    """
    engine = get_inference_engine()

    payload_dict = payload.model_dump(mode="json")
    if isinstance(payload.timestamp, datetime):
        payload_dict["timestamp"] = payload.timestamp.isoformat()
    if payload.signal_status.degraded_since:
        payload_dict["signal_status"]["degraded_since"] = (
            payload.signal_status.degraded_since.isoformat()
        )

    raw_output = engine.predict_telemetry_reading(payload_dict)

    risk_output = RiskScoreOutput(
        user_id=raw_output["user_id"],
        timestamp=raw_output["timestamp"],
        risk_tier=raw_output["risk_tier"],
        risk_score=raw_output["risk_score"],
        polling_tier=raw_output["polling_tier"],
        predicted_lead_time_sec=raw_output.get("predicted_lead_time_sec"),
        battery_override_active=raw_output.get("battery_override_active", False),
        location=raw_output.get("location"),
    )

    try:
        await push_risk_update(payload.user_id, risk_output.model_dump(mode="json"))
    except Exception as exc:
        logger.debug(f"WebSocket broadcast skipped or failed: {exc}")

    return risk_output
