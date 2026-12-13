"""
Telemetry ingestion endpoint. Client (mobile app / simulator) POSTs here
on every GPS/sensor reading per shared/schema.json TelemetryPayload.
"""
from copy import copy
from datetime import datetime, timezone
import asyncio
import inspect
import json
import logging
import threading
from uuid import uuid4
import weakref

from fastapi import APIRouter, HTTPException, Request
from sqlalchemy import select, update

from app.db import (
    AlertRecordRow,
    ConsentRecordRow,
    PDRStateRow,
    RiskScoreHistoryRow,
    async_session,
    save_risk_history,
    save_wearable_reading,
)

from app.models import (
    AlertRecord,
    AlertStatus,
    PDRTierState,
    PollingInstruction,
    PollingMode,
    RiskScoreOutput,
    RiskTier,
    SignalState,
    TelemetryPayload,
)
try:
    from app.config import is_behavioral_risk_escalation_enabled
except ImportError:
    def is_behavioral_risk_escalation_enabled() -> bool:
        import os
        return os.getenv("ENABLE_BEHAVIORAL_RISK_ESCALATION", "true").lower() in ("1", "true", "yes")
from app.config import is_auth_required
from app.routers.consent import is_consented
from app.services.auth_service import authenticate_telemetry_caller, enforce_https_request
from app.services.rate_limiter import check_telemetry_rate_limit
from app.services.geospatial import location_to_h3_cell
from app.services.telemetry_monitor import (
    TELEMETRY_SILENCE_THRESHOLD_SECONDS,
    get_patient_op_lock,
    resolve_telemetry_silence_in_session,
)
from app.services.inference_service import (
    commit_staged_ml_update,
    ensure_ml_published_if_needed,
    evaluate_shadow_inference as _default_evaluate_shadow_inference,
    evaluate_shadow_inference_staged,
    sync_valid_ml_backlog_if_needed,
)
evaluate_shadow_inference = _default_evaluate_shadow_inference
from app.services.mock_risk_engine import MockRiskScoreOutput, TopFeature, compute_risk
from app.state_machines.battery_pulse import compute_polling_instruction
from app.state_machines.behavioral_escalation import (
    _state_lock as _behavioral_state_lock,
    _user_states as _behavioral_user_states,
    evaluate_behavioral_escalation,
    get_or_create_behavioral_state,
)
from app.state_machines.dismissal_quarantine import get_or_create_cell_state
from app.state_machines.pdr_hysteresis import PDRState, PDRTier, get_or_create_state, save_state

from app.state_machines import (
    geofence_boundary as _geofence_boundary_mod,
    group_separation as _group_separation_mod,
    loop_lifecycle as _loop_lifecycle_mod,
)
from app.state_machines.geofence_boundary import evaluate_patient_geofence_boundaries
from app.state_machines.loop_lifecycle import evaluate_loop_alert_lifecycle
from app.state_machines.group_separation import evaluate_group_separation

from app.websocket.risk_stream import (
    push_alert_update as _default_push_alert_update,
    push_risk_update,
)
push_alert_update = _default_push_alert_update


router = APIRouter()
logger = logging.getLogger(__name__)
_BEHAVIORAL_ESCALATION_ZONE_ID = "behavioral_escalation"
_GPS_DEGRADATION_ZONE_ID = "gps_degradation"
# 15-minute GPS blind-spot limit documented in docs/limitations.md and pdr_hysteresis.py
_GPS_BLIND_SPOT_MAX_SECONDS = 900.0
_GPS_ACCURACY_LIMIT_M = _geofence_boundary_mod.DEFAULT_GEOFENCE_CONFIG.max_horizontal_accuracy_m

_loop_stream_locks: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop,
    dict[tuple[str, str, datetime], asyncio.Lock],
] = weakref.WeakKeyDictionary()
_loop_locks_guard = threading.Lock()


def _normalize_utc(value: datetime | None) -> datetime | None:
    """Normalize naive or offset datetimes consistently to UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _get_stream_event_lock(
    user_id: str,
    signal_state: str,
    event_ts: datetime,
) -> asyncio.Lock:
    """Return an asyncio.Lock bound to the running event loop for a telemetry key."""
    loop = asyncio.get_running_loop()
    key = (user_id, signal_state, event_ts)
    with _loop_locks_guard:
        loop_map = _loop_stream_locks.get(loop)
        if loop_map is None:
            loop_map = {}
            _loop_stream_locks[loop] = loop_map
        lock = loop_map.get(key)
        if lock is None:
            lock = asyncio.Lock()
            loop_map[key] = lock
        return lock


def _stream_columns(signal_state: str) -> tuple[str, str]:
    """Map telemetry signal stream to its persisted ConsentRecordRow watermark columns."""
    if signal_state == SignalState.DEGRADED_SIGNAL.value:
        return ("last_degraded_evaluated_at", "last_degraded_output_json")
    return ("last_valid_evaluated_at", "last_valid_output_json")


def _attach_live_metrics(risk_output: RiskScoreOutput, payload: TelemetryPayload) -> None:
    """Attach optional wearable, sensor, and indoor metadata to risk_output for downstream consumers."""
    wearable_m = getattr(payload, "wearable_metrics", None)
    if wearable_m is not None and hasattr(risk_output, "wearable_metrics"):
        risk_output.wearable_metrics = wearable_m
    if getattr(payload, "sensor_metrics", None) is not None and hasattr(risk_output, "sensor_metrics"):
        risk_output.sensor_metrics = payload.sensor_metrics
    indoor_ctx = getattr(payload, "indoor_context", None)
    if indoor_ctx is not None and hasattr(risk_output, "indoor_context"):
        risk_output.indoor_context = indoor_ctx


def _deserialize_risk_output(raw_json: str) -> RiskScoreOutput:
    """Rehydrate a persisted RiskScoreOutput/MockRiskScoreOutput JSON payload deterministically."""
    try:
        return MockRiskScoreOutput.model_validate_json(raw_json)
    except Exception:
        return RiskScoreOutput.model_validate_json(raw_json)


async def _call_supported(fn, /, *args, **kwargs):
    """Invoke `fn` passing only keyword arguments accepted by its signature."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return await fn(*args, **kwargs)

    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_var_kw:
        return await fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return await fn(*args, **filtered)


def _snapshot_behavioral_state(user_id: str):
    """Capture an isolated snapshot of in-memory BehavioralEscalationState for rollback on tx abort."""
    with _behavioral_state_lock:
        existing = _behavioral_user_states.get(user_id)
        return (existing is not None, copy(existing) if existing is not None else None)


def _restore_behavioral_state(user_id: str, snapshot) -> None:
    """Restore in-memory BehavioralEscalationState if the surrounding DB transaction fails."""
    existed, state_copy = snapshot
    with _behavioral_state_lock:
        if existed and state_copy is not None:
            _behavioral_user_states[user_id] = state_copy
        else:
            _behavioral_user_states.pop(user_id, None)


def _apply_behavioral_escalation_to_output(
    risk_output: RiskScoreOutput,
    payload: TelemetryPayload,
    ml_eval: dict | None,
) -> None:
    """Evaluate behavioral escalation bridge and apply additive risk/explainability clamps."""
    if not is_behavioral_risk_escalation_enabled():
        return
    escalated, reason = evaluate_behavioral_escalation(payload, ml_eval)
    if not escalated:
        return

    b_state = get_or_create_behavioral_state(payload.user_id)
    target_tier = getattr(b_state, "target_tier", RiskTier.SUSPICIOUS) or RiskTier.SUSPICIOUS
    target_score = getattr(b_state, "target_score", 65.0) or 65.0

    if target_tier == RiskTier.CRITICAL:
        risk_output.risk_tier = RiskTier.CRITICAL
        risk_output.risk_score = max(risk_output.risk_score, target_score)
        risk_output.polling_tier = max(risk_output.polling_tier, 3)
    elif risk_output.risk_tier in (RiskTier.QUIESCENT, RiskTier.NORMAL_TRANSIT):
        risk_output.risk_tier = RiskTier.SUSPICIOUS
        risk_output.risk_score = max(risk_output.risk_score, target_score)
        risk_output.polling_tier = max(risk_output.polling_tier, 2)

    if risk_output.predicted_lead_time_sec is None:
        risk_output.predicted_lead_time_sec = round(
            max(240.0, 900.0 - (risk_output.risk_score - 65.0) * 15.0), 1
        )

    battery_pct = payload.sensor_metrics.battery_pct
    polling_inst_dc = compute_polling_instruction(risk_output.risk_tier.value, battery_pct)
    risk_output.battery_override_active = polling_inst_dc.mode != "CONTINUOUS"
    risk_output.polling_instruction = PollingInstruction(
        mode=PollingMode(polling_inst_dc.mode),
        burst_seconds=polling_inst_dc.burst_seconds,
        burst_hz=polling_inst_dc.burst_hz,
        sleep_seconds=polling_inst_dc.sleep_seconds,
    )

    if hasattr(risk_output, "explainability") and risk_output.explainability:
        top_feats = getattr(risk_output.explainability, "top_features", None)
        if isinstance(top_feats, list):
            if not any(f.feature == "behavioral_trajectory_anomaly" for f in top_feats):
                top_feats.insert(
                    0,
                    TopFeature(
                        feature="behavioral_trajectory_anomaly",
                        shap_value=0.45,
                        human_readable=reason or "Sustained anomalous movement pattern detected.",
                    ),
                )
            if (
                getattr(b_state, "is_hr_corroborated", False)
                and not any(f.feature == "physiological_arousal_corroboration" for f in top_feats)
            ):
                hr_detail = getattr(b_state, "hr_corroboration_detail", "")
                top_feats.insert(
                    1,
                    TopFeature(
                        feature="physiological_arousal_corroboration",
                        shap_value=0.35,
                        human_readable=hr_detail or "Concomitant physiological arousal relative to baseline.",
                    ),
                )


async def _classify_stream_event(
    user_id: str,
    signal_state: str,
    event_ts: datetime,
) -> tuple[bool, str, str | None, datetime | None]:
    """
    Compare `event_ts` against the persisted high-water mark for `(user_id, signal_state)`.
    Returns `(consent_row_exists, status, stored_output_json, watermark)` where `status` is one of
    `'ACCEPT'`, `'DUPLICATE'`, or `'OUT_OF_ORDER'`.
    """
    ts_col_name, out_col_name = _stream_columns(signal_state)
    async with async_session() as session:
        row = (
            await session.execute(
                select(ConsentRecordRow).where(ConsentRecordRow.user_id == user_id)
            )
        ).scalar_one_or_none()
    if row is None:
        return False, "ACCEPT", None, None

    watermark = _normalize_utc(getattr(row, ts_col_name, None))
    stored_json = getattr(row, out_col_name, None)
    if watermark is None:
        return True, "ACCEPT", stored_json, None
    if event_ts == watermark:
        return True, "DUPLICATE", stored_json, watermark
    if event_ts < watermark:
        return True, "OUT_OF_ORDER", stored_json, watermark
    return True, "ACCEPT", stored_json, watermark


async def _evaluate_stateless_held_output(
    payload: TelemetryPayload,
    grid_cell_id: str,
    cell_state=None,
) -> RiskScoreOutput:
    """
    Compute a deterministic, side-effect-free RiskScoreOutput for rejected/out-of-order
    telemetry using read-only dismissal and held PDR state.
    """
    if cell_state is None:
        cell_state = await get_or_create_cell_state(grid_cell_id)
    pdr_tier = None
    if payload.signal_status.state == SignalState.DEGRADED_SIGNAL:
        pdr_state = await get_or_create_state(payload.user_id)
        pdr_tier = PDRTierState(pdr_state.tier.value)

    risk_output = compute_risk(payload, pdr_tier, cell_dismissal_state=cell_state)
    _attach_live_metrics(risk_output, payload)
    risk_output.signal_state = payload.signal_status.state
    return risk_output


def _alert_row_to_ws_dict(alert_row: AlertRecordRow) -> dict:
    """Serialize an AlertRecordRow for WebSocket /ws/alerts delivery."""
    dismissal = None
    if alert_row.dismissed_at is not None:
        dismissal = {
            "dismissed_at": _normalize_utc(alert_row.dismissed_at) or alert_row.dismissed_at,
            "decay_clock_start": _normalize_utc(alert_row.dismissal_decay_clock_start)
            or _normalize_utc(alert_row.dismissed_at)
            or alert_row.dismissed_at,
            "dismissal_count_in_window": min(int(alert_row.dismissal_count_in_window or 0), 3),
        }
    alert_record = AlertRecord(
        alert_id=alert_row.alert_id,
        user_id=alert_row.user_id,
        grid_cell_id=alert_row.grid_cell_id,
        timestamp=_normalize_utc(alert_row.timestamp) or alert_row.timestamp,
        alert_tier=alert_row.alert_tier,
        status=AlertStatus(alert_row.status),
        dismissal=dismissal,
        zone_id=getattr(alert_row, "zone_id", None),
        acknowledged_at=_normalize_utc(getattr(alert_row, "acknowledged_at", None)),
        acknowledged_by=getattr(alert_row, "acknowledged_by", None),
        escalated_at=_normalize_utc(getattr(alert_row, "escalated_at", None)),
        escalated_by=getattr(alert_row, "escalated_by", None),
    )
    return alert_record.model_dump(mode="json")


async def _update_active_behavioral_alert(
    session,
    beh_alert: AlertRecordRow,
    b_state,
    grid_cell_id: str,
    event_ts: datetime,
    alert_tier_num: int,
) -> tuple[bool, dict | None]:
    """Conditionally update an active (PENDING/ACKNOWLEDGED/ESCALATED) behavioral_escalation alert without reverting status."""
    existing_ts = _normalize_utc(beh_alert.timestamp) or event_ts
    next_ts = event_ts if event_ts >= existing_ts else existing_ts
    next_tier = max(beh_alert.alert_tier, alert_tier_num)
    upd_res = await session.execute(
        update(AlertRecordRow)
        .where(
            AlertRecordRow.alert_id == beh_alert.alert_id,
            AlertRecordRow.status.in_([
                AlertStatus.PENDING.value,
                AlertStatus.ACKNOWLEDGED.value,
                AlertStatus.ESCALATED.value,
            ]),
        )
        .values(
            grid_cell_id=grid_cell_id,
            timestamp=next_ts,
            alert_tier=next_tier,
        )
    )
    refreshed = (
        await session.execute(
            select(AlertRecordRow)
            .where(AlertRecordRow.alert_id == beh_alert.alert_id)
            .execution_options(populate_existing=True)
        )
    ).scalar_one()
    b_state.active_alert_id = refreshed.alert_id
    if upd_res.rowcount == 1:
        return True, _alert_row_to_ws_dict(refreshed)
    return False, None


async def _manage_behavioral_alert_in_session(
    session,
    payload: TelemetryPayload,
    event_ts: datetime,
    grid_cell_id: str,
    risk_output: RiskScoreOutput,
    baseline_risk_tier: RiskTier,
) -> tuple[bool, dict | None]:
    """
    Manage lifecycle of a behavioral_escalation alert within the caller's atomic DB transaction:
    - Creates or updates a single active PENDING behavioral_escalation alert across H3 cells.
    - Preserves DISMISSED_SAFE across the uninterrupted escalation episode without recreating duplicates.
    - Auto-resolves PENDING (never DISMISSED_SAFE) on confirmed behavioral recovery unless
      another active operational condition (baseline SUSPICIOUS/CRITICAL) still requires it.
    """
    b_state = get_or_create_behavioral_state(payload.user_id)
    baseline_escalated = baseline_risk_tier in (RiskTier.SUSPICIOUS, RiskTier.CRITICAL)

    beh_alert = None
    if b_state.active_alert_id:
        beh_alert = (
            await session.execute(
                select(AlertRecordRow).where(
                    AlertRecordRow.alert_id == b_state.active_alert_id,
                    AlertRecordRow.user_id == payload.user_id,
                )
            )
        ).scalar_one_or_none()
    if beh_alert is None:
        beh_alert = (
            await session.execute(
                select(AlertRecordRow)
                .where(
                    AlertRecordRow.user_id == payload.user_id,
                    AlertRecordRow.zone_id == _BEHAVIORAL_ESCALATION_ZONE_ID,
                    AlertRecordRow.status.in_([
                        AlertStatus.PENDING.value,
                        AlertStatus.ACKNOWLEDGED.value,
                        AlertStatus.ESCALATED.value,
                    ]),
                )
                .order_by(
                    AlertRecordRow.alert_tier.desc(),
                    AlertRecordRow.timestamp.desc(),
                    AlertRecordRow.alert_id.asc(),
                )
            )
        ).scalars().first()
    if beh_alert is None and b_state.is_escalated:
        # Preserve single-alert-per-cell deduplication when another active alert
        # (e.g. loop_detection or geofence breach) already covers this H3 cell.
        beh_alert = (
            await session.execute(
                select(AlertRecordRow)
                .where(
                    AlertRecordRow.user_id == payload.user_id,
                    AlertRecordRow.grid_cell_id == grid_cell_id,
                    (AlertRecordRow.zone_id.is_(None)) | (AlertRecordRow.zone_id != "sos_emergency"),
                    AlertRecordRow.status.in_([
                        AlertStatus.PENDING.value,
                        AlertStatus.ACKNOWLEDGED.value,
                        AlertStatus.ESCALATED.value,
                    ]),
                )
                .order_by(
                    AlertRecordRow.zone_id.is_(None).desc(),
                    AlertRecordRow.alert_tier.desc(),
                    AlertRecordRow.timestamp.desc(),
                    AlertRecordRow.alert_id.asc(),
                )
            )
        ).scalars().first()

    if b_state.is_escalated:
        alert_tier_num = 3 if risk_output.risk_tier == RiskTier.CRITICAL else 2
        if beh_alert is not None and beh_alert.status == AlertStatus.DISMISSED_SAFE.value:
            b_state.active_alert_id = beh_alert.alert_id
            return False, None

        if beh_alert is not None and beh_alert.status in (
            AlertStatus.PENDING.value,
            AlertStatus.ACKNOWLEDGED.value,
            AlertStatus.ESCALATED.value,
        ):
            return await _update_active_behavioral_alert(
                session, beh_alert, b_state, grid_cell_id, event_ts, alert_tier_num
            )

        new_alert = AlertRecordRow(
            alert_id=uuid4().hex,
            user_id=payload.user_id,
            grid_cell_id=grid_cell_id,
            timestamp=event_ts,
            alert_tier=alert_tier_num,
            status=AlertStatus.PENDING.value,
            zone_id=_BEHAVIORAL_ESCALATION_ZONE_ID,
        )
        session.add(new_alert)
        await session.flush()
        b_state.active_alert_id = new_alert.alert_id
        return True, _alert_row_to_ws_dict(new_alert)

    if b_state.recovery_confirmed:
        # Behavioral recovery can only auto-resolve alerts owned by behavioral_escalation;
        # alerts owned by loop_detection / geofence / group_separation / operational rules stay governed by them.
        owns_alert = (
            beh_alert is not None
            and getattr(beh_alert, "zone_id", None) == _BEHAVIORAL_ESCALATION_ZONE_ID
        )
        if not owns_alert:
            b_state.active_alert_id = None
            b_state.recovery_confirmed = False
            return False, None

        if baseline_escalated:
            if beh_alert.status in (
                AlertStatus.PENDING.value,
                AlertStatus.ACKNOWLEDGED.value,
                AlertStatus.ESCALATED.value,
            ):
                base_tier_num = 3 if baseline_risk_tier == RiskTier.CRITICAL else 2
                return await _update_active_behavioral_alert(
                    session, beh_alert, b_state, grid_cell_id, event_ts, base_tier_num
                )
            b_state.active_alert_id = None
            b_state.recovery_confirmed = False
            return False, None

        ws_dict = None
        if beh_alert.status == AlertStatus.PENDING.value:
            existing_ts = _normalize_utc(beh_alert.timestamp) or event_ts
            resolved_ts = event_ts if event_ts >= existing_ts else existing_ts
            res_upd = await session.execute(
                update(AlertRecordRow)
                .where(
                    AlertRecordRow.alert_id == beh_alert.alert_id,
                    AlertRecordRow.status == AlertStatus.PENDING.value,
                )
                .values(
                    status=AlertStatus.AUTO_RESOLVED.value,
                    timestamp=resolved_ts,
                )
            )
            if res_upd.rowcount == 1:
                resolved_row = (
                    await session.execute(
                        select(AlertRecordRow)
                        .where(AlertRecordRow.alert_id == beh_alert.alert_id)
                        .execution_options(populate_existing=True)
                    )
                ).scalar_one()
                ws_dict = _alert_row_to_ws_dict(resolved_row)
        b_state.active_alert_id = None
        b_state.recovery_confirmed = False
        return False, ws_dict

    return False, None


def _compute_persisted_gps_degradation(
    consent_row: ConsentRecordRow | None,
    payload: TelemetryPayload,
    event_ts: datetime,
    *,
    is_degraded_signal: bool,
    is_inaccurate_gps: bool,
) -> tuple[datetime | None, float, bool]:
    """
    Derive `(next_gps_degraded_since, duration_sec, stale_pre_recovery_degraded)` solely from
    persisted `ConsentRecordRow` timestamps (single source of truth, zero history scan).
    """
    existing_deg_since = _normalize_utc(getattr(consent_row, "gps_degraded_since", None)) if consent_row else None
    last_valid_ts = _normalize_utc(getattr(consent_row, "last_valid_evaluated_at", None)) if consent_row else None
    last_deg_ts = _normalize_utc(getattr(consent_row, "last_degraded_evaluated_at", None)) if consent_row else None

    if is_degraded_signal:
        if last_valid_ts is not None and event_ts < last_valid_ts and existing_deg_since is None:
            return None, 0.0, True
        payload_since = _normalize_utc(getattr(payload.signal_status, "degraded_since", None))
        if payload_since is not None and payload_since <= event_ts:
            if existing_deg_since is None and last_valid_ts is not None and payload_since < last_valid_ts:
                candidate = last_valid_ts
            else:
                candidate = payload_since
        else:
            candidate = existing_deg_since or event_ts
        next_since = min(existing_deg_since, candidate) if existing_deg_since is not None else candidate
        return next_since, max(0.0, (event_ts - next_since).total_seconds()), False

    if is_inaccurate_gps:
        next_since = min(existing_deg_since, event_ts) if existing_deg_since is not None else event_ts
        return next_since, max(0.0, (event_ts - next_since).total_seconds()), False

    # Reliable VALID telemetry (accuracy <= 25m): preserve active degradation if older than last DEGRADED_SIGNAL
    if last_deg_ts is not None and event_ts < last_deg_ts:
        dur = max(0.0, (last_deg_ts - existing_deg_since).total_seconds()) if existing_deg_since else 0.0
        return existing_deg_since, dur, False
    return None, 0.0, False


async def _manage_gps_degradation_alert_in_session(
    session,
    payload: TelemetryPayload,
    event_ts: datetime,
    grid_cell_id: str,
    *,
    is_degraded_signal: bool,
    is_inaccurate_gps: bool,
    pdr_tier: PDRTierState | None,
    gps_degraded_since: datetime | None,
    gps_degraded_duration_sec: float,
    stale_pre_recovery: bool,
) -> tuple[bool, dict | None]:
    """
    Create/update/auto-resolve a single Tier-2 `gps_degradation` alert for prolonged blind spots
    (>= 15 min) or UNTRACKED_DISPLACEMENT PDR, preserving DISMISSED_SAFE during uninterrupted outages.
    """
    is_unreliable = is_degraded_signal or is_inaccurate_gps
    should_alert = (
        not stale_pre_recovery
        and (
            pdr_tier == PDRTierState.UNTRACKED_DISPLACEMENT
            or (is_unreliable and gps_degraded_duration_sec >= _GPS_BLIND_SPOT_MAX_SECONDS)
        )
    )

    pending_alert = (
        await session.execute(
            select(AlertRecordRow)
            .where(
                AlertRecordRow.user_id == payload.user_id,
                AlertRecordRow.zone_id == _GPS_DEGRADATION_ZONE_ID,
                AlertRecordRow.status.in_([
                    AlertStatus.PENDING.value,
                    AlertStatus.ACKNOWLEDGED.value,
                    AlertStatus.ESCALATED.value,
                ]),
            )
            .order_by(AlertRecordRow.timestamp.desc(), AlertRecordRow.alert_id.asc())
        )
    ).scalars().first()

    if not is_unreliable:
        if pending_alert is None or pending_alert.status != AlertStatus.PENDING.value:
            return False, None
        alert_ts = _normalize_utc(pending_alert.timestamp) or event_ts
        last_deg_ts = _normalize_utc(
            (
                await session.execute(
                    select(ConsentRecordRow.last_degraded_evaluated_at).where(
                        ConsentRecordRow.user_id == payload.user_id
                    )
                )
            ).scalar_one_or_none()
        )
        # Do not let out-of-order pre-degradation VALID telemetry auto-resolve a newer blind-spot alert
        if event_ts < alert_ts or (last_deg_ts is not None and event_ts < last_deg_ts):
            return False, None

        upd = await session.execute(
            update(AlertRecordRow)
            .where(
                AlertRecordRow.alert_id == pending_alert.alert_id,
                AlertRecordRow.status == AlertStatus.PENDING.value,
            )
            .values(
                status=AlertStatus.AUTO_RESOLVED.value,
                timestamp=event_ts,
            )
        )
        if upd.rowcount == 1:
            resolved_row = (
                await session.execute(
                    select(AlertRecordRow)
                    .where(AlertRecordRow.alert_id == pending_alert.alert_id)
                    .execution_options(populate_existing=True)
                )
            ).scalar_one()
            return False, _alert_row_to_ws_dict(resolved_row)
        return False, None

    if not should_alert:
        return False, None

    if pending_alert is not None:
        existing_ts = _normalize_utc(pending_alert.timestamp) or event_ts
        next_ts = event_ts if event_ts >= existing_ts else existing_ts
        await session.execute(
            update(AlertRecordRow)
            .where(
                AlertRecordRow.alert_id == pending_alert.alert_id,
                AlertRecordRow.status.in_([
                    AlertStatus.PENDING.value,
                    AlertStatus.ACKNOWLEDGED.value,
                    AlertStatus.ESCALATED.value,
                ]),
            )
            .values(grid_cell_id=grid_cell_id, timestamp=next_ts)
        )
        refreshed = (
            await session.execute(
                select(AlertRecordRow)
                .where(AlertRecordRow.alert_id == pending_alert.alert_id)
                .execution_options(populate_existing=True)
            )
        ).scalar_one()
        return True, _alert_row_to_ws_dict(refreshed)

    # Preserve DISMISSED_SAFE within the same uninterrupted degradation episode via persisted `gps_degraded_since`
    dismissed_alert = (
        await session.execute(
            select(AlertRecordRow)
            .where(
                AlertRecordRow.user_id == payload.user_id,
                AlertRecordRow.zone_id == _GPS_DEGRADATION_ZONE_ID,
                AlertRecordRow.status == AlertStatus.DISMISSED_SAFE.value,
            )
            .order_by(AlertRecordRow.timestamp.desc(), AlertRecordRow.alert_id.asc())
        )
    ).scalars().first()
    if dismissed_alert is not None:
        dis_ts = _normalize_utc(dismissed_alert.timestamp)
        if dis_ts is not None and (gps_degraded_since is None or gps_degraded_since <= dis_ts):
            return True, None

    new_alert = AlertRecordRow(
        alert_id=uuid4().hex,
        user_id=payload.user_id,
        grid_cell_id=grid_cell_id,
        timestamp=event_ts,
        alert_tier=2,
        status=AlertStatus.PENDING.value,
        zone_id=_GPS_DEGRADATION_ZONE_ID,
    )
    session.add(new_alert)
    await session.flush()
    return True, _alert_row_to_ws_dict(new_alert)


async def _upsert_operational_alert_in_session(
    session,
    payload: TelemetryPayload,
    grid_cell_id: str,
    alert_tier_num: int,
) -> dict:
    """Create or monotonically update an active wandering alert within the caller's session."""
    result = await session.execute(
        select(AlertRecordRow)
        .where(
            AlertRecordRow.user_id == payload.user_id,
            AlertRecordRow.grid_cell_id == grid_cell_id,
            (AlertRecordRow.zone_id.is_(None)) | (AlertRecordRow.zone_id != "sos_emergency"),
            AlertRecordRow.status.in_([
                AlertStatus.PENDING.value,
                AlertStatus.ACKNOWLEDGED.value,
                AlertStatus.ESCALATED.value,
            ]),
        )
        .order_by(
            AlertRecordRow.zone_id.is_(None).desc(),
            AlertRecordRow.alert_tier.desc(),
            AlertRecordRow.timestamp.desc(),
            AlertRecordRow.alert_id.asc(),
        )
    )
    existing_alert = result.scalars().first()

    if existing_alert is not None:
        existing_ts = _normalize_utc(existing_alert.timestamp) or payload.timestamp
        if payload.timestamp >= existing_ts:
            existing_alert.timestamp = payload.timestamp
        existing_alert.alert_tier = max(existing_alert.alert_tier, alert_tier_num)
        await session.flush()
        alert_row = existing_alert
    else:
        alert_row = AlertRecordRow(
            alert_id=uuid4().hex,
            user_id=payload.user_id,
            grid_cell_id=grid_cell_id,
            timestamp=payload.timestamp,
            alert_tier=alert_tier_num,
            status=AlertStatus.PENDING.value,
            zone_id=None,
        )
        session.add(alert_row)
        await session.flush()

    return _alert_row_to_ws_dict(alert_row)


@router.post("/ingest")
async def ingest_telemetry(payload: TelemetryPayload, request: Request = None):
    # 0. Transport check, proportionate in-process throttling, and patient-bound device auth.
    if request is not None:
        enforce_https_request(request)
        check_telemetry_rate_limit(request, payload.user_id)
        await authenticate_telemetry_caller(request, payload.user_id)
    elif is_auth_required():
        raise HTTPException(status_code=401, detail="Authentication required.")
    else:
        check_telemetry_rate_limit(None, payload.user_id)

    # 1. Reject telemetry for any user without a granted consent record.
    if not await is_consented(payload.user_id):
        raise HTTPException(
            status_code=403,
            detail="Consent not granted for this user. "
                   "Record consent before sending telemetry.",
        )

    # 2. Validate signal-specific requirements before any state or persistence side effect.
    if payload.signal_status.state == SignalState.DEGRADED_SIGNAL and payload.imu_metrics is None:
        raise HTTPException(
            status_code=422,
            detail="imu_metrics required when signal_status.state == DEGRADED_SIGNAL",
        )

    signal_state = payload.signal_status.state.value
    event_ts = _normalize_utc(payload.timestamp) or datetime.now(timezone.utc)
    grid_cell_id = location_to_h3_cell(payload.location.lat, payload.location.lng)

    async with _get_stream_event_lock(payload.user_id, signal_state, event_ts):
        if not await is_consented(payload.user_id):
            raise HTTPException(
                status_code=403,
                detail="Consent not granted for this user. "
                       "Record consent before sending telemetry.",
            )

        consent_row_exists, gate_status, stored_json, current_watermark = await _classify_stream_event(
            payload.user_id, signal_state, event_ts
        )

        # Rejected duplicate / out-of-order packets cause zero DB, state-machine, or WS side effects.
        # If an already-accepted VALID event was committed to SQLite but omitted from in-process ML
        # buffers (e.g. due to prior post-commit publication failure or newer event overtaking it),
        # recover ML state idempotently in chronological order.
        if gate_status == "DUPLICATE":
            if evaluate_shadow_inference is _default_evaluate_shadow_inference:
                await ensure_ml_published_if_needed(payload)
            if stored_json:
                return _deserialize_risk_output(stored_json)
            return await _evaluate_stateless_held_output(payload, grid_cell_id)
        if gate_status == "OUT_OF_ORDER":
            if (
                signal_state == SignalState.VALID.value
                and evaluate_shadow_inference is _default_evaluate_shadow_inference
            ):
                await ensure_ml_published_if_needed(payload)
            return await _evaluate_stateless_held_output(payload, grid_cell_id)

        cell_state = await get_or_create_cell_state(grid_cell_id)
        # Preserve get_or_create_state read point before transaction (no DB mutation yet).
        initial_pdr_state = (
            await get_or_create_state(payload.user_id)
            if payload.signal_status.state == SignalState.DEGRADED_SIGNAL
            else None
        )

        # Observational shadow-mode ML inference (staged without mutating engine buffers until DB commit).
        if evaluate_shadow_inference is _default_evaluate_shadow_inference:
            if signal_state == SignalState.VALID.value and current_watermark is not None:
                await sync_valid_ml_backlog_if_needed(payload.user_id, current_watermark)
            ml_eval, staged_ml = await evaluate_shadow_inference_staged(payload)
        else:
            ml_eval = await evaluate_shadow_inference(payload)
            staged_ml = None

        ts_col_name, out_col_name = _stream_columns(signal_state)
        ts_col = getattr(ConsentRecordRow, ts_col_name)
        pending_ws_alerts: list[tuple[object, dict]] = []
        risk_output: RiskScoreOutput

        # 3. Single atomic SQLite transaction:
        #    Claim stream acceptance via ConsentRecordRow CAS FIRST (requiring active consent
        #    and monotonic timestamp) BEFORE ANY state machine, wearable, alert, or history mutation.
        async with get_patient_op_lock(payload.user_id), async_session() as session:
            if consent_row_exists:
                cas_res = await session.execute(
                    update(ConsentRecordRow)
                    .where(
                        ConsentRecordRow.user_id == payload.user_id,
                        ConsentRecordRow.guardian_granted.is_(True),
                        ConsentRecordRow.end_user_consent_applicable.is_(False)
                        | ConsentRecordRow.end_user_granted.is_(True),
                        ts_col.is_(None) | (ts_col < event_ts),
                    )
                    .values(**{ts_col_name: event_ts})
                )
                if cas_res.rowcount == 0:
                    await session.rollback()
                    if not await is_consented(payload.user_id):
                        raise HTTPException(
                            status_code=403,
                            detail="Consent not granted for this user. "
                                   "Record consent before sending telemetry.",
                        )
                    winner_row = (
                        await session.execute(
                            select(ConsentRecordRow)
                            .where(ConsentRecordRow.user_id == payload.user_id)
                            .execution_options(populate_existing=True)
                        )
                    ).scalar_one_or_none()
                    if winner_row is not None:
                        winner_ts = _normalize_utc(getattr(winner_row, ts_col_name, None))
                        winner_json = getattr(winner_row, out_col_name, None)
                        if winner_ts == event_ts and winner_json:
                            if evaluate_shadow_inference is _default_evaluate_shadow_inference:
                                await ensure_ml_published_if_needed(payload)
                            return _deserialize_risk_output(winner_json)
                    return await _evaluate_stateless_held_output(
                        payload, grid_cell_id, cell_state=cell_state
                    )

            behavioral_snapshot = _snapshot_behavioral_state(payload.user_id)
            try:
                # 3a. PDR hysteresis inside atomic transaction (after stream acceptance won)
                pdr_tier = None
                if payload.signal_status.state == SignalState.DEGRADED_SIGNAL:
                    pdr_row = (
                        await session.execute(
                            select(PDRStateRow)
                            .where(PDRStateRow.user_id == payload.user_id)
                            .execution_options(populate_existing=True)
                        )
                    ).scalar_one_or_none()
                    if pdr_row is not None:
                        pdr_state = PDRState(
                            tier=PDRTier(pdr_row.tier),
                            last_evaluated_at=_normalize_utc(pdr_row.last_evaluated_at),
                        )
                    elif initial_pdr_state is not None:
                        pdr_state = initial_pdr_state
                    else:
                        pdr_state = PDRState()

                    if pdr_state.should_apply(payload.timestamp):
                        pdr_state.update(
                            payload.imu_metrics.net_displacement_m,
                            timestamp=payload.timestamp,
                        )
                        persisted_state = await _call_supported(
                            save_state,
                            user_id=payload.user_id,
                            state=pdr_state,
                            session=session,
                        )
                        tier = persisted_state.tier
                    else:
                        tier = pdr_state.tier
                    pdr_tier = PDRTierState(tier.value)

                # 3b. Compute operational risk & apply shadow ML + behavioral escalation
                risk_output = compute_risk(payload, pdr_tier, cell_dismissal_state=cell_state)
                baseline_risk_tier = risk_output.risk_tier
                _attach_live_metrics(risk_output, payload)
                if ml_eval is not None:
                    risk_output.ml_evaluation = ml_eval
                _apply_behavioral_escalation_to_output(risk_output, payload, ml_eval)

                # 3c. Phase 2: Safe-zone boundary state machine inside same atomic session
                geofence_eval = None
                if evaluate_patient_geofence_boundaries is not None:
                    geofence_eval = await _call_supported(
                        evaluate_patient_geofence_boundaries,
                        user_id=payload.user_id,
                        lat=payload.location.lat,
                        lng=payload.location.lng,
                        accuracy_m=payload.sensor_metrics.horizontal_accuracy_m,
                        timestamp=payload.timestamp,
                        is_signal_degraded=(payload.signal_status.state == SignalState.DEGRADED_SIGNAL),
                        session=session,
                        defer_ws=True,
                    )
                    if geofence_eval and getattr(geofence_eval, "pending_ws_alerts", None):
                        for item in geofence_eval.pending_ws_alerts:
                            pending_ws_alerts.append((_geofence_boundary_mod, item))

                # 3d. Phase 3: Persistent trajectory looping lifecycle inside same atomic session
                if evaluate_loop_alert_lifecycle is not None:
                    loop_ev = None
                    hr_ev = None
                    if getattr(risk_output, "ml_evaluation", None):
                        loop_ev = risk_output.ml_evaluation.get("loop_evidence")
                        hr_ev = risk_output.ml_evaluation.get("heart_rate_evidence")

                    is_inside_safe = False
                    if geofence_eval and hasattr(geofence_eval, "zone_states"):
                        is_inside_safe = any(zs.get("state") == "INSIDE" for zs in geofence_eval.zone_states)

                    loop_eval = await _call_supported(
                        evaluate_loop_alert_lifecycle,
                        user_id=payload.user_id,
                        lat=payload.location.lat,
                        lng=payload.location.lng,
                        timestamp=payload.timestamp,
                        loop_evidence=loop_ev,
                        hr_evidence=hr_ev,
                        is_inside_safe_zone=is_inside_safe,
                        session=session,
                        defer_ws=True,
                    )
                    if loop_eval and getattr(loop_eval, "pending_ws_alert", None):
                        pending_ws_alerts.append((_loop_lifecycle_mod, loop_eval.pending_ws_alert))

                # 3e. Phase 4: Group/companion separation lifecycle inside same atomic session
                if evaluate_group_separation is not None:
                    wearable_m = getattr(payload, "wearable_metrics", None)
                    patient_wearable = (
                        {
                            "heart_rate_bpm": wearable_m.heart_rate_bpm,
                            "wear_state": (
                                wearable_m.wear_state.value
                                if hasattr(wearable_m.wear_state, "value")
                                else str(wearable_m.wear_state)
                            ),
                            "timestamp": wearable_m.timestamp,
                            "sensor_status": wearable_m.sensor_status,
                        }
                        if wearable_m is not None
                        else None
                    )
                    group_eval = await _call_supported(
                        evaluate_group_separation,
                        patient_id=payload.user_id,
                        patient_lat=payload.location.lat,
                        patient_lng=payload.location.lng,
                        patient_accuracy_m=payload.sensor_metrics.horizontal_accuracy_m,
                        patient_timestamp=payload.timestamp,
                        patient_is_degraded=(payload.signal_status.state == SignalState.DEGRADED_SIGNAL),
                        patient_wearable=patient_wearable,
                        session=session,
                        defer_ws=True,
                    )
                    if group_eval and getattr(group_eval, "pending_ws_alert", None):
                        pending_ws_alerts.append((_group_separation_mod, group_eval.pending_ws_alert))

                # 3f. Persist wearable reading inside same atomic session
                wearable_m = getattr(payload, "wearable_metrics", None)
                if wearable_m is not None and save_wearable_reading is not None:
                    await _call_supported(
                        save_wearable_reading,
                        user_id=payload.user_id,
                        timestamp=wearable_m.timestamp,
                        heart_rate_bpm=wearable_m.heart_rate_bpm,
                        wear_state=(
                            wearable_m.wear_state.value
                            if hasattr(wearable_m.wear_state, "value")
                            else str(wearable_m.wear_state)
                        ),
                        sensor_status=wearable_m.sensor_status,
                        session=session,
                        deduplicate_by_timestamp=True,
                    )

                # 3g. Manage GPS degradation, telemetry silence recovery, behavioral escalation & alerts
                consent_state_row = (
                    (
                        await session.execute(
                            select(ConsentRecordRow)
                            .where(ConsentRecordRow.user_id == payload.user_id)
                            .execution_options(populate_existing=True)
                        )
                    ).scalar_one_or_none()
                    if consent_row_exists
                    else None
                )
                is_degraded_signal = payload.signal_status.state == SignalState.DEGRADED_SIGNAL
                is_inaccurate_gps = payload.sensor_metrics.horizontal_accuracy_m > _GPS_ACCURACY_LIMIT_M
                next_gps_degraded_since, gps_degraded_duration_sec, stale_pre_recovery = (
                    _compute_persisted_gps_degradation(
                        consent_state_row,
                        payload,
                        event_ts,
                        is_degraded_signal=is_degraded_signal,
                        is_inaccurate_gps=is_inaccurate_gps,
                    )
                )
                risk_output.signal_state = payload.signal_status.state
                risk_output.geofence_status = (
                    geofence_eval.status.value
                    if geofence_eval is not None and hasattr(geofence_eval, "status")
                    else None
                )
                risk_output.breached_zones = (
                    [b["name"] for b in geofence_eval.active_breaches]
                    if geofence_eval and getattr(geofence_eval, "active_breaches", None)
                    else None
                )
                risk_output.gps_degraded_duration_sec = (
                    round(gps_degraded_duration_sec, 1)
                    if (is_degraded_signal or is_inaccurate_gps)
                    else None
                )

                handled_by_gps_degradation, gps_ws_payload = await _manage_gps_degradation_alert_in_session(
                    session=session,
                    payload=payload,
                    event_ts=event_ts,
                    grid_cell_id=grid_cell_id,
                    is_degraded_signal=is_degraded_signal,
                    is_inaccurate_gps=is_inaccurate_gps,
                    pdr_tier=pdr_tier,
                    gps_degraded_since=next_gps_degraded_since,
                    gps_degraded_duration_sec=gps_degraded_duration_sec,
                    stale_pre_recovery=stale_pre_recovery,
                )
                if gps_ws_payload is not None:
                    pending_ws_alerts.append((None, gps_ws_payload))

                server_now = datetime.now(timezone.utc)
                other_stream_ts = (
                    _normalize_utc(
                        consent_state_row.last_degraded_evaluated_at
                        if signal_state == SignalState.VALID.value
                        else consent_state_row.last_valid_evaluated_at
                    )
                    if consent_state_row is not None
                    else None
                )
                prior_candidates = [t for t in (current_watermark, other_stream_ts) if t is not None]
                prior_max_event_ts = max(prior_candidates) if prior_candidates else None
                is_fresh_live_heartbeat = (
                    (prior_max_event_ts is None or event_ts > prior_max_event_ts)
                    and ((server_now - event_ts).total_seconds() <= TELEMETRY_SILENCE_THRESHOLD_SECONDS)
                )
                existing_last_rx = (
                    _normalize_utc(consent_state_row.last_telemetry_received_at)
                    if consent_state_row is not None
                    else None
                )
                if is_fresh_live_heartbeat or existing_last_rx is None:
                    next_last_telemetry_received_at = server_now
                else:
                    next_last_telemetry_received_at = existing_last_rx

                silence_ws_payload = await resolve_telemetry_silence_in_session(
                    session,
                    payload.user_id,
                    event_ts,
                    allow_resolve=is_fresh_live_heartbeat,
                )
                if silence_ws_payload is not None:
                    pending_ws_alerts.append((None, silence_ws_payload))

                handled_by_behavioral = False
                if is_behavioral_risk_escalation_enabled():
                    handled_by_behavioral, beh_ws_payload = await _manage_behavioral_alert_in_session(
                        session=session,
                        payload=payload,
                        event_ts=event_ts,
                        grid_cell_id=grid_cell_id,
                        risk_output=risk_output,
                        baseline_risk_tier=baseline_risk_tier,
                    )
                    if beh_ws_payload is not None:
                        pending_ws_alerts.append((None, beh_ws_payload))

                if not handled_by_behavioral and (
                    not handled_by_gps_degradation
                    or baseline_risk_tier == RiskTier.CRITICAL
                ):
                    op_tier_target = (
                        baseline_risk_tier
                        if is_behavioral_risk_escalation_enabled()
                        else risk_output.risk_tier
                    )
                    if op_tier_target in (RiskTier.SUSPICIOUS, RiskTier.CRITICAL):
                        alert_tier_num = 2 if op_tier_target == RiskTier.SUSPICIOUS else 3
                        op_alert_payload = await _upsert_operational_alert_in_session(
                            session, payload, grid_cell_id, alert_tier_num
                        )
                        pending_ws_alerts.append((None, op_alert_payload))

                # 3h. Cache final serialized output + persisted degradation/heartbeat timestamps & write history
                raw_output_json = risk_output.model_dump_json()
                if consent_row_exists:
                    await session.execute(
                        update(ConsentRecordRow)
                        .where(ConsentRecordRow.user_id == payload.user_id)
                        .values(
                            **{
                                out_col_name: raw_output_json,
                                "gps_degraded_since": next_gps_degraded_since,
                                "last_telemetry_received_at": next_last_telemetry_received_at,
                            }
                        )
                    )

                if save_risk_history is not None:
                    await _call_supported(
                        save_risk_history,
                        user_id=payload.user_id,
                        timestamp=risk_output.timestamp,
                        risk_tier=risk_output.risk_tier.value,
                        risk_score=risk_output.risk_score,
                        polling_tier=risk_output.polling_tier,
                        grid_cell_id=grid_cell_id,
                        raw_output_json=raw_output_json,
                        session=session,
                    )

                await session.commit()
            except Exception:
                _restore_behavioral_state(payload.user_id, behavioral_snapshot)
                raise

        # 4. Commit staged ML buffers & broadcast WebSocket updates ONLY after atomic DB commit succeeds.
        #    WebSocket delivery is best-effort once DB and ML state have committed cleanly.
        if staged_ml is not None:
            await commit_staged_ml_update(staged_ml)
        try:
            await push_risk_update(payload.user_id, risk_output.model_dump(mode="json"))
        except Exception as ws_exc:
            logger.warning(f"Failed risk WebSocket broadcast for '{payload.user_id}': {ws_exc}")
        for source_mod, alert_ws_payload in pending_ws_alerts:
            try:
                if source_mod is not None and source_mod.push_alert_update is not _default_push_alert_update:
                    await source_mod.push_alert_update(payload.user_id, alert_ws_payload)
                else:
                    await push_alert_update(payload.user_id, alert_ws_payload)
            except Exception as ws_exc:
                logger.warning(f"Failed alert WebSocket broadcast for '{payload.user_id}': {ws_exc}")

        return risk_output
