"""
Centralized Data Retention & Patient Erasure Lifecycle Service.

Design & Policy Guarantees:
1. Destructive background/scheduled retention purging is DISABLED by default
   (`RETENTION_PURGE_ENABLED=false`). No arbitrary clinical retention periods are invented.
2. When `RETENTION_PURGE_ENABLED=true`, only:
   - already-expired transient auth artifacts (`ws_tickets`, `refresh_sessions` past `expires_at`)
   - telemetry (`risk_score_history`, `wearable_readings`) IF `RETENTION_TELEMETRY_DAYS` is explicitly set
   - non-PENDING terminal alerts (`alert_records` where `status != 'PENDING'`) IF `RETENTION_ALERTS_DAYS` is explicitly set
   are removed. Active `PENDING` safety alerts and audit/account tables are never implicitly purged.
3. Explicit patient erasure (`erase_patient_data`) atomically removes all patient-scoped persistent
   records, closes active WebSocket streams, and clears per-patient in-memory state while
   preserving unrelated patients, shared grid quarantine state, and caregiver accounts.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import delete, update

from app.config import get_retention_policy
from app.db import (
    AlertRecordRow,
    CaregiverPatientLinkRow,
    CompanionSessionRow,
    ConsentRecordRow,
    GeofenceStateRow,
    GroupSeparationStateRow,
    LoopStateRow,
    PDRStateRow,
    PatientDeviceRow,
    RefreshSessionRow,
    RiskScoreHistoryRow,
    SafeZoneRow,
    UserRow,
    WearableReadingRow,
    WsTicketRow,
    async_session,
)
from app.models import AlertStatus, validate_safe_identifier
from app.services.telemetry_monitor import get_patient_op_lock
from app.websocket.risk_stream import close_user_connections


def describe_retention_status() -> dict[str, Any]:
    """Return centralized retention policy configuration and unconfigured decision gaps."""
    policy = get_retention_policy()
    gaps: list[str] = []
    if not policy["purge_enabled"]:
        gaps.append("RETENTION_PURGE_ENABLED=false (automated purging disabled fail-closed).")
    if policy["telemetry_days"] is None:
        gaps.append("RETENTION_TELEMETRY_DAYS unset (no approved clinical telemetry retention policy configured).")
    if policy["alerts_days"] is None:
        gaps.append("RETENTION_ALERTS_DAYS unset (no approved safety alert retention policy configured).")
    return {
        "policy": policy,
        "decision_gaps": gaps,
        "shared_tables_excluded": ["cell_dismissal_states"],
        "never_auto_purged": [
            "consent_records",
            "users",
            "caregiver_patient_links",
            "patient_devices",
            "safe_zones",
            "companion_sessions",
            "pending_alert_records",
        ],
    }


async def run_retention_sweep(*, now: Optional[datetime] = None) -> dict[str, Any]:
    """
    Execute bounded, policy-gated retention deletion.

    Does nothing (0 rows modified) unless `RETENTION_PURGE_ENABLED=true`.
    """
    ref_now = (
        now.replace(tzinfo=timezone.utc)
        if now is not None and now.tzinfo is None
        else (now.astimezone(timezone.utc) if now is not None else datetime.now(timezone.utc))
    )
    policy = get_retention_policy()
    if not policy["purge_enabled"]:
        return {
            "status": "disabled",
            "executed_at": ref_now.isoformat(),
            "purge_enabled": False,
            "deleted": {},
            "skipped_reasons": [
                "RETENTION_PURGE_ENABLED is false; destructive purging remains disabled until policy approval."
            ],
        }

    deleted: dict[str, int] = {}
    skipped: list[str] = []

    async with async_session() as session:
        try:
            if policy["purge_expired_auth_artifacts"]:
                ws_res = await session.execute(
                    delete(WsTicketRow).where(WsTicketRow.expires_at <= ref_now)
                )
                rf_res = await session.execute(
                    delete(RefreshSessionRow).where(RefreshSessionRow.expires_at <= ref_now)
                )
                deleted["ws_tickets"] = int(ws_res.rowcount or 0)
                deleted["refresh_sessions"] = int(rf_res.rowcount or 0)
            else:
                skipped.append("Expired auth artifact purge explicitly disabled via RETENTION_PURGE_EXPIRED_AUTH.")

            telemetry_days = policy["telemetry_days"]
            if isinstance(telemetry_days, int) and telemetry_days > 0:
                tel_cutoff = ref_now - timedelta(days=telemetry_days)
                rh_res = await session.execute(
                    delete(RiskScoreHistoryRow).where(RiskScoreHistoryRow.timestamp < tel_cutoff)
                )
                wr_res = await session.execute(
                    delete(WearableReadingRow).where(WearableReadingRow.timestamp < tel_cutoff)
                )
                deleted["risk_score_history"] = int(rh_res.rowcount or 0)
                deleted["wearable_readings"] = int(wr_res.rowcount or 0)
            else:
                skipped.append("Telemetry purge skipped: RETENTION_TELEMETRY_DAYS is unset.")

            alerts_days = policy["alerts_days"]
            if isinstance(alerts_days, int) and alerts_days > 0:
                alert_cutoff = ref_now - timedelta(days=alerts_days)
                al_res = await session.execute(
                    delete(AlertRecordRow).where(
                        AlertRecordRow.status != AlertStatus.PENDING.value,
                        AlertRecordRow.timestamp < alert_cutoff,
                    )
                )
                deleted["alert_records_terminal"] = int(al_res.rowcount or 0)
            else:
                skipped.append("Terminal alert purge skipped: RETENTION_ALERTS_DAYS is unset.")

            await session.commit()
        except Exception:
            await session.rollback()
            raise

    return {
        "status": "completed",
        "executed_at": ref_now.isoformat(),
        "purge_enabled": True,
        "deleted": deleted,
        "skipped_reasons": skipped,
    }


async def erase_patient_data(
    patient_id: str,
    *,
    delete_user_account: bool = False,
    requested_by: Optional[str] = None,
) -> dict[str, Any]:
    """
    Erase all persisted and in-memory data belonging strictly to `patient_id`.

    Serialized under `get_patient_op_lock(patient_id)` with full DB transaction rollback
    on error; WebSocket closure and in-memory cache clearing execute only after commit.
    Preserves unrelated patients, caregiver user accounts, and shared grid dismissal state.
    """
    safe_pid = validate_safe_identifier(patient_id, "patient_id")

    deleted_counts: dict[str, int] = {}
    async with get_patient_op_lock(safe_pid):
        async with async_session() as session:
            try:
                table_deletes = [
                    ("risk_score_history", delete(RiskScoreHistoryRow).where(RiskScoreHistoryRow.user_id == safe_pid)),
                    ("wearable_readings", delete(WearableReadingRow).where(WearableReadingRow.user_id == safe_pid)),
                    ("alert_records", delete(AlertRecordRow).where(AlertRecordRow.user_id == safe_pid)),
                    ("geofence_states", delete(GeofenceStateRow).where(GeofenceStateRow.user_id == safe_pid)),
                    ("safe_zones", delete(SafeZoneRow).where(SafeZoneRow.user_id == safe_pid)),
                    ("loop_states", delete(LoopStateRow).where(LoopStateRow.user_id == safe_pid)),
                    ("pdr_states", delete(PDRStateRow).where(PDRStateRow.user_id == safe_pid)),
                    (
                        "group_separation_states",
                        delete(GroupSeparationStateRow).where(GroupSeparationStateRow.patient_id == safe_pid),
                    ),
                    ("companion_sessions", delete(CompanionSessionRow).where(CompanionSessionRow.patient_id == safe_pid)),
                    ("patient_devices", delete(PatientDeviceRow).where(PatientDeviceRow.patient_id == safe_pid)),
                    (
                        "caregiver_patient_links",
                        delete(CaregiverPatientLinkRow).where(CaregiverPatientLinkRow.patient_id == safe_pid),
                    ),
                    (
                        "ws_tickets",
                        delete(WsTicketRow).where(
                            (WsTicketRow.target_patient_id == safe_pid) | (WsTicketRow.actor_id == safe_pid)
                        ),
                    ),
                    ("refresh_sessions", delete(RefreshSessionRow).where(RefreshSessionRow.user_id == safe_pid)),
                    ("consent_records", delete(ConsentRecordRow).where(ConsentRecordRow.user_id == safe_pid)),
                ]
                for name, stmt in table_deletes:
                    res = await session.execute(stmt)
                    deleted_counts[name] = int(res.rowcount or 0)

                # Detach erased user_id if referenced as companion_user_id on another patient's session
                # and clear any cached coordinates sourced from that user.
                detached_comp = await session.execute(
                    update(CompanionSessionRow)
                    .where(CompanionSessionRow.companion_user_id == safe_pid)
                    .values(
                        companion_user_id=None,
                        last_companion_lat=None,
                        last_companion_lng=None,
                        last_companion_accuracy_m=None,
                        last_companion_timestamp=None,
                    )
                )
                deleted_counts["companion_references_detached"] = int(detached_comp.rowcount or 0)

                account_deleted = 0
                if delete_user_account:
                    u_res = await session.execute(
                        delete(UserRow).where(UserRow.user_id == safe_pid, UserRow.role == "patient")
                    )
                    account_deleted = int(u_res.rowcount or 0)
                else:
                    # Invalidate any short-lived patient access JWTs issued prior to erasure
                    await session.execute(
                        update(UserRow)
                        .where(UserRow.user_id == safe_pid, UserRow.role == "patient")
                        .values(token_version=UserRow.token_version + 1)
                    )
                deleted_counts["user_account_deleted"] = account_deleted

                await session.commit()
            except Exception:
                await session.rollback()
                raise

        # Close active WebSockets and clear per-patient in-memory state only after commit
        await close_user_connections(safe_pid, code=1008, reason="Patient data erased")

        from app.services.inference_service import clear_patient_ml_state
        from app.state_machines.behavioral_escalation import reset_behavioral_state

        await clear_patient_ml_state(safe_pid)
        reset_behavioral_state(safe_pid)

    return {
        "status": "erased",
        "patient_id": safe_pid,
        "erased_at": datetime.now(timezone.utc).isoformat(),
        "requested_by": requested_by,
        "deleted": deleted_counts,
        "shared_tables_preserved": ["cell_dismissal_states"],
    }
