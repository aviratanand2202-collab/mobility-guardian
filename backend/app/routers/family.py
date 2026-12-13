"""
Customer-Facing Family & Multi-Person Care Management API.

Supports:
- Consolidated multi-person family overview (members, consent status, honest monitoring/provenance, alerts).
- Persistent family invitations (create, inspect by token, accept, decline, cancel) with hashed tokens.
- Managed new family member onboarding (never hijacking existing claimed patient IDs).
- Member removal / caregiver access revocation with immediate WebSocket termination.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import secrets
from typing import Any, Literal, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import desc, func, or_, select, update

from app.config import is_auth_required
from app.db import (
    AlertRecordRow,
    CaregiverPatientLinkRow,
    ConsentRecordRow,
    FamilyInvitationRow,
    PatientDeviceRow,
    RiskScoreHistoryRow,
    SafeZoneRow,
    UserRow,
    WearableReadingRow,
    async_session,
)
from app.models import AlertStatus, validate_safe_identifier
from app.services.auth_service import (
    AuthenticatedActor,
    enforce_https_request,
    get_current_actor,
    hash_opaque_token,
    link_caregiver_patient,
    normalize_email,
    provision_user_account,
)
from app.websocket.risk_stream import close_actor_patient_connections

router = APIRouter()

INVITE_TTL_DAYS = 7
LIVE_MONITORING_WINDOW_SEC = 60.0
RECENT_STALE_WINDOW_SEC = 86400.0  # 24h boundary separating delayed vs historical-only

VALID_RELATIONSHIPS = frozenset({
    "mother",
    "father",
    "parent",
    "spouse",
    "child",
    "grandparent",
    "sibling",
    "relative",
    "family_member",
    "care_recipient",
    "other",
})


def _norm_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _normalize_relationship(raw: Optional[str]) -> str:
    cleaned = (raw or "family_member").strip().lower().replace(" ", "_")
    return cleaned if cleaned in VALID_RELATIONSHIPS else "other"


def _require_family_actor(actor: AuthenticatedActor) -> AuthenticatedActor:
    """Allow caregiver, patient, or localhost legacy_dev; reject technical operators (PHI boundary)."""
    if actor.role == "technical" and not actor.is_legacy_dev:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Technical operators cannot access customer family or patient records.",
        )
    if not actor.is_legacy_dev and actor.role not in ("caregiver", "patient"):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Forbidden.")
    return actor


def _compute_consent_status(consent_row: Optional[ConsentRecordRow]) -> tuple[str, bool]:
    if consent_row is None or not consent_row.guardian_granted:
        return "NOT_GRANTED", False
    if consent_row.end_user_consent_applicable and not consent_row.end_user_granted:
        return "PENDING_END_USER", False
    return "GRANTED", True


def _derive_provenance_and_monitoring(
    *,
    now: datetime,
    consent_row: Optional[ConsentRecordRow],
    latest_risk: Optional[RiskScoreHistoryRow],
    latest_wearable: Optional[WearableReadingRow],
    active_devices: list[PatientDeviceRow],
) -> tuple[str, str, Optional[datetime]]:
    last_tel = _norm_utc(consent_row.last_telemetry_received_at) if consent_row else None
    last_risk_ts = _norm_utc(latest_risk.timestamp) if latest_risk else None
    last_dev_ts = None
    for d in active_devices:
        dt = _norm_utc(d.last_seen_at)
        if dt is not None and (last_dev_ts is None or dt > last_dev_ts):
            last_dev_ts = dt

    candidates = [t for t in (last_tel, last_risk_ts, last_dev_ts) if t is not None]
    last_activity_at = max(candidates) if candidates else None

    sensor_status = (latest_wearable.sensor_status or "").upper() if latest_wearable else ""
    if sensor_status == "SIMULATED_TEST_STREAM" and len(active_devices) == 0:
        provenance = "SIMULATED"
    elif len(active_devices) > 0 or sensor_status == "BLE_WEARABLE_DEVICE":
        provenance = "REAL_DEVICE"
    elif latest_risk is not None:
        provenance = "HISTORICAL_SAMPLE"
    else:
        provenance = "NONE"

    if last_activity_at is None:
        return "NO_TELEMETRY", provenance, None

    age_sec = max(0.0, (now - last_activity_at).total_seconds())
    if age_sec <= LIVE_MONITORING_WINDOW_SEC:
        return "LIVE", provenance, last_activity_at
    if age_sec <= RECENT_STALE_WINDOW_SEC:
        return "SIGNAL_DELAYED", provenance, last_activity_at
    return "HISTORICAL_ONLY", provenance, last_activity_at


def _serialize_invitation(
    inv: FamilyInvitationRow,
    *,
    inviter_name: Optional[str] = None,
    raw_token: Optional[str] = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "invitation_id": inv.invitation_id,
        "inviter_user_id": inv.inviter_user_id,
        "inviter_display_name": inviter_name or inv.inviter_user_id,
        "inviter_role": inv.inviter_role,
        "invitee_email": inv.invitee_email,
        "target_patient_id": inv.target_patient_id,
        "target_caregiver_id": inv.target_caregiver_id,
        "relationship": inv.relationship,
        "member_display_name": inv.member_display_name or inv.target_patient_id,
        "requested_access_level": inv.requested_access_level,
        "status": inv.status,
        "created_at": (_norm_utc(inv.created_at) or datetime.now(timezone.utc)).isoformat(),
        "expires_at": (_norm_utc(inv.expires_at) or datetime.now(timezone.utc)).isoformat(),
        "responded_at": _norm_utc(inv.responded_at).isoformat() if inv.responded_at else None,
    }
    if raw_token is not None:
        payload["invite_token"] = raw_token
    return payload


class CreateFamilyInvitationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_patient_id: Optional[str] = None
    invitee_email: Optional[str] = None
    relationship: str = Field(default="family_member", max_length=40)
    member_display_name: Optional[str] = Field(default=None, max_length=80)
    requested_access_level: Literal["primary_guardian", "secondary_caregiver"] = "secondary_caregiver"

    @field_validator("target_patient_id")
    @classmethod
    def _val_patient(cls, val: Optional[str]) -> Optional[str]:
        if val is None or not val.strip():
            return None
        return validate_safe_identifier(val, "target_patient_id")


class CreateManagedMemberRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: Optional[str] = None
    display_name: str = Field(..., min_length=1, max_length=80)
    relationship: str = Field(default="family_member", max_length=40)
    email: Optional[str] = None
    password: Optional[str] = Field(default=None, min_length=10, max_length=128)

    @field_validator("patient_id")
    @classmethod
    def _val_pid(cls, val: Optional[str]) -> Optional[str]:
        if val is None or not val.strip():
            return None
        return validate_safe_identifier(val, "patient_id")

    @field_validator("display_name")
    @classmethod
    def _val_name(cls, val: str) -> str:
        cleaned = val.strip()
        if not cleaned:
            raise ValueError("Display name is required.")
        return cleaned


class RespondFamilyInvitationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    invitation_id: Optional[str] = None
    invite_token: Optional[str] = None
    action: Literal["accept", "decline"]
    grant_end_user_consent: bool = False


async def _expire_pending_invitations(session, now: datetime) -> None:
    pending = (
        await session.execute(
            select(FamilyInvitationRow).where(FamilyInvitationRow.status == "PENDING")
        )
    ).scalars().all()
    changed = False
    for row in pending:
        exp = _norm_utc(row.expires_at)
        if exp is not None and now > exp:
            row.status = "EXPIRED"
            changed = True
    if changed:
        await session.flush()


@router.get("/overview")
async def get_family_overview(
    actor: AuthenticatedActor = Depends(get_current_actor),
) -> dict[str, Any]:
    """
    Consolidated customer-facing overview for linked family members & invitations.

    Strictly enforces:
    - Only members actively linked to `actor` (or self for patient role) appear.
    - Members without granted consent have all telemetry, risk, device, safe-zone,
      and alert fields withheld (`protected_data_withheld: true`).
    """
    _require_family_actor(actor)
    now = datetime.now(timezone.utc)

    async with async_session() as session:
        await _expire_pending_invitations(session, now)

        members_payload: list[dict[str, Any]] = []
        consented_patient_ids: list[str] = []
        member_meta_by_pid: dict[str, tuple[str, str]] = {}

        if actor.role == "patient" and not actor.is_legacy_dev:
            user_row = (
                await session.execute(select(UserRow).where(UserRow.user_id == actor.user_id))
            ).scalar_one_or_none()
            link_specs = [
                {
                    "patient_id": actor.user_id,
                    "access_level": "self",
                    "relationship": "self",
                    "display_name": (user_row.display_name if user_row and user_row.display_name else actor.user_id),
                    "linked_at": _norm_utc(user_row.created_at) if user_row else now,
                }
            ]
        else:
            links = (
                await session.execute(
                    select(CaregiverPatientLinkRow)
                    .where(
                        CaregiverPatientLinkRow.caregiver_id == actor.user_id,
                        CaregiverPatientLinkRow.status == "ACTIVE",
                    )
                    .order_by(CaregiverPatientLinkRow.created_at.asc())
                )
            ).scalars().all()

            patient_ids = [lnk.patient_id for lnk in links]
            users_by_id: dict[str, UserRow] = {}
            if patient_ids:
                urows = (
                    await session.execute(select(UserRow).where(UserRow.user_id.in_(patient_ids)))
                ).scalars().all()
                users_by_id = {u.user_id: u for u in urows}

            link_specs = []
            for lnk in links:
                u = users_by_id.get(lnk.patient_id)
                disp = lnk.member_display_name or (u.display_name if u and u.display_name else None) or lnk.patient_id
                link_specs.append({
                    "patient_id": lnk.patient_id,
                    "access_level": lnk.access_level,
                    "relationship": lnk.relationship or "family_member",
                    "display_name": disp,
                    "linked_at": _norm_utc(lnk.created_at),
                })

        for spec in link_specs:
            pid = spec["patient_id"]
            member_meta_by_pid[pid] = (spec["display_name"], spec["relationship"])
            consent_row = (
                await session.execute(
                    select(ConsentRecordRow).where(ConsentRecordRow.user_id == pid)
                )
            ).scalar_one_or_none()
            consent_status, is_consented = _compute_consent_status(consent_row)

            if not is_consented:
                members_payload.append({
                    "patient_id": pid,
                    "display_name": spec["display_name"],
                    "relationship": spec["relationship"],
                    "access_level": spec["access_level"],
                    "linked_at": spec["linked_at"].isoformat() if spec["linked_at"] else None,
                    "consent_status": consent_status,
                    "consent_granted": False,
                    "protected_data_withheld": True,
                    "monitoring_status": "CONSENT_REQUIRED",
                    "data_provenance": None,
                    "last_activity_at": None,
                    "risk_tier": None,
                    "risk_score": None,
                    "active_alert_count": 0,
                    "pending_alert_count": 0,
                    "active_device_count": 0,
                    "latest_device_seen_at": None,
                    "safe_zone_count": 0,
                    "latest_wearable": None,
                })
                continue

            consented_patient_ids.append(pid)
            latest_risk = (
                await session.execute(
                    select(RiskScoreHistoryRow)
                    .where(RiskScoreHistoryRow.user_id == pid)
                    .order_by(desc(RiskScoreHistoryRow.timestamp), desc(RiskScoreHistoryRow.id))
                    .limit(1)
                )
            ).scalar_one_or_none()
            latest_wearable = (
                await session.execute(
                    select(WearableReadingRow)
                    .where(WearableReadingRow.user_id == pid)
                    .order_by(desc(WearableReadingRow.timestamp), desc(WearableReadingRow.id))
                    .limit(1)
                )
            ).scalar_one_or_none()
            active_devices = (
                await session.execute(
                    select(PatientDeviceRow).where(
                        PatientDeviceRow.patient_id == pid,
                        PatientDeviceRow.status == "ACTIVE",
                    )
                )
            ).scalars().all()
            safe_zone_count = (
                await session.execute(
                    select(func.count(SafeZoneRow.zone_id)).where(
                        SafeZoneRow.user_id == pid,
                        SafeZoneRow.is_enabled == True,  # noqa: E712
                    )
                )
            ).scalar_one()
            alert_rows_for_member = (
                await session.execute(
                    select(AlertRecordRow).where(
                        AlertRecordRow.user_id == pid,
                        AlertRecordRow.status.in_([
                            AlertStatus.PENDING.value,
                            AlertStatus.ACKNOWLEDGED.value,
                            AlertStatus.ESCALATED.value,
                        ]),
                    )
                )
            ).scalars().all()

            mon_status, provenance, last_activity = _derive_provenance_and_monitoring(
                now=now,
                consent_row=consent_row,
                latest_risk=latest_risk,
                latest_wearable=latest_wearable,
                active_devices=active_devices,
            )

            latest_dev_seen = None
            for d in active_devices:
                dt = _norm_utc(d.last_seen_at)
                if dt is not None and (latest_dev_seen is None or dt > latest_dev_seen):
                    latest_dev_seen = dt

            wearable_summary = None
            if latest_wearable is not None:
                w_ts = _norm_utc(latest_wearable.timestamp)
                w_age = max(0.0, (now - w_ts).total_seconds()) if w_ts else None
                wearable_summary = {
                    "heart_rate_bpm": int(latest_wearable.heart_rate_bpm),
                    "wear_state": latest_wearable.wear_state,
                    "sensor_status": latest_wearable.sensor_status,
                    "timestamp": w_ts.isoformat() if w_ts else None,
                    "is_stale": True if w_age is None else w_age > LIVE_MONITORING_WINDOW_SEC,
                }

            pending_cnt = sum(1 for a in alert_rows_for_member if a.status == AlertStatus.PENDING.value)
            members_payload.append({
                "patient_id": pid,
                "display_name": spec["display_name"],
                "relationship": spec["relationship"],
                "access_level": spec["access_level"],
                "linked_at": spec["linked_at"].isoformat() if spec["linked_at"] else None,
                "consent_status": consent_status,
                "consent_granted": True,
                "protected_data_withheld": False,
                "monitoring_status": mon_status,
                "data_provenance": provenance,
                "last_activity_at": last_activity.isoformat() if last_activity else None,
                "risk_tier": latest_risk.risk_tier if latest_risk else None,
                "risk_score": float(latest_risk.risk_score) if latest_risk else None,
                "active_alert_count": len(alert_rows_for_member),
                "pending_alert_count": pending_cnt,
                "active_device_count": len(active_devices),
                "latest_device_seen_at": latest_dev_seen.isoformat() if latest_dev_seen else None,
                "safe_zone_count": int(safe_zone_count or 0),
                "latest_wearable": wearable_summary,
            })

        # Consolidated active alerts strictly scoped to linked + consented members
        consolidated_alerts: list[dict[str, Any]] = []
        if consented_patient_ids:
            alert_rows = (
                await session.execute(
                    select(AlertRecordRow)
                    .where(
                        AlertRecordRow.user_id.in_(consented_patient_ids),
                        AlertRecordRow.status.in_([
                            AlertStatus.PENDING.value,
                            AlertStatus.ACKNOWLEDGED.value,
                            AlertStatus.ESCALATED.value,
                        ]),
                    )
                    .order_by(desc(AlertRecordRow.timestamp))
                    .limit(50)
                )
            ).scalars().all()
            for a in alert_rows:
                disp, rel = member_meta_by_pid.get(a.user_id, (a.user_id, "family_member"))
                consolidated_alerts.append({
                    "alert_id": a.alert_id,
                    "user_id": a.user_id,
                    "member_display_name": disp,
                    "relationship": rel,
                    "timestamp": (_norm_utc(a.timestamp) or now).isoformat(),
                    "alert_tier": int(a.alert_tier),
                    "status": a.status,
                    "zone_id": a.zone_id,
                    "grid_cell_id": a.grid_cell_id,
                    "acknowledged_at": _norm_utc(a.acknowledged_at).isoformat() if a.acknowledged_at else None,
                    "escalated_at": _norm_utc(a.escalated_at).isoformat() if a.escalated_at else None,
                })
            # Sort urgent actionable alerts first: PENDING -> ESCALATED -> ACKNOWLEDGED, then tier desc
            status_rank = {"PENDING": 0, "ESCALATED": 1, "ACKNOWLEDGED": 2}
            consolidated_alerts.sort(
                key=lambda item: (
                    status_rank.get(item["status"], 9),
                    -item["alert_tier"],
                    item["timestamp"],
                ),
            )

        # Invitations: outgoing created by actor + incoming addressed to actor
        inv_filters = [
            FamilyInvitationRow.inviter_user_id == actor.user_id,
            FamilyInvitationRow.target_caregiver_id == actor.user_id,
        ]
        if actor.role == "patient" and not actor.is_legacy_dev:
            inv_filters.append(FamilyInvitationRow.target_patient_id == actor.user_id)
        if actor.email:
            inv_filters.append(FamilyInvitationRow.invitee_email == actor.email.lower())

        inv_rows = (
            await session.execute(
                select(FamilyInvitationRow)
                .where(or_(*inv_filters))
                .order_by(desc(FamilyInvitationRow.created_at))
                .limit(40)
            )
        ).scalars().all()

        inviter_ids = list({r.inviter_user_id for r in inv_rows})
        inviter_names: dict[str, str] = {}
        if inviter_ids:
            urows = (
                await session.execute(select(UserRow).where(UserRow.user_id.in_(inviter_ids)))
            ).scalars().all()
            inviter_names = {u.user_id: (u.display_name or u.email or u.user_id) for u in urows}

        outgoing_invitations: list[dict[str, Any]] = []
        incoming_invitations: list[dict[str, Any]] = []
        for inv in inv_rows:
            if inv.status != "PENDING":
                continue
            ser = _serialize_invitation(inv, inviter_name=inviter_names.get(inv.inviter_user_id))
            if inv.inviter_user_id == actor.user_id:
                outgoing_invitations.append(ser)
            else:
                incoming_invitations.append(ser)

        if members_payload:
            from app.db import CareTaskRow, DischargePlanRow, MedicationRow
            from app.routers.care_phase2 import _compute_readiness, _loads

            pids = [m["patient_id"] for m in members_payload]
            open_tasks = (
                await session.execute(
                    select(CareTaskRow).where(
                        CareTaskRow.patient_id.in_(pids),
                        CareTaskRow.status == "OPEN",
                    )
                )
            ).scalars().all()
            task_counts: dict[str, int] = {}
            for t in open_tasks:
                task_counts[t.patient_id] = task_counts.get(t.patient_id, 0) + 1

            active_meds = (
                await session.execute(
                    select(MedicationRow).where(
                        MedicationRow.patient_id.in_(pids),
                        MedicationRow.reconciliation_status.notin_(["DISCONTINUED", "HELD"]),
                    )
                )
            ).scalars().all()
            med_counts: dict[str, int] = {}
            for med in active_meds:
                med_counts[med.patient_id] = med_counts.get(med.patient_id, 0) + 1

            discharges = (
                await session.execute(
                    select(DischargePlanRow)
                    .where(DischargePlanRow.patient_id.in_(pids))
                    .order_by(DischargePlanRow.updated_at.desc())
                )
            ).scalars().all()
            readiness_map: dict[str, str] = {}
            for dis in discharges:
                if dis.patient_id not in readiness_map:
                    readiness_map[dis.patient_id] = _compute_readiness(
                        _loads(dis.readiness_items_json, [])
                    )["readiness_status"]

            for m in members_payload:
                pid = m["patient_id"]
                m["pending_tasks_count"] = task_counts.get(pid, 0)
                m["active_medications_count"] = med_counts.get(pid, 0)
                m["discharge_readiness"] = readiness_map.get(pid)

        await session.commit()

    live_count = sum(1 for m in members_payload if m["monitoring_status"] == "LIVE")
    delayed_or_hist_count = sum(
        1 for m in members_payload if m["monitoring_status"] in ("SIGNAL_DELAYED", "HISTORICAL_ONLY", "NO_TELEMETRY")
    )
    consented_count = sum(1 for m in members_payload if m["consent_granted"])
    pending_in_out = sum(
        1 for i in (incoming_invitations + outgoing_invitations) if i["status"] == "PENDING"
    )

    return {
        "actor": {
            "user_id": actor.user_id,
            "role": "caregiver" if actor.is_legacy_dev else actor.role,
            "email": actor.email,
            "is_legacy_dev": actor.is_legacy_dev,
        },
        "summary": {
            "total_members": len(members_payload),
            "consented_members": consented_count,
            "pending_consent_members": len(members_payload) - consented_count,
            "live_members": live_count,
            "stale_or_offline_members": delayed_or_hist_count,
            "active_alert_count": len(consolidated_alerts),
            "pending_invitation_count": pending_in_out,
        },
        "members": members_payload,
        "consolidated_alerts": consolidated_alerts,
        "incoming_invitations": incoming_invitations,
        "outgoing_invitations": outgoing_invitations,
    }


@router.post("/members/managed", status_code=status.HTTP_201_CREATED)
async def create_managed_family_member(
    payload: CreateManagedMemberRequest,
    actor: AuthenticatedActor = Depends(get_current_actor),
) -> dict[str, Any]:
    """
    Create and link a brand-new managed family member profile under the caller's primary guardianship.

    Refuses to claim any already-existing patient_id, user, consent record, or telemetry history so
    a caregiver can never hijack an existing patient account. Consent starts NOT_GRANTED.
    """
    _require_family_actor(actor)
    if not actor.is_legacy_dev and actor.role != "caregiver":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Caregiver role required to add managed family members.",
        )

    if payload.email and not payload.password:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="A password (at least 10 characters) is required when provisioning a login email.",
        )
    if payload.password and not payload.email:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="An email address is required when providing a password.",
        )

    new_pid = payload.patient_id or f"member_{uuid4().hex[:10]}"
    rel = _normalize_relationship(payload.relationship)

    async with async_session() as session:
        existing_user = (
            await session.execute(select(UserRow).where(UserRow.user_id == new_pid))
        ).scalar_one_or_none()
        existing_link = (
            await session.execute(
                select(CaregiverPatientLinkRow).where(CaregiverPatientLinkRow.patient_id == new_pid).limit(1)
            )
        ).scalar_one_or_none()
        existing_consent = (
            await session.execute(select(ConsentRecordRow).where(ConsentRecordRow.user_id == new_pid))
        ).scalar_one_or_none()
        existing_hist = (
            await session.execute(
                select(RiskScoreHistoryRow.id).where(RiskScoreHistoryRow.user_id == new_pid).limit(1)
            )
        ).scalar_one_or_none()

        if any(x is not None for x in (existing_user, existing_link, existing_consent, existing_hist)):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Identifier '{new_pid}' already exists in the system. "
                    "Use Send Invitation instead of creating a duplicate managed profile."
                ),
            )

    account_created = False
    if payload.email and payload.password:
        try:
            await provision_user_account(
                user_id=new_pid,
                email=payload.email,
                password=payload.password,
                role="patient",
                display_name=payload.display_name,
            )
            account_created = True
        except ValueError as exc:
            raise HTTPException(status_code=409 if "already" in str(exc).lower() else 422, detail=str(exc))

    try:
        link = await link_caregiver_patient(
            caregiver_id=actor.user_id,
            patient_id=new_pid,
            access_level="primary_guardian",
            granted_by=actor.user_id,
            relationship=rel,
            member_display_name=payload.display_name,
            allow_legacy_dev=actor.is_legacy_dev,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    return {
        "status": "linked",
        "patient_id": link.patient_id,
        "display_name": payload.display_name,
        "relationship": link.relationship,
        "access_level": link.access_level,
        "account_created": account_created,
        "consent_status": "NOT_GRANTED",
    }


@router.post("/invitations", status_code=status.HTTP_201_CREATED)
async def create_family_invitation(
    payload: CreateFamilyInvitationRequest,
    actor: AuthenticatedActor = Depends(get_current_actor),
) -> dict[str, Any]:
    """
    Create a persisted PENDING family/caregiver invitation.

    Supports:
    - Caregiver inviting an existing patient (by email or patient_id) to link under caregiver access.
    - Patient inviting a caregiver (by email) to link to their own patient record.
    - Primary guardian inviting a secondary caregiver (by email) for an assigned patient.
    """
    _require_family_actor(actor)
    now = datetime.now(timezone.utc)
    rel = _normalize_relationship(payload.relationship)

    norm_email: Optional[str] = None
    if payload.invitee_email and payload.invitee_email.strip():
        try:
            norm_email = normalize_email(payload.invitee_email)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))

    if not norm_email and not payload.target_patient_id:
        raise HTTPException(
            status_code=422,
            detail="Provide either an invitee email or target patient ID.",
        )

    async with async_session() as session:
        target_patient_id = payload.target_patient_id
        target_caregiver_id: Optional[str] = None
        requested_level = payload.requested_access_level

        if actor.role == "patient" and not actor.is_legacy_dev:
            # Patient inviting a caregiver for themselves
            target_patient_id = actor.user_id
            if not norm_email:
                raise HTTPException(status_code=422, detail="Caregiver email is required.")
            cg_user = (
                await session.execute(select(UserRow).where(UserRow.email == norm_email))
            ).scalar_one_or_none()
            if cg_user is None or cg_user.role != "caregiver" or not cg_user.is_active:
                raise HTTPException(status_code=404, detail="Target caregiver account not found.")
            target_caregiver_id = cg_user.user_id
        else:
            # Caregiver / legacy_dev inviting either:
            # 1) Secondary caregiver for an already-assigned patient
            # 2) Existing patient account to join this caregiver's family dashboard
            target_user = None
            if norm_email:
                target_user = (
                    await session.execute(select(UserRow).where(UserRow.email == norm_email))
                ).scalar_one_or_none()

            if target_user is not None and target_user.role == "caregiver":
                if not target_patient_id:
                    raise HTTPException(
                        status_code=422,
                        detail="Select which linked patient you are inviting this caregiver to support.",
                    )
                if not actor.is_legacy_dev:
                    my_link = (
                        await session.execute(
                            select(CaregiverPatientLinkRow).where(
                                CaregiverPatientLinkRow.caregiver_id == actor.user_id,
                                CaregiverPatientLinkRow.patient_id == target_patient_id,
                                CaregiverPatientLinkRow.status == "ACTIVE",
                                CaregiverPatientLinkRow.access_level == "primary_guardian",
                            )
                        )
                    ).scalar_one_or_none()
                    if my_link is None:
                        raise HTTPException(
                            status_code=403,
                            detail="Primary guardian permission required to invite another caregiver.",
                        )
                    display_label = payload.member_display_name or my_link.member_display_name or target_patient_id
                else:
                    display_label = payload.member_display_name or target_patient_id
                target_caregiver_id = target_user.user_id
                requested_level = "secondary_caregiver"
            else:
                if target_user is not None:
                    if target_user.role != "patient" or not target_user.is_active:
                        raise HTTPException(status_code=404, detail="Target patient account not found.")
                    if target_patient_id and target_patient_id != target_user.user_id:
                        raise HTTPException(
                            status_code=422,
                            detail="Provided patient ID does not match the invitee email account.",
                        )
                    target_patient_id = target_user.user_id
                    if not payload.member_display_name and target_user.display_name:
                        display_label = target_user.display_name
                    else:
                        display_label = payload.member_display_name
                else:
                    if norm_email:
                        # Do not allow silent claim; email must belong to an existing account unless patient_id given for link-token invite
                        raise HTTPException(
                            status_code=404,
                            detail="No active account found for that email address. Use 'Add Managed Member' for someone without an account.",
                        )
                    assert target_patient_id is not None
                    p_user = (
                        await session.execute(select(UserRow).where(UserRow.user_id == target_patient_id))
                    ).scalar_one_or_none()
                    if p_user is not None:
                        if p_user.role != "patient" or not p_user.is_active:
                            raise HTTPException(status_code=404, detail="Target patient account not found.")
                        norm_email = p_user.email
                    elif not actor.is_legacy_dev:
                        raise HTTPException(
                            status_code=404,
                            detail="Patient account not found. Invite by registered email or create a managed profile.",
                        )
                    display_label = payload.member_display_name or (p_user.display_name if p_user else target_patient_id)

                target_caregiver_id = actor.user_id

            if target_user is not None and target_user.role == "caregiver":
                display_label = display_label or payload.member_display_name or target_patient_id

        assert target_patient_id is not None

        await _expire_pending_invitations(session, now)

        # Reject duplicate unexpired PENDING invitations for the same target
        dup_filters = [
            FamilyInvitationRow.target_patient_id == target_patient_id,
            FamilyInvitationRow.status == "PENDING",
        ]
        if target_caregiver_id:
            dup_filters.append(FamilyInvitationRow.target_caregiver_id == target_caregiver_id)
        if norm_email:
            dup_filters.append(FamilyInvitationRow.invitee_email == norm_email)
        existing_pending = (
            await session.execute(select(FamilyInvitationRow).where(*dup_filters).limit(1))
        ).scalar_one_or_none()
        if existing_pending is not None:
            raise HTTPException(
                status_code=409,
                detail="An active pending invitation already exists for this recipient and family member.",
            )

        # Prevent duplicate primary guardian conflict upfront when requesting primary_guardian
        if requested_level == "primary_guardian" and target_caregiver_id:
            existing_primary = (
                await session.execute(
                    select(CaregiverPatientLinkRow).where(
                        CaregiverPatientLinkRow.patient_id == target_patient_id,
                        CaregiverPatientLinkRow.access_level == "primary_guardian",
                        CaregiverPatientLinkRow.status == "ACTIVE",
                        CaregiverPatientLinkRow.caregiver_id != target_caregiver_id,
                    )
                )
            ).scalar_one_or_none()
            if existing_primary is not None:
                raise HTTPException(
                    status_code=409,
                    detail=f"Patient '{target_patient_id}' already has an active primary guardian.",
                )

        # Check if already actively linked
        if target_caregiver_id:
            already_linked = (
                await session.execute(
                    select(CaregiverPatientLinkRow).where(
                        CaregiverPatientLinkRow.caregiver_id == target_caregiver_id,
                        CaregiverPatientLinkRow.patient_id == target_patient_id,
                        CaregiverPatientLinkRow.status == "ACTIVE",
                    )
                )
            ).scalar_one_or_none()
            if already_linked is not None:
                raise HTTPException(
                    status_code=409,
                    detail=f"'{target_patient_id}' is already actively linked to that caregiver.",
                )

        raw_token = f"fami_{secrets.token_urlsafe(24)}"
        inv = FamilyInvitationRow(
            invitation_id=f"finv_{uuid4().hex[:12]}",
            inviter_user_id=actor.user_id,
            inviter_role="legacy_dev" if actor.is_legacy_dev else actor.role,
            invitee_email=norm_email,
            target_patient_id=target_patient_id,
            target_caregiver_id=target_caregiver_id,
            relationship=rel,
            member_display_name=(display_label or target_patient_id).strip()[:80],
            requested_access_level=requested_level,
            invite_token_hash=hash_opaque_token(raw_token),
            status="PENDING",
            consent_granted_on_accept=False,
            created_at=now,
            expires_at=now + timedelta(days=INVITE_TTL_DAYS),
        )
        session.add(inv)
        await session.commit()

    return _serialize_invitation(inv, raw_token=raw_token)


@router.get("/invitations/token/{invite_token}")
async def inspect_invitation_by_token(
    invite_token: str,
    request: Request,
    actor: AuthenticatedActor = Depends(get_current_actor),
) -> dict[str, Any]:
    """Inspect non-sensitive invitation metadata by shareable token prior to acceptance/rejection."""
    enforce_https_request(request)
    _require_family_actor(actor)
    now = datetime.now(timezone.utc)
    tok_hash = hash_opaque_token(invite_token.strip())

    async with async_session() as session:
        inv = (
            await session.execute(
                select(FamilyInvitationRow).where(FamilyInvitationRow.invite_token_hash == tok_hash)
            )
        ).scalar_one_or_none()
        if inv is None:
            raise HTTPException(status_code=404, detail="Invitation token not found.")

        exp = _norm_utc(inv.expires_at)
        if inv.status == "PENDING" and exp is not None and now > exp:
            inv.status = "EXPIRED"
            await session.commit()
        if inv.status == "EXPIRED":
            raise HTTPException(status_code=410, detail="Invitation has expired.")
        if inv.status in ("REVOKED", "DECLINED", "ACCEPTED"):
            raise HTTPException(status_code=409, detail=f"Invitation is already {inv.status.lower()}.")

        inviter = (
            await session.execute(select(UserRow).where(UserRow.user_id == inv.inviter_user_id))
        ).scalar_one_or_none()
        inviter_name = (inviter.display_name or inviter.email) if inviter else inv.inviter_user_id

    return _serialize_invitation(inv, inviter_name=inviter_name)


@router.post("/invitations/respond")
async def respond_to_family_invitation(
    payload: RespondFamilyInvitationRequest,
    request: Request,
    actor: AuthenticatedActor = Depends(get_current_actor),
) -> dict[str, Any]:
    """Accept or decline a pending family invitation as the authorized recipient."""
    enforce_https_request(request)
    _require_family_actor(actor)
    if not payload.invitation_id and not payload.invite_token:
        raise HTTPException(status_code=422, detail="Either invitation_id or invite_token is required.")

    now = datetime.now(timezone.utc)
    async with async_session() as session:
        if payload.invite_token:
            tok_hash = hash_opaque_token(payload.invite_token.strip())
            inv = (
                await session.execute(
                    select(FamilyInvitationRow).where(FamilyInvitationRow.invite_token_hash == tok_hash)
                )
            ).scalar_one_or_none()
        else:
            inv = (
                await session.execute(
                    select(FamilyInvitationRow).where(
                        FamilyInvitationRow.invitation_id == payload.invitation_id
                    )
                )
            ).scalar_one_or_none()

        if inv is None:
            raise HTTPException(status_code=404, detail="Invitation not found.")

        exp = _norm_utc(inv.expires_at)
        if inv.status == "PENDING" and exp is not None and now > exp:
            inv.status = "EXPIRED"
            await session.commit()
            raise HTTPException(status_code=410, detail="Invitation has expired.")
        if inv.status != "PENDING":
            raise HTTPException(status_code=409, detail=f"Invitation is already {inv.status.lower()}.")

        # Verify caller is the authorized recipient (in legacy_dev allow token-based test acceptance)
        if not actor.is_legacy_dev:
            is_target_patient = actor.role == "patient" and actor.user_id == inv.target_patient_id
            is_target_cg = actor.role == "caregiver" and (
                actor.user_id == inv.target_caregiver_id
                or (inv.invitee_email and actor.email and actor.email.lower() == inv.invitee_email.lower())
            )
            is_email_match = bool(
                inv.invitee_email and actor.email and actor.email.lower() == inv.invitee_email.lower()
            )
            if not (is_target_patient or is_target_cg or is_email_match) or actor.user_id == inv.inviter_user_id:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Only the intended invitation recipient may respond.",
                )

        if payload.action == "decline":
            inv.status = "DECLINED"
            inv.responded_at = now
            await session.commit()
            return _serialize_invitation(inv)

        # Action == accept
        caregiver_to_link = inv.target_caregiver_id or inv.inviter_user_id
        if inv.inviter_role == "patient" and actor.role == "caregiver" and not actor.is_legacy_dev:
            caregiver_to_link = actor.user_id

        # Mark accepted inside same flow before linking
        inv.status = "ACCEPTED"
        inv.responded_at = now
        inv.consent_granted_on_accept = bool(payload.grant_end_user_consent)
        await session.commit()

    try:
        link = await link_caregiver_patient(
            caregiver_id=caregiver_to_link,
            patient_id=inv.target_patient_id,
            access_level=inv.requested_access_level,
            granted_by=actor.user_id,
            relationship=inv.relationship,
            member_display_name=inv.member_display_name or inv.target_patient_id,
            allow_legacy_dev=(actor.is_legacy_dev or caregiver_to_link == "__legacy_dev__"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc))

    # Optional end-user consent acknowledgement when patient accepts (never fabricates guardian consent!)
    if payload.grant_end_user_consent:
        async with async_session() as session:
            existing_consent = (
                await session.execute(
                    select(ConsentRecordRow).where(ConsentRecordRow.user_id == inv.target_patient_id)
                )
            ).scalar_one_or_none()
            if existing_consent is not None and existing_consent.end_user_consent_applicable:
                existing_consent.end_user_granted = True
                existing_consent.end_user_granted_at = now
                existing_consent.updated_by = actor.user_id
                await session.commit()

    return {
        **_serialize_invitation(inv),
        "linked": {
            "caregiver_id": link.caregiver_id,
            "patient_id": link.patient_id,
            "access_level": link.access_level,
            "relationship": link.relationship,
        },
    }


@router.delete("/invitations/{invitation_id}")
async def cancel_family_invitation(
    invitation_id: str,
    actor: AuthenticatedActor = Depends(get_current_actor),
) -> dict[str, Any]:
    """Inviter cancels an outgoing PENDING family invitation."""
    _require_family_actor(actor)
    safe_id = validate_safe_identifier(invitation_id, "invitation_id")
    now = datetime.now(timezone.utc)

    async with async_session() as session:
        inv = (
            await session.execute(
                select(FamilyInvitationRow).where(FamilyInvitationRow.invitation_id == safe_id)
            )
        ).scalar_one_or_none()
        if inv is None:
            raise HTTPException(status_code=404, detail="Invitation not found.")
        if not actor.is_legacy_dev and inv.inviter_user_id != actor.user_id:
            raise HTTPException(status_code=403, detail="Only the inviter can cancel this invitation.")
        if inv.status != "PENDING":
            raise HTTPException(status_code=409, detail=f"Invitation is already {inv.status.lower()}.")
        inv.status = "REVOKED"
        inv.revoked_at = now
        await session.commit()

    return {"status": "revoked", "invitation_id": safe_id}


@router.delete("/members/{patient_id}")
async def remove_family_member_link(
    patient_id: str,
    caregiver_id: Optional[str] = Query(default=None),
    confirm_unlink: bool = Query(default=True),
    actor: AuthenticatedActor = Depends(get_current_actor),
) -> dict[str, Any]:
    """
    Remove a linked family member / revoke caregiver access for `patient_id`.

    - Caregivers revoke their own link (or secondary caregivers when caller is primary_guardian).
    - Patients can revoke an assigned caregiver link via `caregiver_id` on their own `patient_id`.
    - Historical telemetry/records remain governed by consent & retention lifecycle (never silently wiped).
    """
    _require_family_actor(actor)
    safe_pid = validate_safe_identifier(patient_id, "patient_id")
    now = datetime.now(timezone.utc)

    if actor.role == "patient" and not actor.is_legacy_dev:
        if actor.user_id != safe_pid:
            raise HTTPException(status_code=403, detail="Patients may only manage caregivers on their own account.")
        if not caregiver_id:
            raise HTTPException(status_code=422, detail="caregiver_id query parameter is required.")
        target_cg = validate_safe_identifier(caregiver_id, "caregiver_id")
    elif caregiver_id:
        target_cg = validate_safe_identifier(caregiver_id, "caregiver_id")
        if not actor.is_legacy_dev and target_cg != actor.user_id:
            # Caller must be primary_guardian of safe_pid to revoke another caregiver
            async with async_session() as session:
                caller_link = (
                    await session.execute(
                        select(CaregiverPatientLinkRow).where(
                            CaregiverPatientLinkRow.caregiver_id == actor.user_id,
                            CaregiverPatientLinkRow.patient_id == safe_pid,
                            CaregiverPatientLinkRow.status == "ACTIVE",
                            CaregiverPatientLinkRow.access_level == "primary_guardian",
                        )
                    )
                ).scalar_one_or_none()
            if caller_link is None:
                raise HTTPException(
                    status_code=403,
                    detail="Primary guardian authorization required to remove another caregiver.",
                )
    else:
        target_cg = actor.user_id

    if not confirm_unlink:
        raise HTTPException(status_code=400, detail="Explicit confirmation is required to unlink a member.")

    async with async_session() as session:
        link = (
            await session.execute(
                select(CaregiverPatientLinkRow).where(
                    CaregiverPatientLinkRow.caregiver_id == target_cg,
                    CaregiverPatientLinkRow.patient_id == safe_pid,
                    CaregiverPatientLinkRow.status == "ACTIVE",
                )
            )
        ).scalar_one_or_none()
        if link is None:
            raise HTTPException(status_code=404, detail="Active family member link not found.")

        link.status = "REVOKED"
        link.revoked_at = now
        await session.commit()

    await close_actor_patient_connections(target_cg, safe_pid, code=1008, reason="Family member link revoked")
    return {
        "status": "revoked",
        "patient_id": safe_pid,
        "caregiver_id": target_cg,
    }
