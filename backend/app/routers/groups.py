"""
Multi-Member Care Group API Endpoints (Batch A3).

Supports persistent named groups (Family, School Trip, Care Group), primary-guardian
member management, existing Trusted Companion integration, and a live group-location
snapshot strictly respecting consent, RBAC, patient isolation, and URL coordinate privacy.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
import math
from typing import Any, List, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import delete, desc, select

from app.db import (
    CareGroupMemberRow,
    CareGroupRow,
    CompanionSessionRow,
    RiskScoreHistoryRow,
    async_session,
)
from app.models import CompanionSessionStatus, validate_safe_identifier
from app.routers.companion import _reject_coordinate_query_params, haversine_meters
from app.routers.consent import is_consented
from app.routers.risk_history import _extract_location
from app.services.auth_service import (
    AuthenticatedActor,
    authorize_patient_access,
    get_current_actor,
)
from app.services.telemetry_monitor import get_patient_op_lock

router = APIRouter()

COHESION_THRESHOLD_METERS = 50.0
LIVE_FIX_STALE_SECONDS = 60.0


class CareGroupType(str, Enum):
    FAMILY = "family"
    SCHOOL_TRIP = "school_trip"
    CARE_GROUP = "care_group"


_GROUP_TYPE_ALIASES: dict[str, CareGroupType] = {
    "family": CareGroupType.FAMILY,
    "school_trip": CareGroupType.SCHOOL_TRIP,
    "school trip": CareGroupType.SCHOOL_TRIP,
    "school-trip": CareGroupType.SCHOOL_TRIP,
    "care_group": CareGroupType.CARE_GROUP,
    "care group": CareGroupType.CARE_GROUP,
    "care-group": CareGroupType.CARE_GROUP,
}


def _normalize_group_type(value: Any) -> CareGroupType:
    if isinstance(value, CareGroupType):
        return value
    if isinstance(value, str):
        cleaned = " ".join(value.strip().lower().split())
        if cleaned in _GROUP_TYPE_ALIASES:
            return _GROUP_TYPE_ALIASES[cleaned]
    raise ValueError("Unsupported group_type. Must be one of: family, school_trip, care_group.")


class CareGroupMemberRole(str, Enum):
    PATIENT = "patient"
    PRIMARY_CAREGIVER = "primary_caregiver"
    SECONDARY_COMPANION = "secondary_companion"


class GroupMemberCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    member_id: str
    display_label: str = Field(..., min_length=1, max_length=80)
    member_role: CareGroupMemberRole = CareGroupMemberRole.SECONDARY_COMPANION
    companion_session_id: Optional[str] = None

    @field_validator("member_id")
    @classmethod
    def _val_member_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "member_id")

    @field_validator("display_label")
    @classmethod
    def _val_label(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("display_label must not be empty.")
        return trimmed

    @field_validator("companion_session_id")
    @classmethod
    def _val_comp_sid(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not value.strip():
            return None
        return validate_safe_identifier(value, "companion_session_id")


class CareGroupCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=100)
    group_type: CareGroupType = CareGroupType.FAMILY
    primary_patient_id: str
    members: list[GroupMemberCreate] = Field(default_factory=list, max_length=25)

    @field_validator("name")
    @classmethod
    def _val_name(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Group name must not be empty.")
        return trimmed

    @field_validator("group_type", mode="before")
    @classmethod
    def _val_group_type(cls, value: Any) -> CareGroupType:
        return _normalize_group_type(value)

    @field_validator("primary_patient_id")
    @classmethod
    def _val_pat_id(cls, value: str) -> str:
        return validate_safe_identifier(value, "primary_patient_id")


class CareGroupMemberResponse(BaseModel):
    member_id: str
    display_label: str
    member_role: CareGroupMemberRole
    companion_session_id: Optional[str] = None
    created_at: datetime


class CareGroupSummary(BaseModel):
    group_id: str
    name: str
    group_type: CareGroupType
    primary_patient_id: str
    created_by: str
    is_active: bool
    created_at: datetime
    updated_at: datetime
    members: list[CareGroupMemberResponse] = Field(default_factory=list)


class LiveGroupMemberState(BaseModel):
    member_id: str
    display_label: str
    member_role: CareGroupMemberRole
    companion_session_id: Optional[str] = None
    location_status: str  # LIVE | STALE | NO_DEVICE_FIX | ACCESS_RESTRICTED
    lat: Optional[float] = None
    lng: Optional[float] = None
    accuracy_m: Optional[float] = None
    last_seen_at: Optional[datetime] = None
    distance_from_primary_m: Optional[float] = None
    cohesion_status: str  # PRIMARY | TOGETHER | SEPARATED | UNVERIFIED


class LiveGroupSnapshot(BaseModel):
    group_id: str
    name: str
    group_type: CareGroupType
    primary_patient_id: str
    threshold_meters: float = COHESION_THRESHOLD_METERS
    overall_cohesion_status: str  # TOGETHER | SEPARATED | UNVERIFIED
    evaluated_at: datetime
    members: list[LiveGroupMemberState]


def _norm_utc(dt: Optional[datetime]) -> Optional[datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_id(value: str, field_name: str) -> str:
    try:
        return validate_safe_identifier(value, field_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _can_actor_read_member_patient(actor: AuthenticatedActor, patient_id: str) -> bool:
    if not await is_consented(patient_id):
        return False
    try:
        await authorize_patient_access(actor, patient_id, action="read_patient_data")
        return True
    except HTTPException:
        return False


def _serialize_group(row: CareGroupRow, members: list[CareGroupMemberRow]) -> CareGroupSummary:
    return CareGroupSummary(
        group_id=row.group_id,
        name=row.name,
        group_type=CareGroupType(row.group_type),
        primary_patient_id=row.primary_patient_id,
        created_by=row.created_by,
        is_active=bool(row.is_active),
        created_at=_norm_utc(row.created_at) or datetime.now(timezone.utc),
        updated_at=_norm_utc(row.updated_at) or datetime.now(timezone.utc),
        members=[
            CareGroupMemberResponse(
                member_id=m.member_id,
                display_label=m.display_label,
                member_role=CareGroupMemberRole(m.member_role),
                companion_session_id=m.companion_session_id,
                created_at=_norm_utc(m.created_at) or datetime.now(timezone.utc),
            )
            for m in members
        ],
    )


async def _validate_member_addition(
    session,
    *,
    actor: AuthenticatedActor,
    group: CareGroupRow,
    item: GroupMemberCreate,
) -> None:
    if item.member_role == CareGroupMemberRole.PATIENT and item.member_id != group.primary_patient_id:
        allowed = await _can_actor_read_member_patient(actor, item.member_id)
        if not allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Cannot add patient '{item.member_id}' without authorized caregiver/patient "
                    "read access and patient consent."
                ),
            )
    if item.companion_session_id:
        comp = (
            await session.execute(
                select(CompanionSessionRow).where(
                    CompanionSessionRow.session_id == item.companion_session_id,
                    CompanionSessionRow.patient_id == group.primary_patient_id,
                )
            )
        ).scalar_one_or_none()
        if comp is None:
            raise HTTPException(
                status_code=404,
                detail="Referenced companion session does not belong to this group's patient.",
            )


@router.post("", response_model=CareGroupSummary, status_code=status.HTTP_201_CREATED)
async def create_care_group(
    payload: CareGroupCreate,
    request: Request,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """Create a persistent Family, School Trip, or Care Group (primary_guardian only + consent)."""
    _reject_coordinate_query_params(request)
    await authorize_patient_access(actor, payload.primary_patient_id, action="manage_safety")

    now = datetime.now(timezone.utc)
    group_id = f"group_{uuid4().hex[:12]}"

    async with get_patient_op_lock(payload.primary_patient_id):
        if not await is_consented(payload.primary_patient_id):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Consent not granted for this patient.",
            )

        async with async_session() as session:
            group_row = CareGroupRow(
                group_id=group_id,
                name=payload.name,
                group_type=payload.group_type.value,
                primary_patient_id=payload.primary_patient_id,
                created_by=actor.user_id,
                is_active=True,
                created_at=now,
                updated_at=now,
            )
            session.add(group_row)
            await session.flush()

            seen_ids: set[str] = set()
            members_rows: list[CareGroupMemberRow] = []

            # Always include primary patient in group
            primary_member = CareGroupMemberRow(
                group_id=group_id,
                member_id=payload.primary_patient_id,
                display_label=f"Patient ({payload.primary_patient_id})",
                member_role=CareGroupMemberRole.PATIENT.value,
                companion_session_id=None,
                added_by=actor.user_id,
                created_at=now,
            )
            session.add(primary_member)
            members_rows.append(primary_member)
            seen_ids.add(payload.primary_patient_id)

            for item in payload.members:
                if item.member_id in seen_ids:
                    continue
                await _validate_member_addition(session, actor=actor, group=group_row, item=item)
                m_row = CareGroupMemberRow(
                    group_id=group_id,
                    member_id=item.member_id,
                    display_label=item.display_label,
                    member_role=item.member_role.value,
                    companion_session_id=item.companion_session_id,
                    added_by=actor.user_id,
                    created_at=now,
                )
                session.add(m_row)
                members_rows.append(m_row)
                seen_ids.add(item.member_id)

            await session.commit()

    return _serialize_group(group_row, members_rows)


@router.get("/patient/{patient_id}", response_model=List[CareGroupSummary])
async def list_patient_groups(
    patient_id: str,
    request: Request,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """List persistent care groups associated with `patient_id`."""
    _reject_coordinate_query_params(request)
    safe_pid = _validate_id(patient_id, "patient_id")
    await authorize_patient_access(actor, safe_pid, action="read_patient_data")
    if not await is_consented(safe_pid):
        raise HTTPException(status_code=403, detail="Consent not granted or revoked for this patient.")

    async with async_session() as session:
        groups = (
            await session.execute(
                select(CareGroupRow)
                .where(
                    CareGroupRow.primary_patient_id == safe_pid,
                    CareGroupRow.is_active.is_(True),
                )
                .order_by(CareGroupRow.created_at.desc())
            )
        ).scalars().all()
        if not groups:
            return []

        group_ids = [g.group_id for g in groups]
        all_members = (
            await session.execute(
                select(CareGroupMemberRow)
                .where(CareGroupMemberRow.group_id.in_(group_ids))
                .order_by(CareGroupMemberRow.id.asc())
            )
        ).scalars().all()

    by_group: dict[str, list[CareGroupMemberRow]] = {}
    for m in all_members:
        by_group.setdefault(m.group_id, []).append(m)
    return [_serialize_group(g, by_group.get(g.group_id, [])) for g in groups]


@router.get("/{group_id}", response_model=CareGroupSummary)
async def get_care_group(
    group_id: str,
    request: Request,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    _reject_coordinate_query_params(request)
    safe_gid = _validate_id(group_id, "group_id")

    async with async_session() as session:
        group = (
            await session.execute(select(CareGroupRow).where(CareGroupRow.group_id == safe_gid))
        ).scalar_one_or_none()
        if group is None:
            raise HTTPException(status_code=404, detail="Care group not found.")
        await authorize_patient_access(actor, group.primary_patient_id, action="read_patient_data")
        if not await is_consented(group.primary_patient_id):
            raise HTTPException(status_code=403, detail="Consent not granted for this patient.")
        members = (
            await session.execute(
                select(CareGroupMemberRow)
                .where(CareGroupMemberRow.group_id == safe_gid)
                .order_by(CareGroupMemberRow.id.asc())
            )
        ).scalars().all()

    return _serialize_group(group, members)


@router.post("/{group_id}/members", response_model=CareGroupSummary)
async def add_group_member(
    group_id: str,
    payload: GroupMemberCreate,
    request: Request,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """Add a patient, caregiver, or linked companion session to a group (primary_guardian only)."""
    _reject_coordinate_query_params(request)
    safe_gid = _validate_id(group_id, "group_id")

    async with async_session() as session:
        group = (
            await session.execute(select(CareGroupRow).where(CareGroupRow.group_id == safe_gid))
        ).scalar_one_or_none()
        if group is None:
            raise HTTPException(status_code=404, detail="Care group not found.")
        owner_pid = group.primary_patient_id

    await authorize_patient_access(actor, owner_pid, action="manage_safety")

    async with get_patient_op_lock(owner_pid):
        if not await is_consented(owner_pid):
            raise HTTPException(status_code=403, detail="Consent not granted for this patient.")
        async with async_session() as session:
            group = (
                await session.execute(select(CareGroupRow).where(CareGroupRow.group_id == safe_gid))
            ).scalar_one_or_none()
            if group is None:
                raise HTTPException(status_code=404, detail="Care group not found.")

            existing = (
                await session.execute(
                    select(CareGroupMemberRow).where(
                        CareGroupMemberRow.group_id == safe_gid,
                        CareGroupMemberRow.member_id == payload.member_id,
                    )
                )
            ).scalar_one_or_none()
            if existing is not None:
                raise HTTPException(status_code=409, detail="Member is already part of this group.")

            await _validate_member_addition(session, actor=actor, group=group, item=payload)

            now = datetime.now(timezone.utc)
            new_member = CareGroupMemberRow(
                group_id=safe_gid,
                member_id=payload.member_id,
                display_label=payload.display_label,
                member_role=payload.member_role.value,
                companion_session_id=payload.companion_session_id,
                added_by=actor.user_id,
                created_at=now,
            )
            session.add(new_member)
            group.updated_at = now
            await session.commit()

            members = (
                await session.execute(
                    select(CareGroupMemberRow)
                    .where(CareGroupMemberRow.group_id == safe_gid)
                    .order_by(CareGroupMemberRow.id.asc())
                )
            ).scalars().all()

    return _serialize_group(group, members)


@router.delete("/{group_id}/members/{member_id}", response_model=CareGroupSummary)
async def remove_group_member(
    group_id: str,
    member_id: str,
    request: Request,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """Remove a non-primary member from a group (primary_guardian only)."""
    _reject_coordinate_query_params(request)
    safe_gid = _validate_id(group_id, "group_id")
    safe_mid = _validate_id(member_id, "member_id")

    async with async_session() as session:
        group = (
            await session.execute(select(CareGroupRow).where(CareGroupRow.group_id == safe_gid))
        ).scalar_one_or_none()
        if group is None:
            raise HTTPException(status_code=404, detail="Care group not found.")
        owner_pid = group.primary_patient_id

    await authorize_patient_access(actor, owner_pid, action="manage_safety")
    if safe_mid == owner_pid:
        raise HTTPException(
            status_code=400,
            detail="Cannot remove the group's primary patient; delete the group instead.",
        )

    async with get_patient_op_lock(owner_pid):
        if not await is_consented(owner_pid):
            raise HTTPException(status_code=403, detail="Consent not granted for this patient.")
        async with async_session() as session:
            group = (
                await session.execute(select(CareGroupRow).where(CareGroupRow.group_id == safe_gid))
            ).scalar_one_or_none()
            if group is None:
                raise HTTPException(status_code=404, detail="Care group not found.")

            member_row = (
                await session.execute(
                    select(CareGroupMemberRow).where(
                        CareGroupMemberRow.group_id == safe_gid,
                        CareGroupMemberRow.member_id == safe_mid,
                    )
                )
            ).scalar_one_or_none()
            if member_row is None:
                raise HTTPException(status_code=404, detail="Group member not found.")

            await session.delete(member_row)
            group.updated_at = datetime.now(timezone.utc)
            await session.commit()

            members = (
                await session.execute(
                    select(CareGroupMemberRow)
                    .where(CareGroupMemberRow.group_id == safe_gid)
                    .order_by(CareGroupMemberRow.id.asc())
                )
            ).scalars().all()

    return _serialize_group(group, members)


@router.delete("/{group_id}")
async def delete_care_group(
    group_id: str,
    request: Request,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """Permanently delete a care group and its memberships (primary_guardian only)."""
    _reject_coordinate_query_params(request)
    safe_gid = _validate_id(group_id, "group_id")

    async with async_session() as session:
        group = (
            await session.execute(select(CareGroupRow).where(CareGroupRow.group_id == safe_gid))
        ).scalar_one_or_none()
        if group is None:
            raise HTTPException(status_code=404, detail="Care group not found.")
        owner_pid = group.primary_patient_id

    await authorize_patient_access(actor, owner_pid, action="manage_safety")

    async with get_patient_op_lock(owner_pid):
        if not await is_consented(owner_pid):
            raise HTTPException(status_code=403, detail="Consent not granted for this patient.")
        async with async_session() as session:
            await session.execute(
                delete(CareGroupMemberRow).where(CareGroupMemberRow.group_id == safe_gid)
            )
            res = await session.execute(
                delete(CareGroupRow).where(CareGroupRow.group_id == safe_gid)
            )
            if int(res.rowcount or 0) == 0:
                raise HTTPException(status_code=404, detail="Care group not found.")
            await session.commit()

    return {"status": "deleted", "group_id": safe_gid}


async def _resolve_latest_patient_fix(
    session,
    patient_id: str,
    now: datetime,
) -> tuple[str, Optional[float], Optional[float], Optional[float], Optional[datetime]]:
    hist = (
        await session.execute(
            select(RiskScoreHistoryRow)
            .where(RiskScoreHistoryRow.user_id == patient_id)
            .order_by(desc(RiskScoreHistoryRow.timestamp), desc(RiskScoreHistoryRow.id))
            .limit(1)
        )
    ).scalar_one_or_none()
    if hist is None:
        return "NO_DEVICE_FIX", None, None, None, None

    loc = _extract_location(hist.raw_output_json)
    ts = _norm_utc(hist.timestamp)
    if (
        loc is None
        or loc.lat is None
        or loc.lng is None
        or not (math.isfinite(loc.lat) and math.isfinite(loc.lng))
    ):
        return "NO_DEVICE_FIX", None, None, None, ts

    age_sec = (now - ts).total_seconds() if ts is not None else LIVE_FIX_STALE_SECONDS + 1
    loc_status = "LIVE" if age_sec <= LIVE_FIX_STALE_SECONDS else "STALE"
    return loc_status, float(loc.lat), float(loc.lng), None, ts


@router.get("/{group_id}/live", response_model=LiveGroupSnapshot)
async def get_live_group_snapshot(
    group_id: str,
    request: Request,
    actor: AuthenticatedActor = Depends(get_current_actor),
):
    """
    Retrieve live group member positions & cohesion relative to the primary patient.
    Strictly enforces consent and per-member patient isolation; never fabricates coordinates.
    """
    _reject_coordinate_query_params(request)
    safe_gid = _validate_id(group_id, "group_id")

    async with async_session() as session:
        group = (
            await session.execute(select(CareGroupRow).where(CareGroupRow.group_id == safe_gid))
        ).scalar_one_or_none()
        if group is None:
            raise HTTPException(status_code=404, detail="Care group not found.")
        await authorize_patient_access(actor, group.primary_patient_id, action="read_patient_data")
        if not await is_consented(group.primary_patient_id):
            raise HTTPException(status_code=403, detail="Consent not granted for this patient.")

        members = (
            await session.execute(
                select(CareGroupMemberRow)
                .where(CareGroupMemberRow.group_id == safe_gid)
                .order_by(CareGroupMemberRow.id.asc())
            )
        ).scalars().all()

        now = datetime.now(timezone.utc)
        raw_states: list[dict[str, Any]] = []

        # Query active, consented, and unexpired companion sessions for primary patient
        active_comp_res = await session.execute(
            select(CompanionSessionRow).where(
                CompanionSessionRow.patient_id == group.primary_patient_id,
                CompanionSessionRow.status == CompanionSessionStatus.ACTIVE.value,
                CompanionSessionRow.consent_granted.is_(True),
                CompanionSessionRow.expires_at > now,
            )
        )
        active_comp_by_id = {
            c.session_id: c
            for c in active_comp_res.scalars().all()
            if _norm_utc(c.expires_at) is not None and _norm_utc(c.expires_at) > now
        }

        for m in members:
            role = CareGroupMemberRole(m.member_role)
            if role == CareGroupMemberRole.PATIENT:
                if m.member_id != group.primary_patient_id and not await _can_actor_read_member_patient(actor, m.member_id):
                    raw_states.append({
                        "member_id": m.member_id,
                        "display_label": m.display_label,
                        "member_role": role,
                        "companion_session_id": m.companion_session_id,
                        "location_status": "ACCESS_RESTRICTED",
                        "lat": None,
                        "lng": None,
                        "accuracy_m": None,
                        "last_seen_at": None,
                    })
                    continue
                loc_status, lat, lng, acc, seen_at = await _resolve_latest_patient_fix(session, m.member_id, now)
                raw_states.append({
                    "member_id": m.member_id,
                    "display_label": m.display_label,
                    "member_role": role,
                    "companion_session_id": m.companion_session_id,
                    "location_status": loc_status,
                    "lat": lat,
                    "lng": lng,
                    "accuracy_m": acc,
                    "last_seen_at": seen_at,
                })
                continue

            # Companion-linked member or secondary companion
            comp_row = active_comp_by_id.get(m.companion_session_id) if m.companion_session_id else None
            if comp_row is not None and comp_row.last_companion_lat is not None and comp_row.last_companion_lng is not None:
                comp_ts = _norm_utc(comp_row.last_companion_timestamp)
                is_live = comp_ts is not None and (now - comp_ts).total_seconds() <= LIVE_FIX_STALE_SECONDS
                raw_states.append({
                    "member_id": m.member_id,
                    "display_label": comp_row.companion_alias or m.display_label,
                    "member_role": role,
                    "companion_session_id": m.companion_session_id,
                    "location_status": "LIVE" if is_live else "STALE",
                    "lat": float(comp_row.last_companion_lat),
                    "lng": float(comp_row.last_companion_lng),
                    "accuracy_m": comp_row.last_companion_accuracy_m,
                    "last_seen_at": comp_ts,
                })
            else:
                raw_states.append({
                    "member_id": m.member_id,
                    "display_label": m.display_label,
                    "member_role": role,
                    "companion_session_id": m.companion_session_id,
                    "location_status": "NO_DEVICE_FIX",
                    "lat": None,
                    "lng": None,
                    "accuracy_m": None,
                    "last_seen_at": None,
                })

    primary_state = next((s for s in raw_states if s["member_id"] == group.primary_patient_id), None)
    primary_live = bool(
        primary_state
        and primary_state["location_status"] == "LIVE"
        and primary_state["lat"] is not None
        and primary_state["lng"] is not None
    )

    out_members: list[LiveGroupMemberState] = []
    any_separated = False
    any_together = False

    for st in raw_states:
        dist_m: Optional[float] = None
        if st["member_id"] == group.primary_patient_id:
            cohesion = "PRIMARY"
        elif (
            primary_live
            and st["location_status"] == "LIVE"
            and st["lat"] is not None
            and st["lng"] is not None
        ):
            dist_m = haversine_meters(primary_state["lat"], primary_state["lng"], st["lat"], st["lng"])
            if dist_m <= COHESION_THRESHOLD_METERS:
                cohesion = "TOGETHER"
                any_together = True
            else:
                cohesion = "SEPARATED"
                any_separated = True
        else:
            cohesion = "UNVERIFIED"

        out_members.append(
            LiveGroupMemberState(
                member_id=st["member_id"],
                display_label=st["display_label"],
                member_role=st["member_role"],
                companion_session_id=st["companion_session_id"],
                location_status=st["location_status"],
                lat=st["lat"],
                lng=st["lng"],
                accuracy_m=st["accuracy_m"],
                last_seen_at=st["last_seen_at"],
                distance_from_primary_m=dist_m,
                cohesion_status=cohesion,
            )
        )

    overall = "SEPARATED" if any_separated else ("TOGETHER" if any_together else "UNVERIFIED")
    return LiveGroupSnapshot(
        group_id=group.group_id,
        name=group.name,
        group_type=CareGroupType(group.group_type),
        primary_patient_id=group.primary_patient_id,
        threshold_meters=COHESION_THRESHOLD_METERS,
        overall_cohesion_status=overall,
        evaluated_at=now,
        members=out_members,
    )
