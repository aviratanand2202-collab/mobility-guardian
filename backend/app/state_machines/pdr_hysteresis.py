"""
Pedestrian Dead Reckoning (PDR) hysteresis state machine.

Implements the Schmitt-trigger thresholds from spec §2.5 to prevent state
churn when net displacement hovers near a boundary. Activated when
signal_status.state == DEGRADED_SIGNAL (HDOP > 20m), using fused
accelerometer + gyroscope net displacement in place of GPS.

Thresholds (fixed, do not tune without updating docs/limitations.md and
re-deriving the detection-delay bound in §4):

    Tier 0 (INDOOR_PACING)         -> escalate to Tier 1 at  > 27m
    Tier 1 (ZONE_TRANSITION)       -> de-escalate to Tier 0 at < 23m
                                       escalate to Tier 2 at   > 52m
    Tier 2 (UNTRACKED_DISPLACEMENT)-> de-escalate to Tier 1 at < 48m

Max blind-spot duration is 15 minutes (enforced by the caller - see
degraded_signal.py - not by this state machine).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import async_session, PDRStateRow


def _normalize_utc(value: datetime | None) -> datetime | None:
    """Normalize naive or offset datetimes consistently to UTC."""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class PDRTier(str, Enum):
    INDOOR_PACING = "INDOOR_PACING"
    ZONE_TRANSITION = "ZONE_TRANSITION"
    UNTRACKED_DISPLACEMENT = "UNTRACKED_DISPLACEMENT"


# Hysteresis bounds (meters), per spec §2.5
ESCALATE_TIER0_TO_TIER1_M = 27.0
DEESCALATE_TIER1_TO_TIER0_M = 23.0
ESCALATE_TIER1_TO_TIER2_M = 52.0
DEESCALATE_TIER2_TO_TIER1_M = 48.0


@dataclass
class PDRState:
    tier: PDRTier = PDRTier.INDOOR_PACING
    last_evaluated_at: datetime | None = None

    def should_apply(self, timestamp: datetime | None = None) -> bool:
        """Return True iff `timestamp` is strictly newer than `last_evaluated_at` (or unguarded)."""
        normalized_ts = _normalize_utc(timestamp)
        current_watermark = _normalize_utc(self.last_evaluated_at)
        if normalized_ts is None or current_watermark is None:
            return True
        return normalized_ts > current_watermark

    def update(self, net_displacement_m: float, timestamp: datetime | None = None) -> PDRTier:
        """
        Apply the latest net displacement reading and return the (possibly
        unchanged) tier. When `timestamp` is provided, duplicate or out-of-order
        readings (`timestamp <= last_evaluated_at`) are ignored without mutating
        `tier` or `last_evaluated_at`.
        """
        normalized_ts = _normalize_utc(timestamp)
        if not self.should_apply(normalized_ts):
            return self.tier

        if self.tier == PDRTier.INDOOR_PACING:
            if net_displacement_m > ESCALATE_TIER0_TO_TIER1_M:
                self.tier = PDRTier.ZONE_TRANSITION

        elif self.tier == PDRTier.ZONE_TRANSITION:
            if net_displacement_m > ESCALATE_TIER1_TO_TIER2_M:
                self.tier = PDRTier.UNTRACKED_DISPLACEMENT
            elif net_displacement_m < DEESCALATE_TIER1_TO_TIER0_M:
                self.tier = PDRTier.INDOOR_PACING
            # else: stays in ZONE_TRANSITION (inside the hysteresis band)

        elif self.tier == PDRTier.UNTRACKED_DISPLACEMENT:
            if net_displacement_m < DEESCALATE_TIER2_TO_TIER1_M:
                self.tier = PDRTier.ZONE_TRANSITION
            # else: stays in UNTRACKED_DISPLACEMENT

        if normalized_ts is not None:
            self.last_evaluated_at = normalized_ts

        return self.tier

    def should_alert_caregiver(self) -> bool:
        """Tier 2 wakes GPS for a forced lock and alerts the caregiver."""
        return self.tier == PDRTier.UNTRACKED_DISPLACEMENT


async def get_or_create_state(user_id: str) -> PDRState:
    """Load a PDRState from the DB, or create a fresh one."""
    async with async_session() as session:
        result = await session.execute(
            select(PDRStateRow).where(PDRStateRow.user_id == user_id)
        )
        row = result.scalar_one_or_none()
    if row is None:
        return PDRState()
    return PDRState(
        tier=PDRTier(row.tier),
        last_evaluated_at=_normalize_utc(row.last_evaluated_at),
    )


async def save_state(
    user_id: str,
    state: PDRState,
    session: AsyncSession | None = None,
) -> PDRState:
    """
    Atomically persist a PDRState using a single conditional SQLite UPSERT so
    concurrent writers never regress `last_evaluated_at` or overwrite a newer
    `tier` with stale state. When `session` is provided, executes within the
    caller's active transaction without committing. Returns the authoritative
    persisted state.
    """
    normalized_ts = _normalize_utc(state.last_evaluated_at)
    stmt = sqlite_insert(PDRStateRow).values(
        user_id=user_id,
        tier=state.tier.value,
        last_evaluated_at=normalized_ts,
    )
    if normalized_ts is None:
        stmt = stmt.on_conflict_do_update(
            index_elements=[PDRStateRow.user_id],
            set_={"tier": stmt.excluded.tier},
            where=PDRStateRow.last_evaluated_at.is_(None),
        )
    else:
        stmt = stmt.on_conflict_do_update(
            index_elements=[PDRStateRow.user_id],
            set_={
                "tier": stmt.excluded.tier,
                "last_evaluated_at": stmt.excluded.last_evaluated_at,
            },
            where=(
                PDRStateRow.last_evaluated_at.is_(None)
                | (PDRStateRow.last_evaluated_at < stmt.excluded.last_evaluated_at)
            ),
        )

    if session is not None:
        await session.execute(stmt)
        await session.flush()
        result = await session.execute(
            select(PDRStateRow)
            .where(PDRStateRow.user_id == user_id)
            .execution_options(populate_existing=True)
        )
        row = result.scalar_one()
    else:
        async with async_session() as own_session:
            await own_session.execute(stmt)
            await own_session.commit()
            result = await own_session.execute(
                select(PDRStateRow).where(PDRStateRow.user_id == user_id)
            )
            row = result.scalar_one()
    return PDRState(
        tier=PDRTier(row.tier),
        last_evaluated_at=_normalize_utc(row.last_evaluated_at),
    )

