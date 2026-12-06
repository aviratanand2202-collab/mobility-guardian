"""
Async SQLAlchemy database setup for SQLite persistence.

Tables defined here are internal ORM models for the persistence layer.
They are NOT Pydantic models and do not modify app/models.py.
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
import os
from pathlib import Path

from sqlalchemy import Boolean, Column, DateTime, Float, Index, Integer, String, Text, event, select, text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

# Resolve the data directory relative to this file's location so it works
# regardless of the working directory uvicorn is launched from.
_DATA_DIR = Path(__file__).resolve().parent / "data"
_DB_PATH = Path(os.getenv("DATABASE_PATH", str(_DATA_DIR / "app.db")))
_DB_URL = os.getenv("DATABASE_URL", f"sqlite+aiosqlite:///{_DB_PATH}")

engine = create_async_engine(_DB_URL, echo=False)


@event.listens_for(engine.sync_engine, "connect")
def _configure_sqlite_connection(dbapi_conn, _connection_record) -> None:
    """Apply safe SQLite concurrency PRAGMAs (busy_timeout, foreign_keys, WAL for file DBs)."""
    cursor = dbapi_conn.cursor()
    try:
        cursor.execute("PRAGMA busy_timeout = 5000")
        cursor.execute("PRAGMA foreign_keys = ON")
        if ":memory:" not in _DB_URL:
            cursor.execute("PRAGMA journal_mode = WAL")
            cursor.execute("PRAGMA synchronous = NORMAL")
    finally:
        cursor.close()


async_session = async_sessionmaker(
    engine, class_=AsyncSession, expire_on_commit=False
)


class Base(DeclarativeBase):
    pass


# ---------- Consent table ----------

class ConsentRecordRow(Base):
    """Mirrors the ConsentRecord Pydantic model (flattened nested objects)."""
    __tablename__ = "consent_records"

    user_id = Column(String, primary_key=True)
    guardian_granted = Column(Boolean, nullable=False)
    guardian_granted_at = Column(DateTime(timezone=True), nullable=False)
    guardian_id = Column(String, nullable=False)
    end_user_consent_applicable = Column(Boolean, nullable=False)
    end_user_granted = Column(Boolean, nullable=True)
    end_user_granted_at = Column(DateTime(timezone=True), nullable=True)
    data_retention_ack = Column(Boolean, nullable=False, default=False)
    safe_zones_managed = Column(Boolean, nullable=False, default=False)
    last_valid_evaluated_at = Column(DateTime(timezone=True), nullable=True)
    last_valid_output_json = Column(Text, nullable=True)
    last_degraded_evaluated_at = Column(DateTime(timezone=True), nullable=True)
    last_degraded_output_json = Column(Text, nullable=True)
    gps_degraded_since = Column(DateTime(timezone=True), nullable=True)
    last_telemetry_received_at = Column(DateTime(timezone=True), nullable=True)
    updated_by = Column(String, nullable=True)


# ---------- Dismissal quarantine table ----------

class CellDismissalStateRow(Base):
    """Mirrors the CellDismissalState dataclass.

    dismissal_timestamps is stored as a JSON-serialized list of ISO 8601
    strings.  The list is capped at 3 entries, so a join table would be
    over-engineering.
    """
    __tablename__ = "cell_dismissal_states"

    grid_cell_id = Column(String, primary_key=True)
    decay_clock_start = Column(DateTime(timezone=True), nullable=True)
    dismissal_timestamps = Column(Text, nullable=False, default="[]")


# ---------- PDR hysteresis table ----------

class PDRStateRow(Base):
    """Mirrors the PDRState dataclass. Persists the current tier and evaluation high-water mark."""
    __tablename__ = "pdr_states"

    user_id = Column(String, primary_key=True)
    tier = Column(String, nullable=False, default="INDOOR_PACING")
    last_evaluated_at = Column(DateTime(timezone=True), nullable=True)


# ---------- Alert records table ----------

class AlertRecordRow(Base):
    """Mirrors the AlertRecord Pydantic model (flattened Dismissal)."""
    __tablename__ = "alert_records"

    alert_id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False, index=True)
    grid_cell_id = Column(String, nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False)
    alert_tier = Column(Integer, nullable=False)
    status = Column(String, nullable=False, default="PENDING")
    dismissed_at = Column(DateTime(timezone=True), nullable=True)
    dismissal_decay_clock_start = Column(DateTime(timezone=True), nullable=True)
    dismissal_count_in_window = Column(Integer, nullable=True)
    zone_id = Column(String, nullable=True, index=True)
    dismissed_by = Column(String, nullable=True)
    acknowledged_at = Column(DateTime(timezone=True), nullable=True)
    acknowledged_by = Column(String, nullable=True)
    escalated_at = Column(DateTime(timezone=True), nullable=True)
    escalated_by = Column(String, nullable=True)


# ---------- Risk score history table ----------

class RiskScoreHistoryRow(Base):
    """
    Persisted evaluation history for computed RiskScoreOutput instances.

    NOTE on Data Hygiene / Retention (per docs/limitations.md):
    This table currently has no automated retention, TTL, or pruning policy
    and will grow unbounded in long-running production environments.
    Automated background pruning and H3 rollup aggregations are flagged
    as a known system limitation for future development phases.
    """
    __tablename__ = "risk_score_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String, nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    risk_tier = Column(String, nullable=False)
    risk_score = Column(Float, nullable=False)
    polling_tier = Column(Integer, nullable=False)
    grid_cell_id = Column(String, nullable=True)
    raw_output_json = Column(Text, nullable=False)

    __table_args__ = (
        Index("ix_risk_score_history_user_timestamp", "user_id", "timestamp"),
    )


# ---------- Trusted Companion Sessions table ----------

class CompanionSessionRow(Base):
    """
    Temporary companion monitoring session.

    Privacy and Security:
    - Companion is an expiring temporary guest, NOT a permanent family member.
    - Personal ID is NEVER stored or exposed to the caregiver dashboard;
      a privacy-preserving alias (e.g. 'Trusted Companion') is used.
    - Requires explicit consent before location updates are accepted.
    """
    __tablename__ = "companion_sessions"

    session_id = Column(String, primary_key=True)
    patient_id = Column(String, nullable=False, index=True)
    caregiver_id = Column(String, nullable=False, default="caregiver_primary")
    invite_token = Column(String, nullable=False, unique=True, index=True)
    status = Column(String, nullable=False, default="PENDING_INVITE")
    created_at = Column(DateTime(timezone=True), nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    consent_granted = Column(Boolean, nullable=False, default=False)
    consent_granted_at = Column(DateTime(timezone=True), nullable=True)
    companion_alias = Column(String, nullable=False, default="Trusted Companion")
    companion_user_id = Column(String, nullable=True, index=True)
    relationship = Column(String, nullable=False, default="trusted_companion")
    last_companion_lat = Column(Float, nullable=True)
    last_companion_lng = Column(Float, nullable=True)
    last_companion_accuracy_m = Column(Float, nullable=True)
    last_companion_timestamp = Column(DateTime(timezone=True), nullable=True)


async def save_risk_history(
    user_id: str,
    timestamp: DateTime,
    risk_tier: str,
    risk_score: float,
    polling_tier: int,
    grid_cell_id: str | None,
    raw_output_json: str,
    session: AsyncSession | None = None,
) -> RiskScoreHistoryRow:
    """Persist a single computed risk output record to the history table."""
    row = RiskScoreHistoryRow(
        user_id=user_id,
        timestamp=timestamp,
        risk_tier=risk_tier,
        risk_score=risk_score,
        polling_tier=polling_tier,
        grid_cell_id=grid_cell_id,
        raw_output_json=raw_output_json,
    )
    if session is not None:
        session.add(row)
        await session.flush()
        return row
    async with async_session() as own_session:
        own_session.add(row)
        await own_session.commit()
        return row


# ---------- Wearable Readings table ----------

class WearableReadingRow(Base):
    """
    Persisted wearable biometric and device readings (e.g. heart rate).
    Decoupled from kinematic GPS telemetry, linked by user_id and timestamp.
    """
    __tablename__ = "wearable_readings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String, nullable=False, index=True)
    timestamp = Column(DateTime(timezone=True), nullable=False, index=True)
    heart_rate_bpm = Column(Integer, nullable=False)
    wear_state = Column(String, nullable=False, default="UNKNOWN")
    sensor_status = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("ix_wearable_readings_user_timestamp", "user_id", "timestamp"),
    )


# ---------- Patient-Specific Safe Zones table ----------

class SafeZoneRow(Base):
    """
    Caregiver-configured patient safe zones (e.g. Home, Company, Medical Center).
    Supports circular boundaries (center + radius) and arbitrary polygons (vertices list).
    """
    __tablename__ = "safe_zones"

    zone_id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False, index=True)
    name = Column(String, nullable=False)
    description = Column(String, nullable=True)
    geometry_type = Column(String, nullable=False, default="circle")
    center_lat = Column(Float, nullable=True)
    center_lng = Column(Float, nullable=True)
    radius_m = Column(Float, nullable=True)
    polygon_vertices_json = Column(Text, nullable=True)
    is_enabled = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))


async def save_wearable_reading(
    user_id: str,
    timestamp: datetime,
    heart_rate_bpm: int,
    wear_state: str = "UNKNOWN",
    sensor_status: str | None = None,
    session: AsyncSession | None = None,
    deduplicate_by_timestamp: bool = False,
) -> WearableReadingRow:
    """Persist a single valid wearable reading, optionally deduplicating by (user_id, timestamp)."""
    norm_ts = (
        timestamp.replace(tzinfo=timezone.utc)
        if timestamp.tzinfo is None
        else timestamp.astimezone(timezone.utc)
    )

    async def _write(target_session: AsyncSession) -> WearableReadingRow:
        if deduplicate_by_timestamp:
            existing = (
                await target_session.execute(
                    select(WearableReadingRow)
                    .where(
                        WearableReadingRow.user_id == user_id,
                        WearableReadingRow.timestamp == norm_ts,
                    )
                    .order_by(WearableReadingRow.id.asc())
                    .limit(1)
                )
            ).scalar_one_or_none()
            if existing is not None:
                return existing

        row = WearableReadingRow(
            user_id=user_id,
            timestamp=norm_ts,
            heart_rate_bpm=heart_rate_bpm,
            wear_state=wear_state,
            sensor_status=sensor_status,
            created_at=datetime.now(timezone.utc),
        )
        target_session.add(row)
        await target_session.flush()
        return row

    if session is not None:
        return await _write(session)

    async with async_session() as own_session:
        row = await _write(own_session)
        await own_session.commit()
        return row


# ---------- Geofence Boundary State table ----------

class GeofenceStateRow(Base):
    """
    Persisted state machine state per patient per zone.
    Tracks boundary transitions (INSIDE, EXIT_PENDING, BREACHED, REENTRY_PENDING, RESOLVED).
    """
    __tablename__ = "geofence_states"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String, nullable=False, index=True)
    zone_id = Column(String, nullable=False, index=True)
    state = Column(String, nullable=False, default="OUTSIDE")
    consecutive_outside = Column(Integer, nullable=False, default=0)
    consecutive_inside = Column(Integer, nullable=False, default=0)
    last_distance_m = Column(Float, nullable=True)
    last_evaluated_at = Column(DateTime(timezone=True), nullable=True)
    active_alert_id = Column(String, nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("ix_geofence_states_user_zone", "user_id", "zone_id", unique=True),
    )


# ---------- Persistent Looping State table ----------

class LoopStateRow(Base):
    """
    Persisted state machine state for trajectory looping sessions.
    Tracks active looping alerts, debouncing, and auto-resolution.
    """
    __tablename__ = "loop_states"

    user_id = Column(String, primary_key=True)
    is_looping = Column(Boolean, nullable=False, default=False)
    active_alert_id = Column(String, nullable=True)
    consecutive_non_looping = Column(Integer, nullable=False, default=0)
    last_pattern = Column(String, nullable=True)
    alert_tier = Column(Integer, nullable=False, default=2)
    last_evaluated_at = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

# ---------- Group Separation State table ----------

class GroupSeparationStateRow(Base):
    """
    Persisted state machine state for group/companion separation monitoring.
    Tracks accompaniment status, debouncing, physiological corroboration, and auto-resolution.
    """
    __tablename__ = "group_separation_states"

    patient_id = Column(String, primary_key=True)
    session_id = Column(String, nullable=True)
    status = Column(String, nullable=False, default="ACCOMPANIMENT_UNVERIFIED")
    consecutive_separated = Column(Integer, nullable=False, default=0)
    consecutive_united = Column(Integer, nullable=False, default=0)
    last_distance_m = Column(Float, nullable=True)
    active_alert_id = Column(String, nullable=True)
    last_evaluated_at = Column(DateTime(timezone=True), nullable=True)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))


# ---------- Identity, Ownership & Credentials tables (Batch 4N) ----------

class UserRow(Base):
    """Local authenticated human account (patient, caregiver, or technical)."""
    __tablename__ = "users"

    user_id = Column(String, primary_key=True)
    email = Column(String, nullable=False, unique=True, index=True)
    password_hash = Column(String, nullable=False)
    role = Column(String, nullable=False)  # "patient" | "caregiver" | "technical"
    display_name = Column(String, nullable=True)
    is_active = Column(Boolean, nullable=False, default=True)
    token_version = Column(Integer, nullable=False, default=1)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))


class CaregiverPatientLinkRow(Base):
    """Explicit server-side caregiver-to-patient ownership and permission level."""
    __tablename__ = "caregiver_patient_links"

    id = Column(Integer, primary_key=True, autoincrement=True)
    caregiver_id = Column(String, nullable=False, index=True)
    patient_id = Column(String, nullable=False, index=True)
    access_level = Column(String, nullable=False, default="primary_guardian")  # primary_guardian | secondary_caregiver
    status = Column(String, nullable=False, default="ACTIVE")  # ACTIVE | REVOKED
    granted_by = Column(String, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    revoked_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_caregiver_patient_unique", "caregiver_id", "patient_id", unique=True),
    )


class PatientDeviceRow(Base):
    """Individual revocable device credential bound to a single patient."""
    __tablename__ = "patient_devices"

    device_id = Column(String, primary_key=True)
    patient_id = Column(String, nullable=False, index=True)
    device_name = Column(String, nullable=False, default="Primary Sensor")
    token_hash = Column(String, nullable=False, unique=True, index=True)
    status = Column(String, nullable=False, default="ACTIVE")  # ACTIVE | REVOKED
    created_by = Column(String, nullable=True)
    last_seen_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    revoked_at = Column(DateTime(timezone=True), nullable=True)


class RefreshSessionRow(Base):
    """Stateful hashed HTTP-only refresh session supporting rotation and replay detection."""
    __tablename__ = "refresh_sessions"

    session_id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False, index=True)
    token_hash = Column(String, nullable=False, unique=True, index=True)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))


class WsTicketRow(Base):
    """Single-use short-lived WebSocket handshake ticket bound to actor, patient, and stream."""
    __tablename__ = "ws_tickets"

    ticket_hash = Column(String, primary_key=True)
    actor_id = Column(String, nullable=False, index=True)
    actor_role = Column(String, nullable=False)
    target_patient_id = Column(String, nullable=False, index=True)
    stream = Column(String, nullable=True)
    token_version = Column(Integer, nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    used_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))



# ---------- Lifecycle ----------

async def apply_schema_and_migrations(async_engine) -> None:
    """Create tables and run idempotent column/index migrations on the given SQLAlchemy async engine."""
    async with async_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

        def _migrate_columns(connection):
            res = connection.execute(text("PRAGMA table_info(companion_sessions)"))
            cols = [row[1] for row in res.fetchall()]
            if "companion_user_id" not in cols:
                connection.execute(text("ALTER TABLE companion_sessions ADD COLUMN companion_user_id TEXT"))
            if "relationship" not in cols:
                connection.execute(text("ALTER TABLE companion_sessions ADD COLUMN relationship TEXT DEFAULT 'trusted_companion'"))

            res_alerts = connection.execute(text("PRAGMA table_info(alert_records)"))
            alert_cols = [row[1] for row in res_alerts.fetchall()]
            if "zone_id" not in alert_cols:
                connection.execute(text("ALTER TABLE alert_records ADD COLUMN zone_id TEXT"))
            if "dismissed_by" not in alert_cols:
                connection.execute(text("ALTER TABLE alert_records ADD COLUMN dismissed_by TEXT"))
            if "acknowledged_at" not in alert_cols:
                connection.execute(text("ALTER TABLE alert_records ADD COLUMN acknowledged_at DATETIME"))
            if "acknowledged_by" not in alert_cols:
                connection.execute(text("ALTER TABLE alert_records ADD COLUMN acknowledged_by TEXT"))
            if "escalated_at" not in alert_cols:
                connection.execute(text("ALTER TABLE alert_records ADD COLUMN escalated_at DATETIME"))
            if "escalated_by" not in alert_cols:
                connection.execute(text("ALTER TABLE alert_records ADD COLUMN escalated_by TEXT"))

            res_pdr = connection.execute(text("PRAGMA table_info(pdr_states)"))
            pdr_cols = [row[1] for row in res_pdr.fetchall()]
            if "last_evaluated_at" not in pdr_cols:
                connection.execute(text("ALTER TABLE pdr_states ADD COLUMN last_evaluated_at DATETIME"))

            res_loop = connection.execute(text("PRAGMA table_info(loop_states)"))
            loop_cols = [row[1] for row in res_loop.fetchall()]
            if "last_evaluated_at" not in loop_cols:
                connection.execute(text("ALTER TABLE loop_states ADD COLUMN last_evaluated_at DATETIME"))

            res_consent = connection.execute(text("PRAGMA table_info(consent_records)"))
            consent_cols = [row[1] for row in res_consent.fetchall()]
            if "updated_by" not in consent_cols:
                connection.execute(text("ALTER TABLE consent_records ADD COLUMN updated_by TEXT"))

            res_ws = connection.execute(text("PRAGMA table_info(ws_tickets)"))
            ws_cols = [row[1] for row in res_ws.fetchall()]
            if "stream" not in ws_cols:
                connection.execute(text("ALTER TABLE ws_tickets ADD COLUMN stream TEXT"))
            if "safe_zones_managed" not in consent_cols:
                connection.execute(text("ALTER TABLE consent_records ADD COLUMN safe_zones_managed BOOLEAN NOT NULL DEFAULT 0"))
                connection.execute(
                    text(
                        "UPDATE consent_records SET safe_zones_managed = 1 "
                        "WHERE EXISTS (SELECT 1 FROM safe_zones WHERE safe_zones.user_id = consent_records.user_id)"
                    )
                )
            if "last_valid_evaluated_at" not in consent_cols:
                connection.execute(text("ALTER TABLE consent_records ADD COLUMN last_valid_evaluated_at DATETIME"))
            if "last_valid_output_json" not in consent_cols:
                connection.execute(text("ALTER TABLE consent_records ADD COLUMN last_valid_output_json TEXT"))
            if "last_degraded_evaluated_at" not in consent_cols:
                connection.execute(text("ALTER TABLE consent_records ADD COLUMN last_degraded_evaluated_at DATETIME"))
            if "last_degraded_output_json" not in consent_cols:
                connection.execute(text("ALTER TABLE consent_records ADD COLUMN last_degraded_output_json TEXT"))
            if "gps_degraded_since" not in consent_cols:
                connection.execute(text("ALTER TABLE consent_records ADD COLUMN gps_degraded_since DATETIME"))
            if "last_telemetry_received_at" not in consent_cols:
                connection.execute(text("ALTER TABLE consent_records ADD COLUMN last_telemetry_received_at DATETIME"))

            # Enforce at most one active PENDING operational alert per patient & zone for
            # telemetry_silence / gps_degradation (defensively collapse any legacy duplicates first).
            dup_rows = connection.execute(
                text(
                    "SELECT alert_id, user_id, zone_id FROM alert_records "
                    "WHERE status = 'PENDING' AND zone_id IN ('telemetry_silence', 'gps_degradation') "
                    "ORDER BY user_id ASC, zone_id ASC, timestamp DESC, alert_id ASC"
                )
            ).fetchall()
            seen_ops: set[tuple[str, str]] = set()
            for r_alert_id, r_uid, r_zid in dup_rows:
                key = (r_uid, r_zid)
                if key in seen_ops:
                    connection.execute(
                        text("UPDATE alert_records SET status = 'AUTO_RESOLVED' WHERE alert_id = :aid"),
                        {"aid": r_alert_id},
                    )
                else:
                    seen_ops.add(key)

            connection.execute(
                text(
                    "CREATE UNIQUE INDEX IF NOT EXISTS ix_alert_records_pending_ops_unique "
                    "ON alert_records (user_id, zone_id) "
                    "WHERE status = 'PENDING' AND zone_id IN ('telemetry_silence', 'gps_degradation')"
                )
            )

        await conn.run_sync(_migrate_columns)


async def init_db() -> None:
    """Create the data/ directory and all tables (idempotent)."""
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    await apply_schema_and_migrations(engine)


async def check_db_health() -> bool:
    """Verify SQLite database read/query readiness without mutating application state."""
    try:
        async with async_session() as session:
            await session.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


async def dispose_engine() -> None:
    """Dispose the async engine, closing all pooled connections."""
    await engine.dispose()
