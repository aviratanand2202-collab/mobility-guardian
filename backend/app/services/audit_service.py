"""
Minimal Non-PII Compliance Audit Service.

Uses a keyed HMAC-SHA256 digest of `patient_id` (`patient_ref_hmac`) instead of a
plain predictable hash, and never persists raw tokens, clinical text, coordinates,
or personal details in `audit_events`.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
from typing import Optional
from uuid import uuid4

from app.config import get_audit_hmac_key
from app.db import AuditEventRow, async_session


def compute_patient_ref_hmac(patient_id: str) -> str:
    """Compute a keyed HMAC-SHA256 digest for `patient_id`."""
    return hmac.new(
        get_audit_hmac_key(),
        patient_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


async def record_audit_event(
    *,
    patient_id: str,
    actor_id: str,
    actor_role: str,
    action: str,
    entity_type: str,
    entity_id: Optional[str] = None,
    outcome: str = "SUCCESS",
    session=None,
) -> AuditEventRow:
    """Persist a minimal non-PII audit event, optionally within an existing DB session."""
    row = AuditEventRow(
        event_id=f"aud_{uuid4().hex[:16]}",
        patient_ref_hmac=compute_patient_ref_hmac(patient_id),
        actor_id=actor_id,
        actor_role=actor_role,
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        outcome=outcome,
        occurred_at=datetime.now(timezone.utc),
    )
    if session is not None:
        session.add(row)
        return row

    async with async_session() as own_session:
        own_session.add(row)
        await own_session.commit()
    return row
