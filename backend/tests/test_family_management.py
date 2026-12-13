"""
Customer-Facing Family & Multi-Person Care Management Regression Tests:
- Managed loved-one creation & anti-hijack duplicate ID rejection (409)
- Invitation lifecycle (create, token lookup, accept, decline, cancel, 403 wrong recipient)
- Dual consent gating & withholding of protected location/risk/alerts in Family Overview
- Multi-member consolidated alerts + honest LIVE / HISTORICAL_ONLY / NO_TELEMETRY status
- Member unlink revocation of patient endpoints
- Technical role 403 isolation & patient-only incoming invitation scope
- Data-lifecycle erasure of family_invitations + encrypted SQLite backup/restore integrity
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select

import app.db as app_db
from app.db import (
    AlertRecordRow,
    CareGroupMemberRow,
    CareGroupRow,
    CaregiverPatientLinkRow,
    CellDismissalStateRow,
    CompanionSessionRow,
    ConsentRecordRow,
    FamilyInvitationRow,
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
    dispose_engine,
    init_db,
)
from app.main import app
from app.services.auth_service import (
    link_caregiver_patient,
    provision_user_account,
)
from app.services.data_lifecycle import describe_retention_status, erase_patient_data
from app.services.inference_service import reset_inference_engine
from app.services.rate_limiter import reset_rate_limiters
from app.services.sqlite_backup import create_sqlite_backup, validate_restore_drill
from app.state_machines.behavioral_escalation import reset_behavioral_state
from app.websocket import risk_stream

_PROD_JWT_SECRET = "family_mgmt_prod_test_jwt_secret_minimum_32_bytes"
_TEST_BACKUP_KEY_HEX = "0123456789abcdef" * 4


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(init_db())
    yield
    asyncio.run(dispose_engine())


@pytest.fixture(autouse=True)
def _clean_prod_env(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("JWT_SECRET", _PROD_JWT_SECRET)
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("WS_ALLOWED_ORIGINS", "https://care.example.org")
    monkeypatch.setenv("ENFORCE_HTTPS", "true")
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED_DEV", "false")
    monkeypatch.setenv("ENABLE_DEV_SIMULATION", "false")
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", _TEST_BACKUP_KEY_HEX)

    reset_rate_limiters()
    reset_inference_engine()
    reset_behavioral_state()
    risk_stream._risk_connections.clear()
    risk_stream._alert_connections.clear()
    risk_stream._ws_socket_actors.clear()

    async def _clean():
        async with app_db.async_session() as session:
            for model in (
                WsTicketRow,
                RefreshSessionRow,
                PatientDeviceRow,
                FamilyInvitationRow,
                CareGroupMemberRow,
                CareGroupRow,
                CaregiverPatientLinkRow,
                CompanionSessionRow,
                RiskScoreHistoryRow,
                WearableReadingRow,
                AlertRecordRow,
                CellDismissalStateRow,
                GeofenceStateRow,
                GroupSeparationStateRow,
                LoopStateRow,
                PDRStateRow,
                SafeZoneRow,
                ConsentRecordRow,
                UserRow,
            ):
                await session.execute(delete(model))
            await session.commit()

    asyncio.run(_clean())
    yield


def _https_client() -> TestClient:
    return TestClient(app, base_url="https://testserver")


def _login(client: TestClient, email: str, password: str) -> str:
    res = client.post("/api/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return res.json()["access_token"]


def _grant_consent(
    client: TestClient,
    token: str,
    patient_id: str,
    guardian_id: str,
    *,
    end_user_applicable: bool = False,
    end_user_granted: bool = False,
) -> None:
    res = client.post(
        "/api/consent/record",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "user_id": patient_id,
            "guardian_consent": {
                "granted": True,
                "guardian_id": guardian_id,
                "relationship": "Primary Guardian",
                "granted_at": datetime.now(timezone.utc).isoformat(),
            },
            "end_user_consent_applicable": end_user_applicable,
            "end_user_consent": (
                {
                    "granted": end_user_granted,
                    "granted_at": datetime.now(timezone.utc).isoformat(),
                }
                if end_user_granted
                else None
            ),
            "data_retention_ack": True,
        },
    )
    assert res.status_code == 200, res.text


def test_managed_member_onboarding_withholds_data_until_consent():
    asyncio.run(
        provision_user_account(
            user_id="cg_sarah",
            email="sarah@family.example",
            password="StrongPassword123!",
            role="caregiver",
        )
    )
    # Seed an existing patient account to verify managed creation cannot hijack existing IDs
    asyncio.run(
        provision_user_account(
            user_id="existing_clara",
            email="clara@family.example",
            password="StrongPassword123!",
            role="patient",
        )
    )

    client = _https_client()
    token = _login(client, "sarah@family.example", "StrongPassword123!")

    # Cannot hijack an existing patient_id via managed creation
    dup = client.post(
        "/api/family/members/managed",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "patient_id": "existing_clara",
            "display_name": "Clara",
            "relationship": "Mother",
        },
    )
    assert dup.status_code == 409

    # Create managed profile
    created = client.post(
        "/api/family/members/managed",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "patient_id": "mom_helen",
            "display_name": "Helen Vance",
            "relationship": "Mother",
        },
    )
    assert created.status_code == 201, created.text
    assert created.json()["relationship"] == "mother"
    assert created.json()["consent_status"] == "NOT_GRANTED"

    # Seed sensitive DB telemetry/alert rows for mom_helen BEFORE consent exists
    async def _seed_sensitive():
        now = datetime.now(timezone.utc)
        async with app_db.async_session() as session:
            session.add(
                RiskScoreHistoryRow(
                    user_id="mom_helen",
                    risk_tier="RED",
                    risk_score=0.91,
                    polling_tier=1,
                    grid_cell_id="cell_helen_1",
                    raw_output_json='{"latitude": 12.9716, "longitude": 77.5946}',
                    timestamp=now,
                )
            )
            session.add(
                WearableReadingRow(
                    user_id="mom_helen",
                    timestamp=now,
                    heart_rate_bpm=92,
                    wear_state="WORN",
                    sensor_status="BLE_WEARABLE_DEVICE",
                )
            )
            session.add(
                AlertRecordRow(
                    alert_id="secret_unconsented_alert",
                    user_id="mom_helen",
                    grid_cell_id="cell_helen_1",
                    timestamp=now,
                    alert_tier=3,
                    status="PENDING",
                    zone_id="sos_emergency",
                )
            )
            await session.commit()

    asyncio.run(_seed_sensitive())

    # Before consent: overview MUST mark mom_helen protected_data_withheld=True and leak ZERO telemetry or alerts
    overview = client.get("/api/family/overview", headers={"Authorization": f"Bearer {token}"}).json()
    assert overview["summary"]["total_members"] == 1
    assert overview["summary"]["pending_consent_members"] == 1
    assert overview["summary"]["consented_members"] == 0
    assert overview["consolidated_alerts"] == []

    helen_card = overview["members"][0]
    assert helen_card["patient_id"] == "mom_helen"
    assert helen_card["display_name"] == "Helen Vance"
    assert helen_card["relationship"] == "mother"
    assert helen_card["consent_granted"] is False
    assert helen_card["protected_data_withheld"] is True
    assert helen_card["monitoring_status"] == "CONSENT_REQUIRED"
    assert helen_card["risk_tier"] is None
    assert helen_card["risk_score"] is None
    assert helen_card["active_alert_count"] == 0

    # Grant guardian consent
    _grant_consent(client, token, "mom_helen", "cg_sarah")

    after = client.get("/api/family/overview", headers={"Authorization": f"Bearer {token}"}).json()
    assert after["summary"]["consented_members"] == 1
    assert after["summary"]["pending_consent_members"] == 0
    assert after["members"][0]["protected_data_withheld"] is False
    assert after["members"][0]["monitoring_status"] == "LIVE"
    assert after["members"][0]["data_provenance"] == "REAL_DEVICE"
    assert len(after["consolidated_alerts"]) == 1
    assert after["consolidated_alerts"][0]["alert_id"] == "secret_unconsented_alert"
    assert after["consolidated_alerts"][0]["member_display_name"] == "Helen Vance"

    ack = client.post(
        "/api/alerts/secret_unconsented_alert/acknowledge",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert ack.status_code == 200, ack.text
    after_ack = client.get("/api/family/overview", headers={"Authorization": f"Bearer {token}"}).json()
    assert after_ack["consolidated_alerts"][0]["status"] == "ACKNOWLEDGED"


def test_family_invitation_lifecycle_accept_decline_cancel_and_auth():
    asyncio.run(provision_user_account(user_id="cg_alex", email="alex@family.example", password="StrongPassword123!", role="caregiver"))
    asyncio.run(provision_user_account(user_id="cg_intruder", email="intruder@family.example", password="StrongPassword123!", role="caregiver"))
    asyncio.run(provision_user_account(user_id="pt_grandpa", email="grandpa@family.example", password="StrongPassword123!", role="patient"))
    asyncio.run(provision_user_account(user_id="pt_decliner", email="decliner@family.example", password="StrongPassword123!", role="patient"))

    client = _https_client()
    alex_token = _login(client, "alex@family.example", "StrongPassword123!")
    intruder_token = _login(client, "intruder@family.example", "StrongPassword123!")
    grandpa_token = _login(client, "grandpa@family.example", "StrongPassword123!")
    decliner_token = _login(client, "decliner@family.example", "StrongPassword123!")

    # Alex invites Grandpa by email
    inv_res = client.post(
        "/api/family/invitations",
        headers={"Authorization": f"Bearer {alex_token}"},
        json={
            "invitee_email": "grandpa@family.example",
            "relationship": "grandparent",
            "member_display_name": "Grandpa Arthur",
            "requested_access_level": "primary_guardian",
        },
    )
    assert inv_res.status_code == 201, inv_res.text
    inv_data = inv_res.json()
    inv_token = inv_data["invite_token"]
    inv_id = inv_data["invitation_id"]

    # Intruder cannot accept Grandpa's email-bound invitation
    hijack = client.post(
        "/api/family/invitations/respond",
        headers={"Authorization": f"Bearer {intruder_token}"},
        json={"invite_token": inv_token, "action": "accept"},
    )
    assert hijack.status_code == 403

    # Grandpa sees incoming invite in overview and looks up token
    grandpa_ov = client.get("/api/family/overview", headers={"Authorization": f"Bearer {grandpa_token}"}).json()
    assert len(grandpa_ov["incoming_invitations"]) == 1
    assert grandpa_ov["incoming_invitations"][0]["invitation_id"] == inv_id

    lookup = client.get(
        f"/api/family/invitations/token/{inv_token}",
        headers={"Authorization": f"Bearer {grandpa_token}"},
    )
    assert lookup.status_code == 200
    assert lookup.json()["target_patient_id"] == "pt_grandpa"

    # Grandpa accepts and records end-user consent in one flow
    accepted = client.post(
        "/api/family/invitations/respond",
        headers={"Authorization": f"Bearer {grandpa_token}"},
        json={
            "invitation_id": inv_id,
            "action": "accept",
            "grant_end_user_consent": True,
        },
    )
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["linked"]["patient_id"] == "pt_grandpa"

    # Regression check: accepted invite MUST NOT remain in pending incoming/outgoing lists
    grandpa_after = client.get("/api/family/overview", headers={"Authorization": f"Bearer {grandpa_token}"}).json()
    assert grandpa_after["incoming_invitations"] == []
    alex_after = client.get("/api/family/overview", headers={"Authorization": f"Bearer {alex_token}"}).json()
    assert alex_after["outgoing_invitations"] == []
    assert alex_after["summary"]["pending_invitation_count"] == 0

    # Alex's /api/auth/me reflects Grandpa with relationship & display name
    me_alex = client.get("/api/auth/me", headers={"Authorization": f"Bearer {alex_token}"}).json()
    assert len(me_alex["assigned_patients"]) == 1
    assert me_alex["assigned_patients"][0]["patient_id"] == "pt_grandpa"
    assert me_alex["assigned_patients"][0]["relationship"] == "grandparent"
    assert me_alex["assigned_patients"][0]["display_name"] == "Grandpa Arthur"

    # Test decline flow + cancel flow
    inv_decl = client.post(
        "/api/family/invitations",
        headers={"Authorization": f"Bearer {alex_token}"},
        json={"invitee_email": "decliner@family.example", "relationship": "relative"},
    ).json()
    decl_res = client.post(
        "/api/family/invitations/respond",
        headers={"Authorization": f"Bearer {decliner_token}"},
        json={"invitation_id": inv_decl["invitation_id"], "action": "decline"},
    )
    assert decl_res.status_code == 200
    assert decl_res.json()["status"] == "DECLINED"

    # Cancel flow + duplicate invitation conflict check + co-caregiver share
    inv_cancel = client.post(
        "/api/family/invitations",
        headers={"Authorization": f"Bearer {alex_token}"},
        json={"invitee_email": "decliner@family.example", "relationship": "relative"},
    ).json()
    dup_pending = client.post(
        "/api/family/invitations",
        headers={"Authorization": f"Bearer {alex_token}"},
        json={"invitee_email": "decliner@family.example", "relationship": "relative"},
    )
    assert dup_pending.status_code == 409

    cancel_res = client.delete(
        f"/api/family/invitations/{inv_cancel['invitation_id']}",
        headers={"Authorization": f"Bearer {alex_token}"},
    )
    assert cancel_res.status_code == 200
    assert cancel_res.json()["status"] == "revoked"

    # Co-caregiver invite: Alex (primary_guardian on pt_grandpa) invites intruder_cg as secondary_caregiver
    co_inv = client.post(
        "/api/family/invitations",
        headers={"Authorization": f"Bearer {alex_token}"},
        json={
            "invitee_email": "intruder@family.example",
            "target_patient_id": "pt_grandpa",
            "relationship": "grandparent",
            "requested_access_level": "secondary_caregiver",
        },
    )
    assert co_inv.status_code == 201, co_inv.text
    assert co_inv.json()["member_display_name"] == "Grandpa Arthur"
    co_acc = client.post(
        "/api/family/invitations/respond",
        headers={"Authorization": f"Bearer {intruder_token}"},
        json={"invitation_id": co_inv.json()["invitation_id"], "action": "accept"},
    )
    assert co_acc.status_code == 200, co_acc.text
    assert co_acc.json()["linked"]["access_level"] == "secondary_caregiver"
    intruder_ov = client.get("/api/family/overview", headers={"Authorization": f"Bearer {intruder_token}"}).json()
    assert [m["patient_id"] for m in intruder_ov["members"]] == ["pt_grandpa"]


def test_multi_member_unlink_revokes_access_and_preserves_other_members():
    asyncio.run(provision_user_account(user_id="cg_maya", email="maya@family.example", password="StrongPassword123!", role="caregiver"))
    asyncio.run(provision_user_account(user_id="pt_one", email="one@family.example", password="StrongPassword123!", role="patient"))
    asyncio.run(provision_user_account(user_id="pt_two", email="two@family.example", password="StrongPassword123!", role="patient"))
    asyncio.run(link_caregiver_patient(caregiver_id="cg_maya", patient_id="pt_one", access_level="primary_guardian", granted_by="cg_maya", relationship="father", member_display_name="Dad"))
    asyncio.run(link_caregiver_patient(caregiver_id="cg_maya", patient_id="pt_two", access_level="primary_guardian", granted_by="cg_maya", relationship="mother", member_display_name="Mom"))

    client = _https_client()
    token = _login(client, "maya@family.example", "StrongPassword123!")
    _grant_consent(client, token, "pt_one", "cg_maya")
    _grant_consent(client, token, "pt_two", "cg_maya")

    async def _seed_both():
        now = datetime.now(timezone.utc)
        async with app_db.async_session() as session:
            session.add(
                RiskScoreHistoryRow(
                    user_id="pt_one",
                    risk_tier="GREEN",
                    risk_score=0.25,
                    polling_tier=3,
                    grid_cell_id="cell_one",
                    raw_output_json='{"latitude": 12.971, "longitude": 77.594}',
                    timestamp=now - timedelta(hours=30),
                )
            )
            session.add(
                RiskScoreHistoryRow(
                    user_id="pt_two",
                    risk_tier="YELLOW",
                    risk_score=0.72,
                    polling_tier=2,
                    grid_cell_id="cell_two",
                    raw_output_json='{"latitude": 12.981, "longitude": 77.604}',
                    timestamp=now - timedelta(seconds=10),
                )
            )
            session.add(
                WearableReadingRow(
                    user_id="pt_two",
                    timestamp=now - timedelta(seconds=10),
                    heart_rate_bpm=88,
                    wear_state="WORN",
                    sensor_status="BLE_WEARABLE_DEVICE",
                )
            )
            await session.commit()

    asyncio.run(_seed_both())

    ov = client.get("/api/family/overview", headers={"Authorization": f"Bearer {token}"}).json()
    by_id = {m["patient_id"]: m for m in ov["members"]}
    assert by_id["pt_one"]["monitoring_status"] == "HISTORICAL_ONLY"
    assert by_id["pt_one"]["data_provenance"] == "HISTORICAL_SAMPLE"
    assert by_id["pt_two"]["monitoring_status"] == "LIVE"
    assert by_id["pt_two"]["data_provenance"] == "REAL_DEVICE"

    # Confirm unlink pt_one
    ok_del = client.delete(
        "/api/family/members/pt_one?confirm_unlink=true",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert ok_del.status_code == 200

    # Immediate access revocation to pt_one while pt_two stays intact
    assert client.get("/api/risk-history/pt_one", headers={"Authorization": f"Bearer {token}"}).status_code == 403
    assert client.get("/api/alerts/user/pt_one", headers={"Authorization": f"Bearer {token}"}).status_code == 403
    assert client.get("/api/safe-zones/pt_one", headers={"Authorization": f"Bearer {token}"}).status_code == 403
    assert client.get("/api/risk-history/pt_two", headers={"Authorization": f"Bearer {token}"}).status_code == 200


def test_technical_blocked_and_data_erasure_and_backup_integrity(tmp_path):
    asyncio.run(provision_user_account(user_id="tech_user", email="tech@ops.example", password="StrongPassword123!", role="technical"))
    asyncio.run(provision_user_account(user_id="cg_owner", email="owner@family.example", password="StrongPassword123!", role="caregiver"))

    client = _https_client()
    tech_token = _login(client, "tech@ops.example", "StrongPassword123!")
    assert client.get("/api/family/overview", headers={"Authorization": f"Bearer {tech_token}"}).status_code == 403
    assert (
        client.post(
            "/api/family/members/managed",
            headers={"Authorization": f"Bearer {tech_token}"},
            json={"display_name": "Blocked", "relationship": "Mother"},
        ).status_code
        == 403
    )

    owner_token = _login(client, "owner@family.example", "StrongPassword123!")
    client.post(
        "/api/family/members/managed",
        headers={"Authorization": f"Bearer {owner_token}"},
        json={"patient_id": "erase_target_p", "display_name": "Erase Me", "relationship": "Sibling"},
    )
    client.post(
        "/api/family/invitations",
        headers={"Authorization": f"Bearer {owner_token}"},
        json={"target_patient_id": "erase_target_p", "relationship": "Sibling"},
    )

    retention = describe_retention_status()
    assert "family_invitations" in retention["never_auto_purged"]

    # Encrypted SQLite backup & restore drill succeeds with family_invitations table present
    backup_path = tmp_path / "family_backup.enc"
    create_sqlite_backup(app_db._DB_PATH, backup_path)
    drill = asyncio.run(validate_restore_drill(backup_path, verify_startup_schema=True))
    assert drill["drill_status"] == "passed"
    assert drill["integrity_ok"] is True

    # Erase patient removes caregiver_patient_links and family_invitations
    asyncio.run(erase_patient_data("erase_target_p"))

    async def _count_remaining():
        async with app_db.async_session() as session:
            inv_rows = (
                await session.execute(
                    select(FamilyInvitationRow).where(
                        FamilyInvitationRow.target_patient_id == "erase_target_p"
                    )
                )
            ).scalars().all()
            link_rows = (
                await session.execute(
                    select(CaregiverPatientLinkRow).where(
                        CaregiverPatientLinkRow.patient_id == "erase_target_p"
                    )
                )
            ).scalars().all()
            return len(inv_rows), len(link_rows)

    assert asyncio.run(_count_remaining()) == (0, 0)
