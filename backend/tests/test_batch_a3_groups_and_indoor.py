"""
Batch A3 Regression Tests:
- Multi-member persistent Care & Trip Groups (Family, School Trip, Care Group)
- Group RBAC, consent gating, cross-patient isolation & URL coordinate privacy
- Companion compatibility (1-to-1 companion + optional linkage to group member)
- Caregiver Role Management list/assign/revoke
- Minimal Indoor-Tracking Groundwork (optional schema/validation, zero GPS->floor fabrication)
- Data erasure cleanup & encrypted SQLite backup/restore integrity drill
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import pytest

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import delete, event, select, update
from sqlalchemy.ext.asyncio import create_async_engine

import app.db as app_db
from app.db import (
    AlertRecordRow,
    CareGroupMemberRow,
    CareGroupRow,
    CaregiverPatientLinkRow,
    CellDismissalStateRow,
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
    dispose_engine,
    init_db,
)
from app.main import app
from app.models import (
    ActivityType,
    IndoorLocationContext,
    IndoorPositioningSource,
    Location,
    SensorMetrics,
    TelemetryPayload,
)
from app.services.auth_service import (
    create_patient_device,
    link_caregiver_patient,
    provision_user_account,
)
from app.services.data_lifecycle import describe_retention_status, erase_patient_data
from app.services.inference_service import reset_inference_engine
from app.services.rate_limiter import reset_rate_limiters
from app.services.sqlite_backup import create_sqlite_backup, validate_restore_drill
from app.state_machines.behavioral_escalation import reset_behavioral_state
from app.websocket import risk_stream

_PROD_JWT_SECRET = "batch_a3_prod_test_jwt_secret_minimum_32_bytes_key"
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


def _grant_consent(client: TestClient, token: str, patient_id: str, guardian_id: str) -> None:
    r = client.post(
        "/api/consent/record",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "user_id": patient_id,
            "guardian_consent": {
                "granted": True,
                "granted_at": "2026-10-06T08:00:00Z",
                "guardian_id": guardian_id,
            },
            "end_user_consent_applicable": False,
            "end_user_consent": None,
            "data_retention_ack": True,
        },
    )
    assert r.status_code == 200, r.text


def _telemetry_body(ts_iso: str, indoor_context: dict | None = None) -> dict:
    body = {
        "user_id": "pat_a3_1",
        "timestamp": ts_iso,
        "location": {"lat": 37.7749, "lng": -122.4194},
        "sensor_metrics": {
            "horizontal_accuracy_m": 6.0,
            "speed_mps": 1.0,
            "heading_deg": 90.0,
            "activity_type": "WALKING",
            "battery_pct": 90,
        },
        "signal_status": {"state": "VALID"},
    }
    if indoor_context is not None:
        body["indoor_context"] = indoor_context
    return body


def _seed_a3_accounts() -> str:
    async def _setup() -> str:
        await provision_user_account(
            user_id="pat_a3_1",
            email="pat_a3_1@example.org",
            password="PatientPassword!123",
            role="patient",
            display_name="Eleanor A3",
        )
        await provision_user_account(
            user_id="pat_a3_2",
            email="pat_a3_2@example.org",
            password="PatientPassword!123",
            role="patient",
            display_name="Other Patient",
        )
        await provision_user_account(
            user_id="cg_a3_primary",
            email="cg_a3_primary@example.org",
            password="CaregiverPassword!123",
            role="caregiver",
            display_name="Primary Caregiver",
        )
        await provision_user_account(
            user_id="cg_a3_secondary",
            email="cg_a3_secondary@example.org",
            password="CaregiverPassword!123",
            role="caregiver",
            display_name="Secondary Caregiver",
        )
        await provision_user_account(
            user_id="cg_a3_candidate",
            email="cg_a3_candidate@example.org",
            password="CaregiverPassword!123",
            role="caregiver",
            display_name="Candidate Secondary",
        )
        await provision_user_account(
            user_id="tech_a3",
            email="tech_a3@example.org",
            password="TechPassword!123",
            role="technical",
            display_name="Tech Viewer",
        )
        await link_caregiver_patient(
            caregiver_id="cg_a3_primary",
            patient_id="pat_a3_1",
            access_level="primary_guardian",
            granted_by="test_seed",
        )
        await link_caregiver_patient(
            caregiver_id="cg_a3_secondary",
            patient_id="pat_a3_1",
            access_level="secondary_caregiver",
            granted_by="cg_a3_primary",
        )
        _, raw_dev = await create_patient_device(
            patient_id="pat_a3_1",
            device_name="Wristband A3",
            created_by="cg_a3_primary",
        )
        return raw_dev

    return asyncio.run(_setup())


def test_care_groups_crud_types_rbac_and_consent():
    _seed_a3_accounts()
    client = _https_client()
    tok_pri = _login(client, "cg_a3_primary@example.org", "CaregiverPassword!123")
    tok_sec = _login(client, "cg_a3_secondary@example.org", "CaregiverPassword!123")
    tok_pat = _login(client, "pat_a3_1@example.org", "PatientPassword!123")
    tok_tech = _login(client, "tech_a3@example.org", "TechPassword!123")
    h_pri = {"Authorization": f"Bearer {tok_pri}"}
    h_sec = {"Authorization": f"Bearer {tok_sec}"}
    h_pat = {"Authorization": f"Bearer {tok_pat}"}
    h_tech = {"Authorization": f"Bearer {tok_tech}"}

    # 1. Fail closed before patient consent is recorded
    r_no_consent = client.post(
        "/api/groups",
        headers=h_pri,
        json={
            "name": "Morning Family Walk",
            "group_type": "family",
            "primary_patient_id": "pat_a3_1",
        },
    )
    assert r_no_consent.status_code == 403

    r_list_no_consent = client.get("/api/groups/patient/pat_a3_1", headers=h_pri)
    assert r_list_no_consent.status_code == 403

    _grant_consent(client, tok_pri, "pat_a3_1", "cg_a3_primary")

    # 2. Secondary caregiver, patient & technical cannot create groups
    for headers in (h_sec, h_pat, h_tech):
        r_forbid = client.post(
            "/api/groups",
            headers=headers,
            json={
                "name": "Unauthorized Group",
                "group_type": "care_group",
                "primary_patient_id": "pat_a3_1",
            },
        )
        assert r_forbid.status_code == 403

    # 3. Primary guardian creates Family, School Trip, and Care Group
    created_groups = {}
    for gtype, gname in (
        ("family", "Weekend Family Outing"),
        ("school_trip", "Botanical School Trip"),
        ("care_group", "Tuesday Care Circle"),
    ):
        r_create = client.post(
            "/api/groups",
            headers=h_pri,
            json={
                "name": gname,
                "group_type": gtype,
                "primary_patient_id": "pat_a3_1",
            },
        )
        assert r_create.status_code == 201, r_create.text
        data = r_create.json()
        assert data["group_type"] == gtype
        assert any(m["member_id"] == "pat_a3_1" and m["member_role"] == "patient" for m in data["members"])
        created_groups[gtype] = data["group_id"]

    # 4. Listing & getting detail works for primary, secondary (read-only), and patient
    for headers in (h_pri, h_sec, h_pat):
        r_list = client.get("/api/groups/patient/pat_a3_1", headers=headers)
        assert r_list.status_code == 200
        assert len(r_list.json()) == 3

    # Technical user has no patient grant
    assert client.get("/api/groups/patient/pat_a3_1", headers=h_tech).status_code == 403

    family_gid = created_groups["family"]

    # 5. Secondary caregiver & patient cannot mutate or delete members/groups
    assert client.post(
        f"/api/groups/{family_gid}/members",
        headers=h_sec,
        json={"member_id": "guide_1", "display_label": "Chaperone", "member_role": "secondary_companion"},
    ).status_code == 403
    assert client.delete(f"/api/groups/{family_gid}", headers=h_sec).status_code == 403
    assert client.delete(f"/api/groups/{family_gid}", headers=h_pat).status_code == 403

    # Primary adds and removes a member, and rejects removing primary patient
    r_add = client.post(
        f"/api/groups/{family_gid}/members",
        headers=h_pri,
        json={
            "member_id": "cg_a3_secondary",
            "display_label": "Aunt Clara",
            "member_role": "secondary_companion",
        },
    )
    assert r_add.status_code == 200, r_add.text
    assert any(m["member_id"] == "cg_a3_secondary" for m in r_add.json()["members"])

    r_rm_pat = client.delete(f"/api/groups/{family_gid}/members/pat_a3_1", headers=h_pri)
    assert r_rm_pat.status_code == 400

    r_rm_mem = client.delete(f"/api/groups/{family_gid}/members/cg_a3_secondary", headers=h_pri)
    assert r_rm_mem.status_code == 200
    assert not any(m["member_id"] == "cg_a3_secondary" for m in r_rm_mem.json()["members"])

    # Primary can delete group
    r_del = client.delete(f"/api/groups/{family_gid}", headers=h_pri)
    assert r_del.status_code == 200
    assert client.get(f"/api/groups/{family_gid}", headers=h_pri).status_code == 404


def test_live_group_snapshot_cohesion_companion_compat_and_isolation():
    raw_dev = _seed_a3_accounts()
    client = _https_client()
    tok_pri = _login(client, "cg_a3_primary@example.org", "CaregiverPassword!123")
    tok_sec = _login(client, "cg_a3_secondary@example.org", "CaregiverPassword!123")
    h_pri = {"Authorization": f"Bearer {tok_pri}"}
    h_sec = {"Authorization": f"Bearer {tok_sec}"}
    _grant_consent(client, tok_pri, "pat_a3_1", "cg_a3_primary")

    # Send fresh telemetry for pat_a3_1
    now_iso = datetime.now(timezone.utc).isoformat()
    r_tel = client.post(
        "/api/telemetry/ingest",
        headers={"Authorization": f"Bearer {raw_dev}"},
        json=_telemetry_body(now_iso),
    )
    assert r_tel.status_code == 200, r_tel.text

    # Existing 1-to-1 companion invite + consent + live coordinate submission remains intact
    r_inv = client.post(
        "/api/companion/sessions/create",
        headers=h_pri,
        json={"patient_id": "pat_a3_1", "companion_alias": "Uncle Bob", "validity_minutes": 60},
    )
    assert r_inv.status_code == 200, r_inv.text
    inv_data = r_inv.json()
    session_id = inv_data["session_id"]
    invite_token = inv_data["invite_token"]

    r_comp_consent = client.post(
        "/api/companion/invite/consent",
        headers={"X-Companion-Token": invite_token},
        json={"granted": True, "companion_alias": "Uncle Bob"},
    )
    assert r_comp_consent.status_code == 200, r_comp_consent.text

    r_comp_loc = client.post(
        f"/api/companion/sessions/{session_id}/location",
        json={
            "companion_token": invite_token,
            "lat": 37.7760,  # ~122m north -> SEPARATED (> 50m)
            "lng": -122.4194,
            "accuracy_m": 5.0,
        },
    )
    assert r_comp_loc.status_code == 200, r_comp_loc.text

    # Create persistent Care Group and link companion session without altering 1-to-1 status endpoint
    r_grp = client.post(
        "/api/groups",
        headers=h_pri,
        json={
            "name": "Park Care Circle",
            "group_type": "care_group",
            "primary_patient_id": "pat_a3_1",
            "members": [
                {
                    "member_id": "companion_bob",
                    "display_label": "Uncle Bob",
                    "member_role": "secondary_companion",
                    "companion_session_id": session_id,
                },
                {
                    "member_id": "cg_a3_secondary",
                    "display_label": "Secondary Guardian",
                    "member_role": "primary_caregiver",
                },
            ],
        },
    )
    assert r_grp.status_code == 201, r_grp.text
    group_id = r_grp.json()["group_id"]

    # Reject attempting to attach unconsented third patient pat_a3_2 to group
    r_cross = client.post(
        f"/api/groups/{group_id}/members",
        headers=h_pri,
        json={
            "member_id": "pat_a3_2",
            "display_label": "Other Patient",
            "member_role": "patient",
        },
    )
    assert r_cross.status_code == 403

    # URL coordinate privacy: reject lat/lng query parameters on /live
    r_url_coords = client.get(f"/api/groups/{group_id}/live?lat=37.77&lng=-122.41", headers=h_pri)
    assert r_url_coords.status_code == 422

    # Live group snapshot resolves primary patient & companion locations accurately
    r_live = client.get(f"/api/groups/{group_id}/live", headers=h_sec)
    assert r_live.status_code == 200, r_live.text
    snap = r_live.json()
    assert snap["overall_cohesion_status"] == "SEPARATED"
    by_id = {m["member_id"]: m for m in snap["members"]}
    assert by_id["pat_a3_1"]["location_status"] == "LIVE"
    assert by_id["pat_a3_1"]["cohesion_status"] == "PRIMARY"
    assert by_id["pat_a3_1"]["lat"] == pytest.approx(37.7749, abs=1e-4)
    assert by_id["companion_bob"]["location_status"] == "LIVE"
    assert by_id["companion_bob"]["cohesion_status"] == "SEPARATED"
    assert by_id["companion_bob"]["distance_from_primary_m"] > 50.0
    assert by_id["cg_a3_secondary"]["cohesion_status"] == "UNVERIFIED"

    # Existing 1-to-1 companion active endpoint continues to work cleanly
    r_comp_active = client.get("/api/companion/sessions/active/pat_a3_1", headers=h_pri)
    assert r_comp_active.status_code == 200, r_comp_active.text
    assert r_comp_active.json()["active_session"]["session_id"] == session_id


def test_caregiver_role_management_list_assign_and_revoke():
    _seed_a3_accounts()
    client = _https_client()
    tok_pri = _login(client, "cg_a3_primary@example.org", "CaregiverPassword!123")
    tok_sec = _login(client, "cg_a3_secondary@example.org", "CaregiverPassword!123")
    h_pri = {"Authorization": f"Bearer {tok_pri}"}
    h_sec = {"Authorization": f"Bearer {tok_sec}"}

    # Primary sees caregiver list with emails
    r_list_pri = client.get("/api/auth/caregivers/pat_a3_1", headers=h_pri)
    assert r_list_pri.status_code == 200
    rows_pri = r_list_pri.json()
    assert len(rows_pri) == 2
    assert any(r["caregiver_id"] == "cg_a3_primary" and r["email"] == "cg_a3_primary@example.org" for r in rows_pri)

    # Secondary sees caregiver list read-only with emails redacted
    r_list_sec = client.get("/api/auth/caregivers/pat_a3_1", headers=h_sec)
    assert r_list_sec.status_code == 200
    assert all(r["email"] is None for r in r_list_sec.json())

    # Secondary cannot assign or revoke
    assert client.post(
        "/api/auth/caregivers/assign",
        headers=h_sec,
        json={"patient_id": "pat_a3_1", "caregiver_email": "cg_a3_candidate@example.org", "access_level": "secondary_caregiver"},
    ).status_code == 403
    assert client.post(
        "/api/auth/caregivers/revoke",
        headers=h_sec,
        json={"patient_id": "pat_a3_1", "caregiver_id": "cg_a3_primary"},
    ).status_code == 403

    # Primary assigns and then revokes candidate secondary caregiver
    r_assign = client.post(
        "/api/auth/caregivers/assign",
        headers=h_pri,
        json={"patient_id": "pat_a3_1", "caregiver_email": "cg_a3_candidate@example.org", "access_level": "secondary_caregiver"},
    )
    assert r_assign.status_code == 200, r_assign.text
    assert r_assign.json()["caregiver_id"] == "cg_a3_candidate"

    r_after_assign = client.get("/api/auth/caregivers/pat_a3_1", headers=h_pri)
    assert len(r_after_assign.json()) == 3

    r_revoke = client.post(
        "/api/auth/caregivers/revoke",
        headers=h_pri,
        json={"patient_id": "pat_a3_1", "caregiver_id": "cg_a3_candidate"},
    )
    assert r_revoke.status_code == 200, r_revoke.text
    r_after_revoke = client.get("/api/auth/caregivers/pat_a3_1", headers=h_pri)
    assert len(r_after_revoke.json()) == 2


def test_minimal_indoor_context_contract_never_infers_floor_or_room_from_gps():
    raw_dev = _seed_a3_accounts()
    client = _https_client()
    tok_pri = _login(client, "cg_a3_primary@example.org", "CaregiverPassword!123")
    _grant_consent(client, tok_pri, "pat_a3_1", "cg_a3_primary")

    # 1. Attempting to pass floor/room without IPS hardware is rejected by schema validator
    with pytest.raises(ValidationError, match="infrastructure_available"):
        IndoorLocationContext(
            building_id="bldg_1",
            floor_number=2,
            floor_label="2F",
            positioning_source=IndoorPositioningSource.NONE,
            infrastructure_available=False,
        )

    # 2. Telemetry without indoor_context remains 100% backward compatible
    base_ts = datetime.now(timezone.utc)
    r_gps_only = client.post(
        "/api/telemetry/ingest",
        headers={"Authorization": f"Bearer {raw_dev}"},
        json=_telemetry_body((base_ts - timedelta(seconds=10)).isoformat()),
    )
    assert r_gps_only.status_code == 200, r_gps_only.text
    assert r_gps_only.json().get("indoor_context") is None

    # 3. Telemetry rejecting fabricated floor from GPS via HTTP API returns 422
    r_bad_indoor = client.post(
        "/api/telemetry/ingest",
        headers={"Authorization": f"Bearer {raw_dev}"},
        json=_telemetry_body(
            (base_ts - timedelta(seconds=5)).isoformat(),
            indoor_context={
                "building_name": "Clinic",
                "floor_label": "Floor 3",
                "positioning_source": "NONE",
                "infrastructure_available": False,
            },
        ),
    )
    assert r_bad_indoor.status_code == 422

    # 4. Explicit IPS hardware metadata passes through untouched and does not affect risk scoring
    r_with_ips = client.post(
        "/api/telemetry/ingest",
        headers={"Authorization": f"Bearer {raw_dev}"},
        json=_telemetry_body(
            base_ts.isoformat(),
            indoor_context={
                "building_id": "care_wing_a",
                "building_name": "East Care Pavilion",
                "floor_number": 2,
                "floor_label": "Floor 2",
                "room_id": "rm_204",
                "room_label": "Memory Care Lounge",
                "restricted_area": True,
                "positioning_source": "BLE_BEACON",
                "infrastructure_available": True,
            },
        ),
    )
    assert r_with_ips.status_code == 200, r_with_ips.text
    out = r_with_ips.json()
    assert out["indoor_context"]["floor_label"] == "Floor 2"
    assert out["indoor_context"]["room_label"] == "Memory Care Lounge"
    assert out["indoor_context"]["restricted_area"] is True
    assert out["indoor_context"]["positioning_source"] == "BLE_BEACON"
    assert out["risk_tier"] == r_gps_only.json()["risk_tier"]


def test_group_erasure_and_isolated_backup_restore_drill(tmp_path, monkeypatch):
    _seed_a3_accounts()
    client = _https_client()
    tok_pri = _login(client, "cg_a3_primary@example.org", "CaregiverPassword!123")
    _grant_consent(client, tok_pri, "pat_a3_1", "cg_a3_primary")

    async def _seed_other_patient_consent():
        async with app_db.async_session() as session:
            session.add(
                ConsentRecordRow(
                    user_id="pat_a3_2",
                    guardian_granted=True,
                    guardian_granted_at=datetime.now(timezone.utc),
                    guardian_id="cg_a3_primary",
                    end_user_consent_applicable=False,
                    data_retention_ack=True,
                )
            )
            await session.commit()

    asyncio.run(_seed_other_patient_consent())
    asyncio.run(
        link_caregiver_patient(
            caregiver_id="cg_a3_primary",
            patient_id="pat_a3_2",
            access_level="primary_guardian",
            granted_by="test_seed",
        )
    )

    r_g1 = client.post(
        "/api/groups",
        headers={"Authorization": f"Bearer {tok_pri}"},
        json={
            "name": "Patient 1 Group",
            "group_type": "family",
            "primary_patient_id": "pat_a3_1",
            "members": [{"member_id": "companion_x", "display_label": "Helper", "member_role": "secondary_companion"}],
        },
    )
    assert r_g1.status_code == 201
    r_g2 = client.post(
        "/api/groups",
        headers={"Authorization": f"Bearer {tok_pri}"},
        json={
            "name": "Patient 2 Group",
            "group_type": "care_group",
            "primary_patient_id": "pat_a3_2",
        },
    )
    assert r_g2.status_code == 201

    status_doc = describe_retention_status()
    assert "care_groups" in status_doc["never_auto_purged"]
    assert "care_group_members" in status_doc["never_auto_purged"]

    res_erase = asyncio.run(erase_patient_data("pat_a3_1", requested_by="pat_a3_1"))
    assert res_erase["deleted"]["care_groups"] >= 1
    assert res_erase["deleted"]["care_group_members"] >= 1

    async def _check_remaining():
        async with app_db.async_session() as session:
            g_rows = (await session.execute(select(CareGroupRow))).scalars().all()
            m_rows = (await session.execute(select(CareGroupMemberRow))).scalars().all()
            return g_rows, m_rows

    g_rows, m_rows = asyncio.run(_check_remaining())
    assert [g.primary_patient_id for g in g_rows] == ["pat_a3_2"]
    assert all(m.group_id == g_rows[0].group_id for m in m_rows)

    # Encrypted WAL backup & isolated restore drill on a tmp_path DB containing care_groups rows
    iso_db = tmp_path / "a3_live.db"
    bak_path = tmp_path / "backups" / "a3_bak.mgbak"
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY", _TEST_BACKUP_KEY_HEX)
    monkeypatch.setenv("BACKUP_ENCRYPTION_KEY_ID", "a3k1")

    iso_engine = create_async_engine(f"sqlite+aiosqlite:///{iso_db}", echo=False)
    event.listen(iso_engine.sync_engine, "connect", app_db._configure_sqlite_connection)

    async def _seed_iso():
        await app_db.apply_schema_and_migrations(iso_engine)
        async with iso_engine.begin() as conn:
            await conn.execute(
                CareGroupRow.__table__.insert().values(
                    group_id="grp_restore_1",
                    name="Restore Test Group",
                    group_type="school_trip",
                    primary_patient_id="pat_restore",
                    created_by="cg_restore",
                )
            )
            await conn.execute(
                CareGroupMemberRow.__table__.insert().values(
                    group_id="grp_restore_1",
                    member_id="pat_restore",
                    display_label="Student",
                    member_role="patient",
                )
            )

    asyncio.run(_seed_iso())
    asyncio.run(iso_engine.dispose())

    create_sqlite_backup(iso_db, bak_path)
    drill = asyncio.run(validate_restore_drill(bak_path, verify_startup_schema=True))
    assert drill["drill_status"] == "passed"
    assert drill["integrity_ok"] is True
    assert drill["foreign_key_ok"] is True
    assert drill["startup_checks"]["table_row_counts"]["care_groups"] == 1
    assert drill["startup_checks"]["table_row_counts"]["care_group_members"] == 1


def test_expired_companion_session_never_exposed_in_live_group_snapshot():
    _seed_a3_accounts()
    client = _https_client()
    tok_pri = _login(client, "cg_a3_primary@example.org", "CaregiverPassword!123")
    h_pri = {"Authorization": f"Bearer {tok_pri}"}
    _grant_consent(client, tok_pri, "pat_a3_1", "cg_a3_primary")

    r_inv = client.post(
        "/api/companion/sessions/create",
        headers=h_pri,
        json={"patient_id": "pat_a3_1", "companion_alias": "Expired Escort", "validity_minutes": 10},
    )
    assert r_inv.status_code == 200, r_inv.text
    session_id = r_inv.json()["session_id"]
    invite_token = r_inv.json()["invite_token"]

    r_cons = client.post(
        "/api/companion/invite/consent",
        headers={"X-Companion-Token": invite_token},
        json={"granted": True, "companion_alias": "Expired Escort"},
    )
    assert r_cons.status_code == 200, r_cons.text

    r_loc = client.post(
        f"/api/companion/sessions/{session_id}/location",
        json={"companion_token": invite_token, "lat": 37.7755, "lng": -122.4194, "accuracy_m": 5.0},
    )
    assert r_loc.status_code == 200, r_loc.text

    r_grp = client.post(
        "/api/groups",
        headers=h_pri,
        json={
            "name": "Expiry Check Group",
            "group_type": "family",
            "primary_patient_id": "pat_a3_1",
            "members": [
                {
                    "member_id": "comp_expired",
                    "display_label": "Expired Escort",
                    "member_role": "secondary_companion",
                    "companion_session_id": session_id,
                }
            ],
        },
    )
    assert r_grp.status_code == 201, r_grp.text
    group_id = r_grp.json()["group_id"]

    # Force expires_at into the past while status remains ACTIVE in SQLite
    async def _expire_session_row():
        async with app_db.async_session() as session:
            await session.execute(
                update(CompanionSessionRow)
                .where(CompanionSessionRow.session_id == session_id)
                .values(expires_at=datetime.now(timezone.utc) - timedelta(minutes=5))
            )
            await session.commit()

    asyncio.run(_expire_session_row())

    r_live = client.get(f"/api/groups/{group_id}/live", headers=h_pri)
    assert r_live.status_code == 200, r_live.text
    comp_member = next(m for m in r_live.json()["members"] if m["member_id"] == "comp_expired")
    assert comp_member["location_status"] == "NO_DEVICE_FIX"
    assert comp_member["cohesion_status"] == "UNVERIFIED"
    assert comp_member["lat"] is None
    assert comp_member["lng"] is None
    assert comp_member["last_seen_at"] is None


def test_care_group_patient_peers_trigger_debounced_separation_dedup_and_rejoin_autoresolve():
    """
    A CareGroup with two consented patients (without any CompanionSession) must:
    1. Trigger a single debounced Tier-2 group_separation alert when separated > 50m.
    2. Deduplicate subsequent separated telemetry onto the same alert_id.
    3. Auto-resolve the alert to AUTO_RESOLVED when they reunite within 50m.
    4. Remain honestly unverified (no false alert) when a CareGroup only has unlinked caregiver members.
    """
    raw_dev = _seed_a3_accounts()
    client = _https_client()
    tok_pri = _login(client, "cg_a3_primary@example.org", "CaregiverPassword!123")
    h_pri = {"Authorization": f"Bearer {tok_pri}"}
    _grant_consent(client, tok_pri, "pat_a3_1", "cg_a3_primary")

    async def _seed_pat2_link_and_dev() -> str:
        await link_caregiver_patient(
            caregiver_id="cg_a3_primary",
            patient_id="pat_a3_2",
            access_level="primary_guardian",
            granted_by="test_seed",
        )
        _, pat2_dev = await create_patient_device(
            patient_id="pat_a3_2",
            device_name="Wristband A3-2",
            created_by="cg_a3_primary",
        )
        return pat2_dev

    pat2_dev = asyncio.run(_seed_pat2_link_and_dev())
    _grant_consent(client, tok_pri, "pat_a3_2", "cg_a3_primary")

    # 1. Group with ONLY an unlinked primary_caregiver (no companion_session_id, no GPS) -> no false alert
    r_unlinked = client.post(
        "/api/groups",
        headers=h_pri,
        json={
            "name": "Caregiver Only Walk",
            "group_type": "family",
            "primary_patient_id": "pat_a3_1",
            "members": [
                {"member_id": "cg_a3_primary", "display_label": "Primary Mom", "member_role": "primary_caregiver"}
            ],
        },
    )
    assert r_unlinked.status_code == 201, r_unlinked.text
    gid_unlinked = r_unlinked.json()["group_id"]

    t0 = datetime.now(timezone.utc) - timedelta(seconds=20)
    r_p1_base = client.post(
        "/api/telemetry/ingest",
        headers={"Authorization": f"Bearer {raw_dev}"},
        json=_telemetry_body(t0.isoformat()),
    )
    assert r_p1_base.status_code == 200
    assert client.get("/api/alerts/user/pat_a3_1", headers=h_pri).json() == []
    assert client.delete(f"/api/groups/{gid_unlinked}", headers=h_pri).status_code == 200

    # 2. School Trip group with consented pat_a3_2 (no CompanionSession)
    r_grp = client.post(
        "/api/groups",
        headers=h_pri,
        json={
            "name": "Museum School Trip",
            "group_type": "school_trip",
            "primary_patient_id": "pat_a3_1",
            "members": [
                {"member_id": "pat_a3_2", "display_label": "Peer Arthur", "member_role": "patient"}
            ],
        },
    )
    assert r_grp.status_code == 201, r_grp.text

    # Seed pat_a3_2 ~155m north of pat_a3_1
    r_p2 = client.post(
        "/api/telemetry/ingest",
        headers={"Authorization": f"Bearer {pat2_dev}"},
        json={
            **_telemetry_body((t0 + timedelta(seconds=1)).isoformat()),
            "user_id": "pat_a3_2",
            "location": {"lat": 37.7763, "lng": -122.4194},
        },
    )
    assert r_p2.status_code == 200, r_p2.text

    # Reading 1 separated (debouncing -> no alert yet)
    assert client.post(
        "/api/telemetry/ingest",
        headers={"Authorization": f"Bearer {raw_dev}"},
        json=_telemetry_body((t0 + timedelta(seconds=2)).isoformat()),
    ).status_code == 200
    assert [
        a for a in client.get("/api/alerts/user/pat_a3_1", headers=h_pri).json()
        if a.get("zone_id") == "group_separation"
    ] == []

    # Reading 2 separated -> triggers single persistent PENDING alert
    assert client.post(
        "/api/telemetry/ingest",
        headers={"Authorization": f"Bearer {raw_dev}"},
        json=_telemetry_body((t0 + timedelta(seconds=4)).isoformat()),
    ).status_code == 200
    # Reading 3 still separated -> deduplicates cleanly (still 1 alert)
    assert client.post(
        "/api/telemetry/ingest",
        headers={"Authorization": f"Bearer {raw_dev}"},
        json=_telemetry_body((t0 + timedelta(seconds=6)).isoformat()),
    ).status_code == 200

    sep_alerts = [
        a for a in client.get("/api/alerts/user/pat_a3_1", headers=h_pri).json()
        if a.get("zone_id") == "group_separation"
    ]
    assert len(sep_alerts) == 1
    assert sep_alerts[0]["status"] == "PENDING"
    assert sep_alerts[0]["alert_tier"] == 2
    alert_id = sep_alerts[0]["alert_id"]

    # 3. pat_a3_1 moves right next to pat_a3_2 (<= 50m) for 2 readings -> AUTO_RESOLVED
    for step in (8, 10):
        assert client.post(
            "/api/telemetry/ingest",
            headers={"Authorization": f"Bearer {raw_dev}"},
            json={
                **_telemetry_body((t0 + timedelta(seconds=step)).isoformat()),
                "location": {"lat": 37.7763, "lng": -122.4194},
            },
        ).status_code == 200

    resolved_alerts = [
        a for a in client.get("/api/alerts/user/pat_a3_1", headers=h_pri).json()
        if a.get("alert_id") == alert_id
    ]
    assert len(resolved_alerts) == 1
    assert resolved_alerts[0]["status"] == "AUTO_RESOLVED"
