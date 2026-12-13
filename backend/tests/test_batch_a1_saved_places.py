"""
Batch A1 Regression Tests: Saved Places Categories, DB Migration, CRUD, RBAC, Consent & Geofence Preservation.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sys
import pytest

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from fastapi.testclient import TestClient
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import create_async_engine

import app.db as app_db
from app.db import (
    AlertRecordRow,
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
from app.routers.safe_zones import _row_to_response
from app.services.auth_service import (
    create_patient_device,
    link_caregiver_patient,
    provision_user_account,
)
from app.services.data_lifecycle import erase_patient_data
from app.services.inference_service import reset_inference_engine
from app.services.rate_limiter import reset_rate_limiters
from app.state_machines.behavioral_escalation import reset_behavioral_state
from app.websocket import risk_stream

_PROD_JWT_SECRET = "batch_a1_prod_test_jwt_secret_minimum_32_bytes_key"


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


def _seed_rbac_fixture() -> str:
    async def _setup() -> str:
        await provision_user_account(
            user_id="pat_a1",
            email="pat_a1@example.org",
            password="PatientPassword!123",
            role="patient",
            display_name="Eleanor",
        )
        await provision_user_account(
            user_id="pat_a1_other",
            email="pat_a1_other@example.org",
            password="PatientPassword!123",
            role="patient",
            display_name="Arthur",
        )
        await provision_user_account(
            user_id="cg_a1_primary",
            email="cg_a1_primary@example.org",
            password="CaregiverPassword!123",
            role="caregiver",
            display_name="Primary Maya",
        )
        await provision_user_account(
            user_id="cg_a1_secondary",
            email="cg_a1_secondary@example.org",
            password="CaregiverPassword!123",
            role="caregiver",
            display_name="Secondary Leo",
        )
        await provision_user_account(
            user_id="cg_a1_unassigned",
            email="cg_a1_unassigned@example.org",
            password="CaregiverPassword!123",
            role="caregiver",
            display_name="Unassigned Sam",
        )
        await provision_user_account(
            user_id="tech_a1",
            email="tech_a1@example.org",
            password="TechPassword!123",
            role="technical",
            display_name="Operator",
        )
        await link_caregiver_patient(
            caregiver_id="cg_a1_primary",
            patient_id="pat_a1",
            access_level="primary_guardian",
            granted_by="test_seed",
        )
        await link_caregiver_patient(
            caregiver_id="cg_a1_secondary",
            patient_id="pat_a1",
            access_level="secondary_caregiver",
            granted_by="cg_a1_primary",
        )
        _, raw_dev = await create_patient_device(
            patient_id="pat_a1",
            device_name="Wrist Tracker",
            created_by="cg_a1_primary",
        )
        return raw_dev

    return asyncio.run(_setup())


def test_saved_places_categories_backward_compat_and_crud():
    _seed_rbac_fixture()
    client = _https_client()
    tok_pri = _login(client, "cg_a1_primary@example.org", "CaregiverPassword!123")
    _grant_consent(client, tok_pri, "pat_a1", "cg_a1_primary")
    h_pri = {"Authorization": f"Bearer {tok_pri}"}

    # 1. Omitted category defaults safely to custom
    r_def = client.post(
        "/api/safe-zones/pat_a1",
        headers=h_pri,
        json={
            "name": "Neighborhood Park",
            "geometry_type": "circle",
            "center_lat": 37.7749,
            "center_lng": -122.4194,
            "radius_m": 200.0,
        },
    )
    assert r_def.status_code == 201, r_def.text
    assert r_def.json()["category"] == "custom"

    # 2. All five supported categories + display alias normalization
    cases = [
        ("Home Residence", "home", "home"),
        ("Lincoln High", "school", "school"),
        ("City General", "hospital", "hospital"),
        ("Aunt Clara House", "Relatives' Home", "relatives_home"),
        ("Library Stop", "Custom", "custom"),
    ]
    created_ids = []
    for name, cat_in, expected in cases:
        r = client.post(
            "/api/safe-zones/pat_a1",
            headers=h_pri,
            json={
                "name": name,
                "category": cat_in,
                "geometry_type": "circle",
                "center_lat": 37.775,
                "center_lng": -122.418,
                "radius_m": 150.0,
            },
        )
        assert r.status_code == 201, r.text
        assert r.json()["category"] == expected
        created_ids.append(r.json()["zone_id"])

    # 3. Invalid category rejected with 422
    r_bad = client.post(
        "/api/safe-zones/pat_a1",
        headers=h_pri,
        json={
            "name": "Invalid Cat",
            "category": "airport_lounge",
            "geometry_type": "circle",
            "center_lat": 37.775,
            "center_lng": -122.418,
            "radius_m": 150.0,
        },
    )
    assert r_bad.status_code == 422

    # 4. Polygon creation + rename/category update + soft-disable + re-enable + permanent delete
    poly_verts = [
        [37.7740, -122.4200],
        [37.7755, -122.4200],
        [37.7755, -122.4185],
        [37.7740, -122.4185],
    ]
    r_poly = client.post(
        "/api/safe-zones/pat_a1",
        headers=h_pri,
        json={
            "name": "Clinic Campus",
            "category": "hospital",
            "geometry_type": "polygon",
            "polygon_vertices": poly_verts,
        },
    )
    assert r_poly.status_code == 201, r_poly.text
    poly_id = r_poly.json()["zone_id"]
    assert r_poly.json()["category"] == "hospital"
    assert r_poly.json()["polygon_vertices"] == poly_verts

    r_upd = client.put(
        f"/api/safe-zones/pat_a1/{poly_id}",
        headers=h_pri,
        json={"name": "Care Center", "category": "relatives_home"},
    )
    assert r_upd.status_code == 200
    assert r_upd.json()["name"] == "Care Center"
    assert r_upd.json()["category"] == "relatives_home"
    assert r_upd.json()["polygon_vertices"] == poly_verts

    r_dis = client.delete(f"/api/safe-zones/pat_a1/{poly_id}", headers=h_pri)
    assert r_dis.status_code == 200
    assert r_dis.json()["status"] == "disabled"

    r_re = client.put(
        f"/api/safe-zones/pat_a1/{poly_id}",
        headers=h_pri,
        json={"is_enabled": True},
    )
    assert r_re.status_code == 200
    assert r_re.json()["is_enabled"] is True

    r_del = client.delete(f"/api/safe-zones/pat_a1/{poly_id}?permanent=true", headers=h_pri)
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "deleted"
    assert client.get(f"/api/safe-zones/pat_a1/{poly_id}", headers=h_pri).status_code == 404


def test_legacy_safe_zones_table_migration_defaults_category_to_custom(tmp_path: Path):
    """Isolated SQLite DB without category column migrates cleanly via apply_schema_and_migrations."""
    legacy_db = tmp_path / "legacy_safe_zones.db"
    iso_engine = create_async_engine(f"sqlite+aiosqlite:///{legacy_db}", echo=False)

    async def _run_migration_check():
        try:
            async with iso_engine.begin() as conn:
                await conn.execute(
                    text(
                        "CREATE TABLE safe_zones ("
                        "zone_id TEXT PRIMARY KEY, "
                        "user_id TEXT NOT NULL, "
                        "name TEXT NOT NULL, "
                        "description TEXT, "
                        "geometry_type TEXT NOT NULL DEFAULT 'circle', "
                        "center_lat FLOAT, "
                        "center_lng FLOAT, "
                        "radius_m FLOAT, "
                        "polygon_vertices_json TEXT, "
                        "is_enabled BOOLEAN NOT NULL DEFAULT 1, "
                        "created_at DATETIME NOT NULL, "
                        "updated_at DATETIME NOT NULL)"
                    )
                )
                await conn.execute(
                    text(
                        "INSERT INTO safe_zones "
                        "(zone_id, user_id, name, geometry_type, center_lat, center_lng, radius_m, is_enabled, created_at, updated_at) "
                        "VALUES ('zone_legacy_1', 'pat_legacy', 'Old Home', 'circle', 37.77, -122.41, 200.0, 1, "
                        "'2026-10-01T10:00:00Z', '2026-10-01T10:00:00Z')"
                    )
                )

            await app_db.apply_schema_and_migrations(iso_engine)
            # Re-run to confirm idempotency
            await app_db.apply_schema_and_migrations(iso_engine)

            async with iso_engine.connect() as conn:
                cols = [r[1] for r in (await conn.execute(text("PRAGMA table_info(safe_zones)"))).fetchall()]
                assert "category" in cols
                cat = (
                    await conn.execute(
                        text("SELECT category FROM safe_zones WHERE zone_id = 'zone_legacy_1'")
                    )
                ).scalar_one()
                assert cat == "custom"

            # Verify ORM fallback if an older/blank value is present
            now = datetime.now(timezone.utc)
            legacy_row = SafeZoneRow(
                zone_id="zone_legacy_blank",
                user_id="pat_legacy",
                name="Blank Cat",
                category="",
                geometry_type="circle",
                center_lat=37.77,
                center_lng=-122.41,
                radius_m=150.0,
                is_enabled=True,
                created_at=now,
                updated_at=now,
            )
            assert _row_to_response(legacy_row).category.value == "custom"
        finally:
            await iso_engine.dispose()

    asyncio.run(_run_migration_check())


def test_saved_places_rbac_consent_and_secondary_caregiver_readonly():
    _seed_rbac_fixture()
    client = _https_client()

    tok_pri = _login(client, "cg_a1_primary@example.org", "CaregiverPassword!123")
    tok_sec = _login(client, "cg_a1_secondary@example.org", "CaregiverPassword!123")
    tok_unassigned = _login(client, "cg_a1_unassigned@example.org", "CaregiverPassword!123")
    tok_pat = _login(client, "pat_a1@example.org", "PatientPassword!123")
    tok_pat_other = _login(client, "pat_a1_other@example.org", "PatientPassword!123")
    tok_tech = _login(client, "tech_a1@example.org", "TechPassword!123")

    h_pri = {"Authorization": f"Bearer {tok_pri}"}
    h_sec = {"Authorization": f"Bearer {tok_sec}"}
    h_unassigned = {"Authorization": f"Bearer {tok_unassigned}"}
    h_pat = {"Authorization": f"Bearer {tok_pat}"}
    h_pat_other = {"Authorization": f"Bearer {tok_pat_other}"}
    h_tech = {"Authorization": f"Bearer {tok_tech}"}

    zone_body = {
        "name": "Home",
        "category": "home",
        "geometry_type": "circle",
        "center_lat": 37.7749,
        "center_lng": -122.4194,
        "radius_m": 200.0,
    }

    # Before consent: primary caregiver cannot create or list safe zones
    assert client.post("/api/safe-zones/pat_a1", headers=h_pri, json=zone_body).status_code == 403
    assert client.get("/api/safe-zones/pat_a1", headers=h_pri).status_code == 403

    # Grant consent
    _grant_consent(client, tok_pri, "pat_a1", "cg_a1_primary")

    # Primary caregiver creates zone
    r_create = client.post("/api/safe-zones/pat_a1", headers=h_pri, json=zone_body)
    assert r_create.status_code == 201, r_create.text
    zid = r_create.json()["zone_id"]

    # Secondary caregiver: read-only allowed, mutations strictly 403
    r_sec_list = client.get("/api/safe-zones/pat_a1", headers=h_sec)
    assert r_sec_list.status_code == 200
    assert len(r_sec_list.json()) == 1
    assert client.get(f"/api/safe-zones/pat_a1/{zid}", headers=h_sec).status_code == 200
    assert client.post("/api/safe-zones/pat_a1", headers=h_sec, json=zone_body).status_code == 403
    assert client.put(f"/api/safe-zones/pat_a1/{zid}", headers=h_sec, json={"name": "Hack"}).status_code == 403
    assert client.delete(f"/api/safe-zones/pat_a1/{zid}", headers=h_sec).status_code == 403

    # Patient self: read-only allowed, mutations 403; cross-patient 403
    assert client.get("/api/safe-zones/pat_a1", headers=h_pat).status_code == 200
    assert client.post("/api/safe-zones/pat_a1", headers=h_pat, json=zone_body).status_code == 403
    assert client.put(f"/api/safe-zones/pat_a1/{zid}", headers=h_pat, json={"name": "Hack"}).status_code == 403
    assert client.delete(f"/api/safe-zones/pat_a1/{zid}", headers=h_pat).status_code == 403
    assert client.get("/api/safe-zones/pat_a1", headers=h_pat_other).status_code == 403

    # Unassigned caregiver & technical role: all 403
    assert client.get("/api/safe-zones/pat_a1", headers=h_unassigned).status_code == 403
    assert client.post("/api/safe-zones/pat_a1", headers=h_unassigned, json=zone_body).status_code == 403
    assert client.get("/api/safe-zones/pat_a1", headers=h_tech).status_code == 403
    assert client.post("/api/safe-zones/pat_a1", headers=h_tech, json=zone_body).status_code == 403


def test_categorized_zone_geofence_lifecycle_and_patient_erasure():
    raw_dev = _seed_rbac_fixture()
    client = _https_client()
    tok_pri = _login(client, "cg_a1_primary@example.org", "CaregiverPassword!123")
    _grant_consent(client, tok_pri, "pat_a1", "cg_a1_primary")
    h_pri = {"Authorization": f"Bearer {tok_pri}"}
    h_dev = {"Authorization": f"Bearer {raw_dev}"}

    r_zone = client.post(
        "/api/safe-zones/pat_a1",
        headers=h_pri,
        json={
            "name": "City Hospital",
            "category": "hospital",
            "geometry_type": "circle",
            "center_lat": 37.7749,
            "center_lng": -122.4194,
            "radius_m": 150.0,
        },
    )
    assert r_zone.status_code == 201
    zid = r_zone.json()["zone_id"]

    def _tel(ts: str, lat: float, lng: float):
        return {
            "user_id": "pat_a1",
            "timestamp": ts,
            "location": {"lat": lat, "lng": lng},
            "sensor_metrics": {
                "horizontal_accuracy_m": 5.0,
                "speed_mps": 1.1,
                "heading_deg": 90.0,
                "activity_type": "WALKING",
                "battery_pct": 90,
            },
            "signal_status": {"state": "VALID"},
        }

    # Enter inside -> exit twice -> re-enter twice
    assert client.post("/api/telemetry/ingest", headers=h_dev, json=_tel("2026-10-10T10:00:00Z", 37.7749, -122.4194)).status_code == 200
    assert client.post("/api/telemetry/ingest", headers=h_dev, json=_tel("2026-10-10T10:01:00Z", 37.7790, -122.4194)).status_code == 200
    assert client.post("/api/telemetry/ingest", headers=h_dev, json=_tel("2026-10-10T10:02:00Z", 37.7795, -122.4194)).status_code == 200

    alerts_after_exit = client.get(f"/api/alerts/user/pat_a1?zone_id={zid}", headers=h_pri).json()
    assert len(alerts_after_exit) == 1
    assert alerts_after_exit[0]["status"] == "PENDING"

    assert client.post("/api/telemetry/ingest", headers=h_dev, json=_tel("2026-10-10T10:03:00Z", 37.7749, -122.4194)).status_code == 200
    assert client.post("/api/telemetry/ingest", headers=h_dev, json=_tel("2026-10-10T10:04:00Z", 37.7749, -122.4194)).status_code == 200
    alerts_after_reentry = client.get(f"/api/alerts/user/pat_a1?zone_id={zid}", headers=h_pri).json()
    assert len(alerts_after_reentry) == 1
    assert alerts_after_reentry[0]["status"] == "AUTO_RESOLVED"

    # Patient erasure deletes SafeZoneRow & GeofenceStateRow cleanly
    asyncio.run(erase_patient_data("pat_a1", requested_by="cg_a1_primary"))

    async def _verify_erased():
        async with app_db.async_session() as session:
            sz_count = len((await session.execute(select(SafeZoneRow).where(SafeZoneRow.user_id == "pat_a1"))).scalars().all())
            gf_count = len((await session.execute(select(GeofenceStateRow).where(GeofenceStateRow.user_id == "pat_a1"))).scalars().all())
            assert sz_count == 0
            assert gf_count == 0

    asyncio.run(_verify_erased())
