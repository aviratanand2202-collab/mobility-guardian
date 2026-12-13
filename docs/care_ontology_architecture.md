# Mobility Guardian — Patient-Centred Care Ontology & Technical Handoff

## 1. Product Purpose & Care Journey
Mobility Guardian is a **patient-centred safety, monitoring, and care-continuity platform** designed for people living with dementia, Alzheimer's disease, and related cognitive impairments. It supports:
1. **Medical Care & Clinical Context:** Patient care profiles (emergency contacts, allergies, comorbidities, communication needs, mobility aids, triggers, calming strategies) and append-only clinical records with explicit provenance (`CLINICIAN_CONFIRMED`, `TRANSCRIBED_FROM_CLINICIAN_DOCUMENT`, `CAREGIVER_REPORTED`, `SUSPECTED`).
2. **Medical-to-Home Transition (Discharge):** Care plans, discharge summaries, follow-up appointments, equipment checklists, and **patient-specific configurable readiness checklists** (computing readiness strictly from items marked `required` for that patient, with an explicit disclaimer that checklist completion does not constitute clinical discharge approval).
3. **Ongoing Home Care & Safety:** Medication reconciliation & duplicate-safe administration tracking, daily caregiver tasks & shift handovers, typed daily care observations (`FALL_INCIDENT`, `BEHAVIOURAL`, `MOBILITY`, `HYDRATION_NUTRITION`, `SLEEP`), safe zones, companion walking sessions, and categorized emergency/safety alerts.

---

## 2. System Architecture & Component Responsibilities

- **Backend (`backend/app/`):** FastAPI async application backed by SQLite (`WAL` mode, `foreign_keys=ON`, `busy_timeout=5000ms`), Argon2id password hashing, short-lived HS256 JWT access tokens, rotating HttpOnly refresh cookies, single-use WebSocket handshake tickets, and `PatientDeviceRow` (`mgd_...`) bearer tokens.
- **Routers & API Contracts:**
  - `auth.py` (`/api/auth`): Capabilities, patient registration, login, refresh rotation, logout, `/me` (populated with `assigned_patients` for `caregiver` and `clinician`), WebSocket tickets, caregiver assignment/revocation, and patient device provisioning/revocation (`POST /api/auth/devices`, `GET /api/auth/devices/{patient_id}`, `POST /api/auth/devices/{device_id}/revoke`).
  - `family.py` (`/api/family`): Family Hub overview (including pending tasks, active meds, and discharge readiness), managed member onboarding, and hashed single-use family invitations.
  - `consent.py` (`/api/consent`): §2.7 dual-consent recording (`POST /api/consent/record`), scoped revocation (`POST /api/consent/revoke` with `scope="telemetry"` vs `scope="all"`), and full patient erasure (`DELETE /api/consent/{user_id}/data`).
  - `care.py`, `care_phase2.py`, `care_phase3.py`, `care_phase4.py` (`/api/care`):
    - Phase 1: `GET|PUT /api/care/profile/{patient_id}`, `GET|POST /api/care/clinical/{patient_id}`, `GET /api/care/audit/{patient_id}`.
    - Phase 2: `GET|POST /api/care/plans/{patient_id}`, `POST .../acknowledge`, `GET|PUT /api/care/discharge/{patient_id}`, `POST .../readiness/{item_id}/acknowledge`, `GET|POST /api/care/medications/{patient_id}`, `PUT .../reconciliation`, `POST .../schedules`, `PATCH .../schedules/{schedule_id}`, `GET|POST .../administrations`, `GET|POST /api/care/tasks/{patient_id}`, `PATCH /api/care/tasks/{patient_id}/{task_id}`, `GET|POST|DELETE /api/care/clinicians/{patient_id}`.
    - Phase 3: `GET|POST /api/care/observations/{patient_id}`, `GET /api/care/daily-care-summary/{patient_id}`.
    - Phase 4: `GET /api/care/trends/{patient_id}`, `GET /api/care/fhir/export/{patient_id}`.
  - `telemetry.py`, `safe_zones.py`, `alerts.py`, `companion.py`, `groups.py`, `risk_history.py`, `wearable.py`, `model_comparison.py`: Telemetry ingestion, geofence state machine, SOS & categorized alert lifecycle (`POST /api/alerts/incident`, `POST /api/alerts/{id}/resolve`), companion sessions, care groups, daily movement summaries, wearable endpoints, and ML comparison metrics.
- **Frontend (`frontend/src/`):**
  - `App.jsx`: Role-aware routing (`Family Hub`, `Caregiver View` / `My Safety View`, `Clinician View`, `Technical Inspector`, `Model Comparison`) and role-aware WebSocket/polling lifecycle (`clinician` and `technical` sessions never poll caregiver-only telemetry, safe-zone, alert, or consent endpoints).
  - Caregiver/Patient Panels: `FamilyDashboard.jsx`, `CaregiverDashboard.jsx`, `PatientCareProfilePanel.jsx`, `DeviceManagementPanel.jsx`, `MedicationCarePanel.jsx`, `DischargeTasksPanel.jsx`, `DailyCareLogPanel.jsx`, `PatientLocationSenderPanel.jsx`, `SavedPlacesPanel.jsx`, `DailySummaryPanel.jsx`, `CaregiverTeamGroupsPanel.jsx`, `TrustedCompanionPanel.jsx`.
  - Clinician Workspace: `ClinicianDashboard.jsx` (scoped solely to assigned patients' clinical records, medications, discharge/care plans, daily observations, and FHIR R4 export).

---

## 3. Roles, Consent Scopes & Privacy Boundaries

| Role | Scope & Permissions | Restrictions |
|---|---|---|
| **`patient`** | View own safety view, manage own consent, stream foreground browser GPS with `mgd_...` token, erase own data. | Cannot administer other patients or provision/revoke caregiver links. |
| **`caregiver`** (`primary_guardian` / `secondary_caregiver`) | View assigned members; `primary_guardian` manages consent, safe zones, devices, caregivers, clinicians, and care profiles; `secondary_caregiver` reads, acknowledges/resolves alerts, logs medication doses, tasks, and observations. | Cannot claim `CLINICIAN_CONFIRMED` provenance; no access to unassigned patients. |
| **`clinician`** | Scoped per patient via `clinician_patient_access` (`can_read_medical`, `can_write_clinical`, `can_author_plans`, `can_read_emergency`). | No guardian, family, consent-management, safe-zone, or device-admin privileges. |
| **`technical`** | `Technical Inspector` and `Model Comparison` views. | Blocked (`403`) from all patient personal, location, medical, care, and FHIR endpoints. |

- **Consent Scopes (`ConsentRecordRow` + `POST /api/consent/revoke`):**
  - `scope="telemetry"` withdraws telemetry/geofence/companion consent and closes active telemetry WebSockets while preserving authorized caregiver/clinician access to care profiles, clinical records, medications, and observations.
  - `scope="all"` sets `care_consent_revoked=True`, blocking both telemetry and all `/api/care/*` medical/observation/trend/FHIR endpoints (`403`) while keeping `GET /api/care/audit/{patient_id}` and `DELETE /api/consent/{user_id}/data` available.
- **Audit & Erasure (`audit_service.py`, `data_lifecycle.py`):**
  - `audit_events` stores minimal non-PII metadata keyed by `patient_ref_hmac` (HMAC-SHA256 using `AUDIT_HMAC_KEY`, or deterministic fallback to `JWT_SECRET` when unset).
  - `erase_patient_data()` atomically deletes all patient-scoped telemetry, alert, device, care profile, clinical, plan, discharge, medication, task, clinician-access, and observation rows, leaving only one non-PII `PATIENT_DATA_ERASED` audit receipt.

---

## 4. Medication Safety, Timezone & DST Behaviour

- `MedicationRow` tracks reconciliation status (`CONTINUED`, `NEW`, `CHANGED`, `HELD`, `DISCONTINUED`). Held or discontinued medications reject administration (`409`).
- `MedicationScheduleRow` supports `RECURRING` (validated 24-hour `HH:MM` slots) and `PRN` (minimum interval in minutes + daily dose cap in the schedule's IANA `timezone`).
- `MedicationAdministrationRow` enforces DB-level uniqueness on `(schedule_id, scheduled_for)`.
- **Deterministic Occurrence & DST Rules (`_slot_local_to_utc` / `_resolve_occurrence_utc`):**
  - Alternate client timestamps on the same local date snap to the configured slot in the schedule's IANA timezone, preventing duplicate UI clicks or concurrent requests from creating duplicate records (`409`).
  - Nonexistent spring-forward wall-clock times (e.g., `02:30` on `2026-03-08` in `America/New_York`) are rejected (`422`).
  - Ambiguous fall-back wall-clock times (e.g., `01:30` on `2026-11-01` in `America/New_York`) are rejected (`422`) unless disambiguated by an explicit UTC `scheduled_for` matching `fold=0` or `fold=1`.
  - Mobility Guardian never recommends dose changes or compensating doses for missed medications.

---

## 5. FHIR R4 Export, ML Isolation & Known Limitations

- **FHIR R4 Export (`GET /api/care/fhir/export/{patient_id}`):** Generates a read-only `Bundle` (`type="collection"`) from stored `Patient`, `Condition` (mapping `certainty_status` to `verificationStatus`), `MedicationRequest`, and `Observation` records without fabricating clinical codes or missing fields.
- **ML Isolation:** Existing ML shadow inference, `ml/models/`, and `ModelComparisonDashboard` remain isolated from care-management tables. Longitudinal trends (`GET /api/care/trends/{patient_id}`) are descriptive only (`INFORMATIONAL_UNVALIDATED`) and never feed back into ML scoring or automated clinical escalation.
- **Known Limitations:**
  - **Browser GPS:** `PatientLocationSenderPanel` and `CompanionInvitePortal` operate only in the browser foreground; mobile OSes suspend geolocation when locked or backgrounded.
  - **Hardware:** Physical wearable BLE/MQTT streams and indoor positioning beacons (IPS) are not validated in this repository.
  - **Clinical Validation:** High-risk medication overdue thresholds, fall-to-emergency escalation rules, formal legal retention periods (`RETENTION_PURGE_ENABLED=false` by default), and `ABNORMAL_ROUTINE` thresholds require clinician/legal validation before clinical pilot use.
