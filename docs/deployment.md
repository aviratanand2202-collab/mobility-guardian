# Deployment & Operations Runbook — Mobility Guardian

Mobility Guardian is architected as a **single-process, single-worker** backend (`uvicorn app.main:app`) backed by SQLite (WAL mode), an in-process background `TelemetrySilenceMonitor`, in-memory WebSocket connection registries, and optional in-process ML inference buffers.

> **Important:** Run **exactly 1 worker process** (`--workers 1` or default `uvicorn` without `--workers`). Running multiple OS worker processes causes duplicate `TelemetrySilenceMonitor` scans, split WebSocket connection registries, and divergent in-memory ML buffers.

## 1. Prerequisites & Build

### Backend
> **Note:** Both `backend/requirements.lock` and `ml/requirements.lock` are currently required to start `app.main` (even when `ENABLE_ML_INFERENCE_ENGINE=false`), because `backend/app/services/safe_zone_service.py` imports `ml.src.geofence` / `ml.src.profile`, which requires `numpy`.

```bash
cd backend
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --require-hashes -r requirements.lock
pip install --require-hashes -r ../ml/requirements.lock
```

### Frontend Production Bundle
```bash
cd frontend
npm ci
npm run build
# Outputs static bundle to frontend/dist/
```

## 2. Production Configuration & Fail-Closed Defaults

See [`.env.production.example`](../.env.production.example).

| Variable | Production Requirement | Notes |
|---|---|---|
| `APP_ENV` | `production` | Defaults fail-closed to `production` if unset or conflicting with `MOBILITY_ENV`. |
| `JWT_SECRET` | `>= 32` UTF-8 bytes | Startup fails closed if missing or shorter than 32 bytes. |
| `AUDIT_HMAC_KEY` | `>= 32` UTF-8 bytes | Dedicated key for `audit_events.patient_ref_hmac`. Startup fails closed if set to a placeholder or shorter than 32 bytes; if unset, falls back deterministically to `JWT_SECRET` with a warning. Keep separate from `JWT_SECRET` so JWT rotation does not break audit lookups; when migrating an existing DB that used the `JWT_SECRET` fallback, set `AUDIT_HMAC_KEY` to the prior `JWT_SECRET` value (or re-index `audit_events.patient_ref_hmac`) before rotating `JWT_SECRET`. |
| `CORS_ALLOWED_ORIGINS` | Explicit HTTPS origin(s) | Wildcard `*` is rejected. |
| `WS_ALLOWED_ORIGINS` | Explicit HTTPS/WSS origin(s) | Defaults to `CORS_ALLOWED_ORIGINS` if unset; wildcard `*` rejected. |
| `ALLOW_PUBLIC_REGISTRATION` | `false` (default) or `true` | Disabled by default in production; prefer `backend/scripts/provision_user.py`. |
| `RATE_LIMIT_*` | Positive integers | In-process sliding-window caps for `/api/auth/login` (`5`/acct & `30`/IP per `60s`), `/api/auth/register` (`5`/IP per `60s`), and `/api/telemetry/ingest` (`180`/patient & `600`/IP per `60s`). |
| `DATABASE_PATH` | Writable file path | Uses SQLite `WAL` mode, `busy_timeout=5000ms`, and `foreign_keys=ON`. |
| `ENABLE_ML_INFERENCE_ENGINE` | `false` or `true` | Requires `ml/requirements.txt` and model artifacts under `ml/models/` when `true`. |
| `ENABLE_BEHAVIORAL_RISK_ESCALATION` | `false` or `true` | Requires `ENABLE_ML_INFERENCE_ENGINE=true` for live escalation signals. |

In `production`:
- Authentication (`is_auth_required()`), HTTPS/WSS (`is_https_enforced()`), and in-process rate limiting (`is_rate_limiting_enabled()`) are unconditionally enforced.
- Public self-registration defaults to disabled (`ALLOW_PUBLIC_REGISTRATION=false`).
- Refresh cookies always set `HttpOnly; Secure; SameSite=Lax; Path=/api/auth`.
- Development simulation flags (`ALLOW_UNAUTHENTICATED_DEV`, `ENABLE_DEV_SIMULATION`) are unconditionally ignored (`False`).

## 3. Running Behind TLS Reverse Proxy

Start the backend bound to localhost with a **single worker** and `--proxy-headers` from a TLS-terminating reverse proxy (Nginx / Caddy):

```bash
PYTHONPATH=.
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --proxy-headers --forwarded-allow-ips=127.0.0.1
```

A reference Nginx reverse-proxy template is provided at [`deploy/nginx/mobility-guardian.conf.template`](../deploy/nginx/mobility-guardian.conf.template). Replace `<SERVER_NAME>`, `<SSL_CERT_PATH>`, `<SSL_KEY_PATH>`, and `<FRONTEND_DIST_PATH>` before enabling.

Reverse proxy requirements:
- Terminate TLS (`HTTPS` / `WSS`) and overwrite `X-Forwarded-Proto` (`$scheme`), `X-Real-IP`, `X-Forwarded-For`, and `Host` (matching `TRUSTED_PROXY_IPS=127.0.0.1,::1`).
- Serve `frontend/dist/` statically at `/` with matching security headers (`HSTS`, `CSP`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`) and block dotfiles/internal directories/DB/backup files.
- Proxy `/api/*` and `/ws/*` (with WebSocket `Upgrade` / `Connection: upgrade` headers and long read timeouts) to `http://127.0.0.1:8000`.

### Provisioning Initial Primary Guardian & Devices
Use `backend/scripts/provision_user.py` (or `seed_demo_auth.py` only in dev) to create the primary guardian account, patient user, guardian-patient link, and patient-bound `mgd_...` device credentials.

## 4. Health, Readiness & Failure Modes

- **Liveness (`GET /health`)**: Returns HTTP `200` `{"status": "ok"}` while the ASGI server is responsive.
- **Readiness (`GET /ready`)**: Returns HTTP `200` (`"status": "ready"`) only when SQLite passes `SELECT 1` AND `TelemetrySilenceMonitor` is actively running without persistent scan failures (`consecutive_failures < 3`). Returns HTTP `503` (`"status": "degraded"`) if DB connectivity fails or background silence monitoring has stopped/failed repeatedly. Never exposes PII, tokens, or secrets.

### Distinguishing Failure States
1. **Monitor Failure (`GET /ready` -> HTTP 503)**: Backend silence scanner is down or failing DB scans (`checks.telemetry_monitor.healthy == false`). Investigate server logs immediately; telemetry ingestion continues safely if DB is reachable.
2. **Telemetry Silence (`telemetry_silence` Tier-2 alert)**: Backend & monitor are healthy, but no fresh patient telemetry arrived within `45.0s` of `last_telemetry_received_at`. Persisted across restarts; auto-resolves only on strictly newer fresh telemetry (`<= 45.0s`).
3. **GPS Degradation (`gps_degradation` Tier-2 alert / `INSUFFICIENT_GPS`)**: Device is transmitting, but signal is `DEGRADED_SIGNAL` or accuracy `> 25.0m`. Geofence transitions hold until reliable GPS resumes.
4. **Disconnected Dashboard (`Stream Disconnected`)**: Browser WebSocket interrupted; backend monitoring continues independently and dashboard re-hydrates persisted alerts/history over REST upon reconnect.

## 5. Encrypted Database Backup, Scheduling & Restore Recovery

Because SQLite runs in `WAL` mode, **never** copy `.db` alone without `-wal`/`-shm` while running. Production backups MUST be authenticated-encrypted (`AES-256-GCM`, `MGSQLBK1` envelope) with an externally supplied 256-bit `BACKUP_ENCRYPTION_KEY`. Production mode (`APP_ENV=production`) refuses plaintext backups (`allow_plaintext` is rejected) and fails closed if `BACKUP_ENCRYPTION_KEY` is missing or invalid. Output archives and temp staging snapshots request `0600` POSIX permissions.

```bash
# Export key from restricted secret store (never pass keys on command line)
export BACKUP_ENCRYPTION_KEY="..."
export BACKUP_ENCRYPTION_KEY_ID="k1"

# 1. Create a WAL-consistent, AES-256-GCM encrypted snapshot + integrity verification
PYTHONPATH=backend backend/.venv/bin/python backend/scripts/sqlite_backup.py backup \
  --dest /var/backups/mobility-guardian/app-snapshot.mgbak

# 2. Decrypt and validate restore inside an isolated temporary directory (NEVER touches live DB)
PYTHONPATH=backend backend/.venv/bin/python backend/scripts/sqlite_backup.py verify-restore \
  --backup /var/backups/mobility-guardian/app-snapshot.mgbak
```

### Backup Encryption Key Storage & Rotation
- **Key storage:** Store `BACKUP_ENCRYPTION_KEY` separately from the backup archive directory (e.g., `/etc/mobility-guardian/backup.env` mode `0600` owned by root/service account on Linux, or Windows DPAPI / machine-scoped restricted Credential Manager / Vault). Never commit backup keys to Git or pass keys as CLI flags. Losing the key renders existing encrypted `.mgbak` archives permanently unrecoverable.
- **Zero-downtime rotation:**
  1. Generate a new 32-byte key (`python -c "import secrets; print(secrets.token_hex(32))"`).
  2. Move the retiring key into `BACKUP_ENCRYPTION_PREVIOUS_KEYS="<old_id>:<old_key>"` and set `BACKUP_ENCRYPTION_KEY="<new_key>"`, `BACKUP_ENCRYPTION_KEY_ID="<new_id>"`.
  3. Run a fresh `backup` + `verify-restore` on both the new archive and one historical archive to verify seamless rotation.
  4. Keep `<old_id>:<old_key>` in `BACKUP_ENCRYPTION_PREVIOUS_KEYS` until all backups encrypted under `<old_id>` age past your archive retention window.

### Scheduled Backup Templates (Reference Only — Not Active in This Environment)
> **Operational status:** No scheduled backup job is installed or running in this repository/host environment. Operators must provision and test one of the schedules below on the target deployment host.

#### Linux `systemd` Service & Timer (Recommended)
Create `/etc/systemd/system/mobility-guardian-backup.service`:
```ini
[Unit]
Description=Mobility Guardian Encrypted SQLite Backup & Restore Verification
After=mobility-guardian.service

[Service]
Type=oneshot
User=mobility
Group=mobility
WorkingDirectory=/opt/mobility-guardian
EnvironmentFile=/etc/mobility-guardian/backup.env
Environment=PYTHONPATH=/opt/mobility-guardian/backend
ExecStart=/bin/bash -ec '\
  DEST="/var/backups/mobility-guardian/app-$(date -u +%%Y%%m%%d-%%H%%M%%S).mgbak"; \
  /opt/mobility-guardian/backend/.venv/bin/python backend/scripts/sqlite_backup.py backup --dest "$DEST" && \
  /opt/mobility-guardian/backend/.venv/bin/python backend/scripts/sqlite_backup.py verify-restore --backup "$DEST"'
```
Create `/etc/systemd/system/mobility-guardian-backup.timer`:
```ini
[Unit]
Description=Daily Mobility Guardian Backup & Verify Drill

[Timer]
OnCalendar=*-*-* 02:00:00 UTC
Persistent=true

[Install]
WantedBy=timers.target
```
Enable and verify on target host: `systemctl enable --now mobility-guardian-backup.timer` and `systemctl status mobility-guardian-backup.timer`.

*(Cron alternative for hosts without `systemd` timers)*:
```cron
0 2 * * * . /etc/mobility-guardian/backup.env && PYTHONPATH=/opt/mobility-guardian/backend /opt/mobility-guardian/backend/.venv/bin/python /opt/mobility-guardian/backend/scripts/sqlite_backup.py backup --dest /var/backups/mobility-guardian/latest.mgbak --overwrite && PYTHONPATH=/opt/mobility-guardian/backend /opt/mobility-guardian/backend/.venv/bin/python /opt/mobility-guardian/backend/scripts/sqlite_backup.py verify-restore --backup /var/backups/mobility-guardian/latest.mgbak >> /var/log/mobility-guardian-backup.log 2>&1
```

#### Windows Task Scheduler (PowerShell Reference)
Store secrets outside the repo using a restricted ACL script/secret vault (do not store plaintext keys in Task Scheduler arguments), then run nightly verification:
```powershell
# Example wrapper script C:\ProgramData\MobilityGuardian\run_backup.ps1 (ACL restricted to SYSTEM + service account)
$ErrorActionPreference = "Stop"
$stamp = (Get-Date).ToUniversalTime().ToString("yyyyMMdd-HHmmss")
$dest = "C:\ProgramData\MobilityGuardian\Backups\app-$stamp.mgbak"
$env:PYTHONPATH = "C:\Projects\mobility-guardian\backend"
& "C:\Projects\mobility-guardian\backend\.venv\Scripts\python.exe" "C:\Projects\mobility-guardian\backend\scripts\sqlite_backup.py" backup --dest $dest
if ($LASTEXITCODE -ne 0) { throw "Backup failed with exit code $LASTEXITCODE" }
& "C:\Projects\mobility-guardian\backend\.venv\Scripts\python.exe" "C:\Projects\mobility-guardian\backend\scripts\sqlite_backup.py" verify-restore --backup $dest
if ($LASTEXITCODE -ne 0) { throw "Isolated restore drill failed with exit code $LASTEXITCODE" }
```
Register on target host (`Register-ScheduledTask` running daily at `02:00` under a least-privilege service account).

### Live Cutover Recovery Steps
1. Stop `uvicorn` so no writers or readers hold open file descriptors.
2. Archive the damaged DB + `-wal` / `-shm` files for forensics, then **remove stale `-wal` and `-shm` sidecar files** belonging to the old instance before replacing `app.db`.
3. Decrypt the verified `.mgbak` backup into `DATABASE_PATH` (or run `sqlite_backup.py verify-restore` first, then extract verified SQLite payload out-of-band inside a restricted `0700` staging directory with `0600` permissions on `app.db`).
4. Start `uvicorn` cleanly (`lifespan` validates config, runs idempotent `init_db()` migrations, restarts `TelemetrySilenceMonitor`, and resumes persisted alerts/watermarks/degradation timestamps), and confirm `GET /ready` returns `200`.

### Isolated Restore Drill vs. Production Recovery Guarantee
- An **isolated restore drill** (`verify-restore`) proves a specific encrypted snapshot decrypts cleanly, passes SHA-256 verification, passes `PRAGMA integrity_check`, `PRAGMA foreign_key_check`, required schema/migration checks, WAL startup PRAGMAs, and read queries inside an ephemeral temporary directory.
- It is **not** a production RPO/RTO recovery guarantee on its own: Mobility Guardian runs on a single host with local SQLite and no continuous streaming replication or off-host point-in-time recovery (PITR). Data written between the last completed backup snapshot and a catastrophic host failure can be lost unless off-host encrypted backup replication and periodic full-host recovery drills are operated externally.

## 6. Data Retention & Patient Erasure Lifecycle

- By default (`RETENTION_PURGE_ENABLED=false`), **all automated destructive purging is disabled**. Invalid or non-positive TTL/boolean values fail closed (`RuntimeError`).
- `RETENTION_TELEMETRY_DAYS` (`risk_score_history`, `wearable_readings`) and `RETENTION_ALERTS_DAYS` (terminal non-`PENDING` `alert_records`) are **unset by default**; no clinical retention window is assumed until compliance/clinical stakeholders approve exact day counts. Active `PENDING` alerts are never purged by retention sweeps.
- Expired auth artifacts (`ws_tickets`, `refresh_sessions` with `expires_at <= now` UTC) purge only when `RETENTION_PURGE_ENABLED=true`.
- Inspect retention policy / gaps, execute policy-gated sweeps, or erase a single patient's data cleanly (without disturbing unrelated patients, caregiver accounts, or shared `cell_dismissal_states`) via:

```bash
PYTHONPATH=backend backend/.venv/Scripts/python.exe backend/scripts/data_lifecycle.py retention-status
PYTHONPATH=backend backend/.venv/Scripts/python.exe backend/scripts/data_lifecycle.py erase-patient --patient-id pat_001 --yes
```

Over HTTP, permanent patient erasure (`DELETE /api/consent/{user_id}/data`) is strictly restricted to the **patient themselves** (`role=patient` matching `user_id`) or an explicitly configured administrative credential (`X-Admin-Erasure-Token` matching `>= 32`-byte `ERASURE_ADMIN_TOKEN`). Caregiver consent-management permission (`primary_guardian`) alone is denied (`403`). Consent revocation (`POST /api/consent/record` with `granted=false`) stops monitoring, terminates active companion sessions, and closes WebSockets while preserving historical audit/clinical records until explicit erasure.

## 7. External Monitoring & Alert Notification Boundary

- By default (`EXTERNAL_ALERT_WEBHOOK_URL` unset), external alert/health notification operates in **unconfigured no-op mode**; Mobility Guardian makes no outbound calls and assumes no paging provider.
- **Best-effort vs. Durable Delivery:** Webhook delivery (`mode: webhook_best_effort`) is **best-effort, in-memory asynchronous delivery**—it is **not** a durable persisted outbox. In-process safeguards bound concurrency (`4` concurrent HTTP requests), cap queued notifications (`64` pending tasks; excess dropped cleanly and counted in `dropped_overflow_total`), suppress duplicate notification storms (`30s` dedupe window counted in `suppressed_duplicates_total`), and retry transient transport/`429`/`5xx` errors with bounded exponential backoff (`max 2 retries`) while failing immediately on permanent `4xx` errors. Notifications pending during process termination or overflow are not replayed across restarts; SQLite `alert_records` and `/api/alerts` + WebSocket hydration remain the durable clinical record.
- Operators may configure `EXTERNAL_ALERT_WEBHOOK_URL` (`https://` required in production), optional `EXTERNAL_ALERT_WEBHOOK_TOKEN`, and `EXTERNAL_ALERT_WEBHOOK_TIMEOUT_SEC` (default `3.0s`, max `30s`) to receive metadata-only JSON POST notifications (`event_type`, `alert_id`, `patient_id`, `alert_tier`, `status`, `zone_id`, `grid_cell_id`, `timestamp` — zero coordinates, biometrics, tokens, or URLs). Webhook failures never block telemetry ingestion, safety-alert persistence, WebSocket delivery, or `/ready` status. For paging SLAs, pair external `/ready` probing with an external alert receiver.
