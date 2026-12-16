/**
 * Verification of Real Dataset-Backed Patient Tracking in Technical Inspector.
 *
 * Requirements Verified:
 * 1. TechnicalDashboard includes patient selection controls for test_user_000, test_user_2, test_user_3.
 * 2. App.jsx synchronizes location history on userId change and passes trailMetadata to TechnicalDashboard.
 * 3. App.jsx fetchHistory loads actual user telemetry and clears previous state when switching users or when no data exists.
 * 4. MapPanel renders "No recorded location data for this patient" when a patient has no coordinates in Normal Monitoring.
 * 5. MapPanel plots recorded trajectory points (CircleMarkers) and timestamps for all recorded waypoints.
 * 6. MapPanel renders Walking Trail Timeline with real waypoints, timestamps, and coordinates in Technical Inspector.
 * 7. Group Demo remains completely separated and never populates the real monitoring map.
 * 8. Live backend API verification against the actual database for test_user_000, test_user_2, and test_user_3.
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import net from 'node:net'
import os from 'node:os'
import path from 'node:path'
import { spawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)
const repoRoot = path.resolve(__dirname, '../..')

const appPath = path.resolve(__dirname, '../src/App.jsx')
const appCode = fs.readFileSync(appPath, 'utf8')

const technicalDashboardPath = path.resolve(__dirname, '../src/components/technical/TechnicalDashboard.jsx')
const technicalDashboardCode = fs.readFileSync(technicalDashboardPath, 'utf8')

const mapPanelPath = path.resolve(__dirname, '../src/components/MapPanel.jsx')
const mapPanelCode = fs.readFileSync(mapPanelPath, 'utf8')

function resolvePythonExecutable() {
  const candidates = [
    path.join(repoRoot, 'backend', '.venv', 'Scripts', 'python.exe'),
    path.join(repoRoot, 'backend', '.venv', 'bin', 'python'),
    path.join(repoRoot, 'backend', 'venv', 'Scripts', 'python.exe'),
    path.join(repoRoot, 'backend', 'venv', 'bin', 'python'),
    'python',
  ]
  for (const c of candidates) {
    if (c === 'python' || fs.existsSync(c)) return c
  }
  return 'python'
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer()
    srv.unref()
    srv.on('error', reject)
    srv.listen(0, '127.0.0.1', () => {
      const { port } = srv.address()
      srv.close((err) => (err ? reject(err) : resolve(port)))
    })
  })
}

let liveApiBase = null
let serverProc = null
let tempFixtureDir = null
let hasGeolifeDataset = false
let geolifeSkipReason = ''

test.before(async () => {
  tempFixtureDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mg-real-tracking-'))
  const dbPath = path.join(tempFixtureDir, 'fixture.db')
  const statusPath = path.join(tempFixtureDir, 'geolife_status.json')
  const port = await getFreePort()
  const pyExe = resolvePythonExecutable()

  const bootstrapScript = `
import asyncio, json, os, sqlite3, sys
from datetime import datetime, timezone
from pathlib import Path
import uvicorn

repo_root = Path(os.environ["MG_REPO_ROOT"])
for p in (str(repo_root), str(repo_root / "backend")):
    if p not in sys.path:
        sys.path.insert(0, p)

from app.db import async_session, ConsentRecordRow, RiskScoreHistoryRow, init_db
from app.main import app

def load_geolife_sample(plt_path, limit=30):
    pts = []
    with open(plt_path, "r", encoding="utf-8") as f:
        lines = f.readlines()[6:]
    for line in lines:
        parts = [x.strip() for x in line.strip().split(",")]
        if len(parts) < 7:
            continue
        pts.append((float(parts[0]), float(parts[1]), float(parts[3]) * 0.3048, f"{parts[5]}T{parts[6]}+00:00"))
        if len(pts) >= limit:
            break
    return pts

async def seed_fixture():
    await init_db()
    app_db = repo_root / "backend" / "app" / "data" / "app.db"
    rows_by_user = {}
    if app_db.is_file():
        ro = sqlite3.connect(f"file:{app_db.as_posix()}?mode=ro", uri=True)
        try:
            for uid in ("test_user_000", "test_user_2"):
                fetched = ro.execute(
                    "SELECT timestamp, risk_tier, risk_score, polling_tier, grid_cell_id, raw_output_json "
                    "FROM risk_score_history WHERE user_id=? ORDER BY id ASC LIMIT 30",
                    (uid,),
                ).fetchall()
                if len(fetched) == 30:
                    rows_by_user[uid] = fetched
        finally:
            ro.close()

    fallback_plts = {
        "test_user_000": repo_root / "ml" / "data" / "raw" / "geolife" / "000" / "Trajectory" / "20081023025304.plt",
        "test_user_2": repo_root / "ml" / "data" / "raw" / "geolife" / "002" / "Trajectory" / "20081023124523.plt",
    }
    now = datetime.now(timezone.utc)
    geolife_ready = True
    missing_sources = []
    async with async_session() as session:
        for uid in ("test_user_000", "test_user_2", "test_user_3"):
            session.add(ConsentRecordRow(
                user_id=uid,
                guardian_granted=True,
                guardian_granted_at=now,
                guardian_id="fixture_guardian",
                end_user_consent_applicable=False,
                data_retention_ack=True,
            ))
        for uid in ("test_user_000", "test_user_2"):
            if uid in rows_by_user:
                for ts_str, tier, score, ptier, cell, raw_json in rows_by_user[uid]:
                    ts_dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
                    if ts_dt.tzinfo is None:
                        ts_dt = ts_dt.replace(tzinfo=timezone.utc)
                    session.add(RiskScoreHistoryRow(
                        user_id=uid,
                        timestamp=ts_dt,
                        risk_tier=tier,
                        risk_score=float(score),
                        polling_tier=int(ptier),
                        grid_cell_id=cell,
                        raw_output_json=raw_json,
                    ))
            elif fallback_plts[uid].is_file():
                for lat, lng, alt, ts_iso in load_geolife_sample(fallback_plts[uid], 30):
                    ts_dt = datetime.fromisoformat(ts_iso)
                    payload = {"user_id": uid, "timestamp": ts_iso, "risk_tier": "QUIESCENT", "risk_score": 12.0, "polling_tier": 0, "location": {"lat": lat, "lng": lng, "altitude_m": alt}}
                    session.add(RiskScoreHistoryRow(user_id=uid, timestamp=ts_dt, risk_tier="QUIESCENT", risk_score=12.0, polling_tier=0, raw_output_json=json.dumps(payload)))
            else:
                geolife_ready = False
                missing_sources.append(str(fallback_plts[uid]))
        await session.commit()
    with open(os.environ["MG_GEOLIFE_STATUS_PATH"], "w", encoding="utf-8") as sf:
        json.dump({"geolife_ready": geolife_ready, "missing": missing_sources}, sf)

asyncio.run(seed_fixture())
uvicorn.run(app, host="127.0.0.1", port=int(os.environ["MG_TEST_PORT"]), log_level="warning")
`
  const scriptPath = path.join(tempFixtureDir, 'serve_fixture.py')
  fs.writeFileSync(scriptPath, bootstrapScript, 'utf8')

  serverProc = spawn(pyExe, [scriptPath], {
    cwd: repoRoot,
    env: {
      ...process.env,
      APP_ENV: 'development',
      ALLOW_UNAUTHENTICATED_DEV: 'true',
      DATABASE_PATH: dbPath,
      MG_REPO_ROOT: repoRoot,
      MG_TEST_PORT: String(port),
      MG_GEOLIFE_STATUS_PATH: statusPath,
      PYTHONPATH: `${repoRoot}${path.delimiter}${path.join(repoRoot, 'backend')}`,
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  })

  liveApiBase = `http://127.0.0.1:${port}`
  const deadline = Date.now() + 45000
  let ready = false
  let lastStderr = ''
  serverProc.stderr.on('data', (chunk) => {
    lastStderr += chunk.toString()
  })
  while (Date.now() < deadline) {
    if (serverProc.exitCode !== null) {
      throw new Error(`Fixture server exited early (${serverProc.exitCode}): ${lastStderr}`)
    }
    try {
      const r = await fetch(`${liveApiBase}/health`)
      if (r.ok) {
        ready = true
        break
      }
    } catch {
      // retry until timeout
    }
    await new Promise((r) => setTimeout(r, 200))
  }
  if (!ready) {
    if (serverProc && serverProc.exitCode === null) serverProc.kill('SIGKILL')
    if (tempFixtureDir && fs.existsSync(tempFixtureDir)) fs.rmSync(tempFixtureDir, { recursive: true, force: true })
    throw new Error(`Timed out waiting for isolated fixture server at ${liveApiBase}: ${lastStderr}`)
  }
  if (fs.existsSync(statusPath)) {
    const status = JSON.parse(fs.readFileSync(statusPath, 'utf8'))
    hasGeolifeDataset = Boolean(status.geolife_ready)
    if (!hasGeolifeDataset) {
      geolifeSkipReason = `Missing optional external GeoLife dataset (${(status.missing || []).join(', ')}) and no pre-seeded rows in app.db`
    }
  }
})

test.after(async () => {
  if (serverProc && serverProc.exitCode === null) {
    serverProc.kill('SIGTERM')
    await new Promise((r) => setTimeout(r, 300))
    if (serverProc.exitCode === null) serverProc.kill('SIGKILL')
  }
  if (tempFixtureDir && fs.existsSync(tempFixtureDir)) {
    fs.rmSync(tempFixtureDir, { recursive: true, force: true })
  }
})

test('1. TechnicalDashboard provides flexible patient selection for any ID without fixed restriction', () => {
  assert.equal(
    /patient-quick-select/.test(technicalDashboardCode),
    false,
    'Fixed patient-quick-select buttons restriction must be removed'
  )
  assert.match(
    technicalDashboardCode,
    /id="user-id-input"/,
    'Must include editable user-id-input field'
  )
  assert.match(
    technicalDashboardCode,
    /handleFormSubmit/,
    'Must handle form submit for any entered patient ID'
  )
  assert.match(
    technicalDashboardCode,
    /<MapPanel[\s\S]*?trailMetadata=\{trailMetadata\}/,
    'TechnicalDashboard must pass trailMetadata prop to MapPanel'
  )
})

test('2. App.jsx synchronizes persisted location history when userId changes', () => {
  assert.match(
    appCode,
    /useEffect\(\(\) => \{[\s\S]*?fetchHistory\(userId\.trim\(\)\)[\s\S]*?\}, \[userId\]\)/,
    'App.jsx must have useEffect to fetch history whenever userId changes'
  )
  assert.match(
    appCode,
    /<TechnicalDashboard[\s\S]*?trailMetadata=\{trailMetadata\}/,
    'App.jsx must pass trailMetadata to TechnicalDashboard'
  )
})

test('3. App.jsx fetchHistory cleanly resets location state when switching to patient with no data', () => {
  assert.match(
    appCode,
    /setCurrentLocation\(null\)[\s\S]*?setLocationHistory\(\[\]\)[\s\S]*?setTrailMetadata\(\[\]\)/,
    'fetchHistory must reset location state to null/empty when no coordinates exist'
  )
  assert.match(
    appCode,
    /setLocationHistory\(seededCoords\.slice\(-30\)\)/,
    'Must populate locationHistory with actual recorded coordinates'
  )
  assert.match(
    appCode,
    /setTrailMetadata\(seededMeta\.slice\(-30\)\)/,
    'Must populate trailMetadata with actual recorded timestamps and metrics'
  )
})

test('4. MapPanel renders "No recorded location data for this patient" when patient has no records', () => {
  assert.match(
    mapPanelCode,
    /No recorded location data for this patient/,
    'MapPanel must display exact text: "No recorded location data for this patient"'
  )
  assert.match(
    mapPanelCode,
    /!isMultiPatientView && !activePosition/,
    'Must trigger no-data state when activePosition is missing'
  )
})

test('5. MapPanel plots recorded trajectory CircleMarkers and tooltips with timestamps', () => {
  assert.match(
    mapPanelCode,
    /locationHistory\.map\(\(coords,\s*idx\) => \{[\s\S]*?<CircleMarker/,
    'MapPanel must map over locationHistory to render CircleMarker for each recorded point'
  )
  assert.match(
    mapPanelCode,
    /formatTimestamp\(meta\.timestamp\)/,
    'CircleMarker tooltip must display recorded timestamp'
  )
})

test('6. Walking Trail Timeline renders real recorded waypoints in Technical Inspector', () => {
  assert.match(
    mapPanelCode,
    /\(isCaregiverMode \|\| locationHistory\.length > 0\) &&/,
    'Walking Trail Timeline must be available in Technical Inspector when history exists'
  )
  assert.match(
    mapPanelCode,
    /Chronological breadcrumbs \(\{locationHistory\.length\} recorded waypoints\)/,
    'Timeline must report exact count of recorded waypoints'
  )
})

test('7. Group Demo simulation is completely removed and replaced with real Multi-Patient Tracking', () => {
  assert.equal(
    /DEMO_ROUTES/.test(mapPanelCode),
    false,
    'DEMO_ROUTES must be removed from MapPanel'
  )
  assert.equal(
    /SIMULATED DEMO — NOT LIVE GPS/.test(mapPanelCode),
    false,
    'Fake demo banner must be removed'
  )
  assert.match(
    mapPanelCode,
    /isMultiPatientView/,
    'Must support real Multi-Patient Tracking view'
  )
})

test('8. Real Backend API returns distinct coordinates for test_user_000 and test_user_2, and no-data for test_user_3', async (t) => {
  if (!hasGeolifeDataset) {
    t.skip(geolifeSkipReason || 'Missing optional external GeoLife dataset')
    return
  }
  const res0 = await fetch(`${liveApiBase}/api/risk-history/test_user_000?limit=100`)
  assert.equal(res0.status, 200, 'test_user_000 history endpoint must return 200')
  const data0 = await res0.json()
  assert.equal(data0.length, 30, 'test_user_000 must have 30 recorded trajectory points')
  assert.ok(data0[0].location.lat > 39.0 && data0[0].location.lat < 41.0, 'test_user_000 coordinates must be Beijing dataset')

  const res2 = await fetch(`${liveApiBase}/api/risk-history/test_user_2?limit=100`)
  assert.equal(res2.status, 200, 'test_user_2 history endpoint must return 200')
  const data2 = await res2.json()
  assert.equal(data2.length, 30, 'test_user_2 must have 30 recorded trajectory points')
  assert.ok(data2[0].location.lat > 39.0 && data2[0].location.lat < 41.0, 'test_user_2 coordinates must be Beijing dataset')
  // Distinct coordinates check
  assert.notEqual(
    data0[0].location.lat,
    data2[0].location.lat,
    'test_user_000 and test_user_2 must have distinct coordinates'
  )

  const res3 = await fetch(`${liveApiBase}/api/risk-history/test_user_3?limit=100`)
  assert.equal(res3.status, 200, 'test_user_3 history endpoint must return 200')
  const data3 = await res3.json()
  assert.equal(data3.length, 0, 'test_user_3 must have 0 records (the no-data case)')
})

test('9. TechnicalDashboard supports arbitrary entered patient IDs and Enter key submission', () => {
  assert.match(
    technicalDashboardCode,
    /id="user-id-input"/,
    'Must have user-id-input field'
  )
  assert.match(
    technicalDashboardCode,
    /onKeyDown=\{[\s\S]*?e\.key === 'Enter'[\s\S]*?handleFormSubmit/,
    'Enter key must trigger patient submission'
  )
  assert.match(
    technicalDashboardCode,
    /handleFormSubmit/,
    'Form submit must validate and submit patient ID'
  )
})

test('10. App.jsx immediately clears previous patient location state and prevents stale async responses', () => {
  assert.match(
    appCode,
    /activeFetchIdRef\.current/,
    'App.jsx must track active fetch request ID to prevent race conditions'
  )
  assert.match(
    appCode,
    /if\s*\(\s*fetchId\s*!==\s*activeFetchIdRef\.current\s*\)\s*return/,
    'App.jsx must discard stale responses if another patient was selected in flight'
  )
  assert.match(
    appCode,
    /setRiskMessages\(\[\]\)[\s\S]*?setAlertMessages\(\[\]\)/,
    'App.jsx must reset stream messages on patient switch'
  )
})

test('11. System distinguishes unknown patient ID from existing patient with zero recorded points', async () => {
  assert.match(
    mapPanelCode,
    /patientStatus && !patientStatus\.exists/,
    'MapPanel must distinguish unknown patient ID from existing registered patient'
  )
  assert.match(
    technicalDashboardCode,
    /patientStatus\.exists[\s\S]*?Verified Patient[\s\S]*?Unknown Patient/,
    'TechnicalDashboard must show visual registry badge distinguishing verified vs unknown patient'
  )
  // Verify live consent API distinction against isolated fixture server
  const resReg = await fetch(`${liveApiBase}/api/consent/test_user_3`)
  assert.equal(resReg.status, 200)
  const dataReg = await resReg.json()
  assert.equal(dataReg.status === 'not_found', false, 'test_user_3 must exist in consent registry')

  const resUnk = await fetch(`${liveApiBase}/api/consent/unregistered_unknown_id_999`)
  assert.equal(resUnk.status, 200)
  const dataUnk = await resUnk.json()
  assert.equal(dataUnk.status, 'not_found', 'Arbitrary unknown ID must return not_found status')
})

test('12. MapPanel, timeline, and risk history table consistently bind to the same selected patient ID', () => {
  assert.match(
    technicalDashboardCode,
    /Historical Risk Records \(REST: GET \/api\/risk-history\/\{userId\}\?limit=100\)/,
    'Historical risk records must reference selected userId'
  )
  assert.match(
    technicalDashboardCode,
    /<MapPanel[\s\S]*?userId=\{userId\}[\s\S]*?patientStatus=\{patientStatus\}/,
    'MapPanel must receive both userId and patientStatus props'
  )
})
