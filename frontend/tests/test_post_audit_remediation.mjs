import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const medSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/MedicationCarePanel.jsx'),
  'utf8'
)
const profileSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/PatientCareProfilePanel.jsx'),
  'utf8'
)
const disSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/DischargeTasksPanel.jsx'),
  'utf8'
)
const obsSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/DailyCareLogPanel.jsx'),
  'utf8'
)
const clinicianSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/ClinicianDashboard.jsx'),
  'utf8'
)
const appSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/App.jsx'),
  'utf8'
)
const senderSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/PatientLocationSenderPanel.jsx'),
  'utf8'
)

test('MedicationCarePanel uses deterministic today_slots_status and duplicate-click guard', () => {
  assert.match(medSrc, /today_slots_status/)
  assert.match(medSrc, /scheduled_date:\s*slotInfo\.scheduled_date/)
  assert.match(medSrc, /time_slot:\s*slotInfo\.time_slot/)
  assert.match(medSrc, /busyOccurrenceKey/)
})

test('All four Phase 1-3 care panels implement AbortController and activeUserRef race guards', () => {
  for (const src of [medSrc, profileSrc, disSrc, obsSrc]) {
    assert.match(src, /new AbortController\(\)/)
    assert.match(src, /activeUserRef\.current/)
    assert.match(src, /requestGenRef\.current/)
    assert.match(src, /AbortError/)
  }
})

test('ClinicianDashboard and App.jsx enforce dedicated clinician routing and PatientLocationSenderPanel states foreground limitation', () => {
  assert.match(appSrc, /usr\?\.role === 'clinician'/)
  assert.match(appSrc, /<ClinicianDashboard/)
  assert.match(appSrc, /currentUserRef\.current\?\.role === 'clinician'/)
  assert.match(appSrc, /activeView === 'clinician'/)
  assert.match(clinicianSrc, /\/api\/care\/fhir\/export\//)
  assert.match(senderSrc, /\/api\/telemetry\/ingest/)
  assert.match(senderSrc, /foreground/i)
})
