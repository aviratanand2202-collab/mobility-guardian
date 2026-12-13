import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const profileSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/PatientCareProfilePanel.jsx'),
  'utf8'
)
const deviceSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/DeviceManagementPanel.jsx'),
  'utf8'
)
const caregiverDashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)

test('PatientCareProfilePanel wires care profile & append-only clinical provenance endpoints', () => {
  assert.match(profileSrc, /\/api\/care\/profile\//)
  assert.match(profileSrc, /\/api\/care\/clinical\//)
  assert.match(profileSrc, /TRANSCRIBED_FROM_CLINICIAN_DOCUMENT/)
  assert.match(profileSrc, /CAREGIVER_REPORTED/)
  assert.match(profileSrc, /supersedes_record_id/)
  // Non-clinician roles must not be offered CLINICIAN_CONFIRMED
  assert.match(profileSrc, /userRole === 'clinician' &&[\s\S]*CLINICIAN_CONFIRMED/)
})

test('DeviceManagementPanel supports one-time device token reveal and revocation', () => {
  assert.match(deviceSrc, /fetch\('\/api\/auth\/devices'/)
  assert.match(deviceSrc, /\/api\/auth\/devices\/\$\{encodeURIComponent\(deviceId\)\}\/revoke/)
  assert.match(deviceSrc, /setIssuedToken\(null\)/)
  assert.match(deviceSrc, /cannot be viewed again/i)
})

test('CaregiverDashboard integrates Care Profile, Device Management, Alert Resolve, and Consent Revocation', () => {
  assert.match(caregiverDashSrc, /<PatientCareProfilePanel/)
  assert.match(caregiverDashSrc, /<DeviceManagementPanel/)
  assert.match(caregiverDashSrc, /\/api\/alerts\/\$\{encodeURIComponent\(alertId\)\}\/resolve/)
  assert.match(caregiverDashSrc, /fetch\('\/api\/consent\/revoke'/)
  assert.match(caregiverDashSrc, /care-alert-responder-strip/)
})
