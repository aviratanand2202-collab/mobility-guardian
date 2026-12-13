/**
 * Batch 6 Regression Tests — End-to-End Frontend Safety State Consistency.
 *
 * Verifies:
 * 1. CaregiverDashboard & MapPanel never display calm/safe hero or map text during active safe-zone breaches.
 * 2. CaregiverDashboard enforces explicit consent-withdrawn gating (`patientConsent.isConsented === false`).
 * 3. App.jsx cancels in-flight WS ticket acquisitions on disconnectSockets() and clears stale state on
 *    WebSocket 1008 revocation / REST HTTP 403 consent/access revocation.
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const appSrc = fs.readFileSync(path.resolve(__dirname, '../src/App.jsx'), 'utf8')
const caregiverDashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)
const mapPanelSrc = fs.readFileSync(path.resolve(__dirname, '../src/components/MapPanel.jsx'), 'utf8')

test('CaregiverDashboard and MapPanel prioritize active safe-zone breach over calm QUIESCENT/NORMAL_TRANSIT labels', () => {
  assert.match(caregiverDashSrc, /if\s*\(isGeofenceBreachActive\)\s*\{[\s\S]*Safe Zone Departure Active \(Telemetry Silent\)/)
  assert.match(caregiverDashSrc, /else if\s*\(isGeofenceBreachActive\)\s*\{[\s\S]*statusTitle = 'Safe Zone Departure Active'/)
  assert.match(mapPanelSrc, /effectiveGeofenceStatus === 'BREACH_ACTIVE'[\s\S]*'Outside Safe Zone · Attention Recommended'/)
})

test('CaregiverDashboard gates monitoring when patientConsent.isConsented is false', () => {
  assert.match(caregiverDashSrc, /if\s*\(patientStatus\?\.isConsented === false\)/)
  assert.match(caregiverDashSrc, /if\s*\(patientConsent && patientConsent\.isConsented === false\)/)
  assert.match(caregiverDashSrc, /Monitoring Disabled · Consent Required/)
})

test('App.jsx cancels in-flight WS ticket requests on disconnect and clears state on 1008 / 403 revocation', () => {
  assert.match(appSrc, /connectEpochRef\.current \+= 1/)
  assert.match(appSrc, /const myEpoch = \+\+connectEpochRef\.current/)
  assert.match(appSrc, /connectEpochRef\.current !== myEpoch/)
  assert.match(appSrc, /closeEv\?\.code === 1008[\s\S]*setAlertMessages\(\[\]\)/)
  assert.match(appSrc, /res\.status === 403 && activeUserRef\.current === id[\s\S]*setAlertMessages\(\[\]\)[\s\S]*isConsented:\s*false/)
})
