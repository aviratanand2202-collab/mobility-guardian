/**
 * Batch 4M — Frontend Security, Dual-Consent & XSS Regression Tests.
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const appSrc = fs.readFileSync(path.resolve(__dirname, '../src/App.jsx'), 'utf8')
const caregiverSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)
const mapPanelSrc = fs.readFileSync(path.resolve(__dirname, '../src/components/MapPanel.jsx'), 'utf8')
const companionPanelSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/companion/TrustedCompanionPanel.jsx'),
  'utf8'
)
const invitePortalSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/companion/CompanionInvitePortal.jsx'),
  'utf8'
)

test('App.jsx and CaregiverDashboard enforce full dual-consent parity (end_user_consent_applicable)', () => {
  assert.match(
    appSrc,
    /consentData\.end_user_consent_applicable\s*\?\s*Boolean\(consentData\.end_user_consent\?\.granted\)\s*:\s*true/,
    'App.jsx must require end_user_consent.granted when end_user_consent_applicable is true'
  )
  assert.match(
    caregiverSrc,
    /data\.end_user_consent_applicable\s*\?\s*Boolean\(data\.end_user_consent\?\.granted\)\s*:\s*true/,
    'CaregiverDashboard fetchPatientConsent must check end_user_consent when applicable'
  )
  assert.match(
    caregiverSrc,
    /record\?\.end_user_consent_applicable\s*\?\s*Boolean\(record\?\.end_user_consent\?\.granted\)\s*:\s*true/,
    'CaregiverDashboard handleConsentRecorded must evaluate dual consent accurately'
  )
})

test('Frontend encodes user-controlled identifiers in WebSocket and Companion URLs', () => {
  assert.match(
    appSrc,
    /\/ws\/risk\/\$\{encodeURIComponent\(trimmedUser\)\}/,
    'Risk WebSocket URL must URI-encode trimmedUser'
  )
  assert.match(
    appSrc,
    /\/ws\/alerts\/\$\{encodeURIComponent\(trimmedUser\)\}/,
    'Alerts WebSocket URL must URI-encode trimmedUser'
  )
  assert.match(
    companionPanelSrc,
    /\/api\/companion\/sessions\/\$\{encodeURIComponent\(activeSession\.session_id\)\}\//,
    'TrustedCompanionPanel must URI-encode activeSession.session_id'
  )
  assert.match(
    invitePortalSrc,
    /\/api\/companion\/sessions\/\$\{encodeURIComponent\(sessionId\)\}\/location/,
    'CompanionInvitePortal must URI-encode sessionId in location updates'
  )
  assert.match(
    invitePortalSrc,
    /\/api\/companion\/sessions\/\$\{encodeURIComponent\(inviteData\.session_id\)\}\/stop-sharing/,
    'CompanionInvitePortal must URI-encode session_id in stop-sharing'
  )
})

test('MapPanel escapes dynamic identifiers before Leaflet divIcon HTML interpolation', () => {
  assert.match(
    mapPanelSrc,
    /function escapeHtml\(raw\)/,
    'MapPanel must define escapeHtml utility'
  )
  assert.match(
    mapPanelSrc,
    /const safePatientId = escapeHtml\(patientId\)/,
    'createMultiPatientMarkerIcon must HTML-escape patientId before interpolating into divIcon html'
  )
  assert.match(
    mapPanelSrc,
    /\$\{safePatientId\}/,
    'createMultiPatientMarkerIcon must render escaped patientId'
  )
})
