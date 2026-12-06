import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const caregiverDashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)
const alertPanelSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/AlertPanel.jsx'),
  'utf8'
)
const indexCssSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/index.css'),
  'utf8'
)

test('CaregiverDashboard integrates device registry health with stale-request guard and truthful 45s freshness', () => {
  assert.match(caregiverDashSrc, /fetch\(`\/api\/auth\/devices\/\$\{encodeURIComponent\(trimmed\)\}`\)/)
  assert.match(caregiverDashSrc, /deviceRequestUserRef\.current !== trimmed/)
  assert.match(caregiverDashSrc, /primaryDeviceSeenAgeSec != null && primaryDeviceSeenAgeSec <= 45/)
  assert.match(caregiverDashSrc, /data-testid="caregiver-metric-device-health"/)
  assert.match(caregiverDashSrc, /Never seen/)
  assert.match(caregiverDashSrc, /Stale \(/)
})

test('CaregiverDashboard supports SOS triggering, Acknowledge, Escalate, Active/History filters, and rollback on HTTP failure', () => {
  assert.match(caregiverDashSrc, /fetch\('\/api\/alerts\/sos'/)
  assert.match(caregiverDashSrc, /fetch\(`\/api\/alerts\/\$\{alertId\}\/acknowledge`/)
  assert.match(caregiverDashSrc, /fetch\(`\/api\/alerts\/\$\{alertId\}\/escalate`/)
  assert.match(caregiverDashSrc, /canEscalateAlerts = userRole === 'legacy_dev' \|\| canManageConsent/)
  assert.match(caregiverDashSrc, /alert\.zone_id === 'sos_emergency'[\s\S]*Emergency SOS Triggered/)
  assert.match(caregiverDashSrc, /setAlertFilter\('active'\)/)
  assert.match(caregiverDashSrc, /setAlertFilter\('history'\)/)
  // Optimistic rollback guards
  assert.match(caregiverDashSrc, /Unable to acknowledge alert:/)
  assert.match(caregiverDashSrc, /Unable to escalate alert:/)
  // Expanded context metadata
  assert.match(caregiverDashSrc, /alert\.acknowledged_at/)
  assert.match(caregiverDashSrc, /alert\.escalated_at/)
})

test('AlertPanel supports SOS display, Acknowledge/Escalate handlers, filter tabs, and CSS rules exist', () => {
  assert.match(alertPanelSrc, /isSos = alert\.zone_id === 'sos_emergency'/)
  assert.match(alertPanelSrc, /fetch\(`\/api\/alerts\/\$\{alertId\}\/acknowledge`/)
  assert.match(alertPanelSrc, /fetch\(`\/api\/alerts\/\$\{alertId\}\/escalate`/)
  assert.match(alertPanelSrc, /Acknowledge failed/)
  assert.match(alertPanelSrc, /Escalation failed/)
  assert.match(alertPanelSrc, /setStatusFilter\('active'\)/)
  assert.match(alertPanelSrc, /setStatusFilter\('history'\)/)

  assert.match(indexCssSrc, /\.btn-sos-trigger\s*\{/)
  assert.match(indexCssSrc, /\.alert-filter-tab\.active\s*\{/)
  assert.match(indexCssSrc, /\.alert-status-pill\.pill-acknowledged\s*\{/)
  assert.match(indexCssSrc, /\.alert-status-pill\.pill-escalated\s*\{/)
})

test('Batch B2 fixes: escalated_to preservation across polling, unified in-flight locks, 409 sync, and accurate device health states', () => {
  const appSrc = fs.readFileSync(
    path.resolve(__dirname, '../src/App.jsx'),
    'utf8'
  )
  // App.jsx preserves escalated_to across polling updates
  assert.match(appSrc, /persisted\.status === 'ESCALATED' && Array\.isArray\(existing\.escalated_to\)/)

  // CaregiverDashboard unified action guard, 409 conflict sync, escalated priority rank, and geofence status inclusion
  assert.match(caregiverDashSrc, /const isActionBusy = \(alertId\) =>/)
  assert.match(caregiverDashSrc, /if \(res\.status === 409 && fetchAlerts\)/)
  assert.match(caregiverDashSrc, /ESCALATED:\s*0,\s*PENDING:\s*1,\s*ACKNOWLEDGED:\s*2/)
  assert.match(caregiverDashSrc, /\(a\.status === 'PENDING' \|\| a\.status === 'ACKNOWLEDGED' \|\| a\.status === 'ESCALATED'\)/)

  // Device health distinguishes active, revoked, stale, low battery, and unavailable registry states
  assert.match(caregiverDashSrc, /revokedDevices\.length > 0[\s\S]*Registered device revoked/)
  assert.match(caregiverDashSrc, /devicesFetchError[\s\S]*Status Unknown/)
  assert.match(caregiverDashSrc, /batteryPct\}% Charged\$\{isTelemetryStale \? ' \(Stale\)' : ''\}/)
  assert.match(caregiverDashSrc, /deviceHint \? `\$\{deviceHint\} · \$\{powerHint\}` : powerHint/)

  // AlertPanel shares in-flight guard and renders escalated_to targets
  assert.match(alertPanelSrc, /const isActionBusy = \(alertId\) =>/)
  assert.match(alertPanelSrc, /Escalated to: \{alert\.escalated_to\.map/)
})
