/**
 * Batch 7 Regression Tests — Caregiver Experience, Alert Hierarchy, Map Parity & Responsive UX.
 */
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
const mapPanelSrc = fs.readFileSync(path.resolve(__dirname, '../src/components/MapPanel.jsx'), 'utf8')
const indexCssSrc = fs.readFileSync(path.resolve(__dirname, '../src/index.css'), 'utf8')

test('CaregiverDashboard renders plain-language status description, dynamic safety icon, and role-safe Technical button', () => {
  assert.match(caregiverDashSrc, /<p className="hero-status-description">\{statusDescription\}<\/p>/)
  assert.match(caregiverDashSrc, /<div className="metric-icon-disc metric-disc-shield">\{statusIcon\}<\/div>/)
  assert.match(caregiverDashSrc, /typeof onSwitchToTechnical === 'function' && \(/)
  assert.match(caregiverDashSrc, /hasHistoricalOnly[\s\S]*isGeofenceBreachActive[\s\S]*Safe Zone Departure Active \(Historical Fix\)/)
})

test('CaregiverDashboard alert cards prioritize PENDING items with clear titles, group_separation copy, and resolved visual distinction', () => {
  assert.match(caregiverDashSrc, /id="caregiver-alerts-section"/)
  assert.match(caregiverDashSrc, /\[\.\.\.pendingAlerts,\s*\.\.\.alertMessages\.filter\(\(a\) => a\.status !== 'PENDING'\)\]/)
  assert.match(caregiverDashSrc, /caregiver-alert-title/)
  assert.match(caregiverDashSrc, /alert\.zone_id === 'group_separation'[\s\S]*Companion \/ group separation detected/)
  assert.match(caregiverDashSrc, /!isActionable \? 'alert-card-resolved' : ''/)
  assert.match(caregiverDashSrc, /\{isPending && \(\s*<div className="alert-action-prompt">/)
})

test('MapPanel keeps status badge, header, corner badge, and legend aligned on consent disabled, offline, unverified, and breach states', () => {
  assert.match(mapPanelSrc, /const caregiverStatusText = patientStatus\?\.isConsented === false[\s\S]*'Consent Required · Tracking Paused'[\s\S]*isOffline[\s\S]*'Monitoring Disconnected · Last Known'/)
  assert.match(mapPanelSrc, /effectiveGeofenceStatus === 'BREACH_ACTIVE'[\s\S]*'Outside Safe Zone \(Live GPS\)'/)
  assert.match(mapPanelSrc, /isLocationUnverified \? 'Unverified GPS' : isLive \? 'Live GPS' : isTelemetryStale \? 'Stale Last Known' : 'Last Known'/)
})

test('Responsive CSS surfaces alerts above secondary panels on mobile and avoids map corner badge clipping', () => {
  assert.match(indexCssSrc, /@media\s*\(max-width:\s*1024px\)[\s\S]*?\.caregiver-alerts-card\s*\{\s*order:\s*-1;/)
  assert.match(indexCssSrc, /max-width:\s*calc\(100% - 168px\)/)
})
