/**
 * Batch 5A Regression Tests — GPS Degradation, Location Reliability & Continuity UI.
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  GPS_MAX_HORIZONTAL_ACCURACY_M,
  resolveLocationReliability,
} from '../src/components/mlEvaluationStatus.js'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const appSrc = fs.readFileSync(path.resolve(__dirname, '../src/App.jsx'), 'utf8')
const caregiverDashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)
const mapPanelSrc = fs.readFileSync(path.resolve(__dirname, '../src/components/MapPanel.jsx'), 'utf8')
const alertPanelSrc = fs.readFileSync(path.resolve(__dirname, '../src/components/AlertPanel.jsx'), 'utf8')

test('resolveLocationReliability aligns with 25m geofence limit and DEGRADED_SIGNAL states', () => {
  assert.equal(GPS_MAX_HORIZONTAL_ACCURACY_M, 25)

  assert.deepEqual(
    resolveLocationReliability({
      signal_state: 'VALID',
      sensor_metrics: { horizontal_accuracy_m: 8.0 },
      geofence_status: 'NORMAL',
    }),
    {
      gpsAccuracy: 8,
      isSignalDegraded: false,
      isAccuracyDegraded: false,
      isLocationUnreliable: false,
      geofenceStatus: 'NORMAL',
    }
  )

  const pdrCase = resolveLocationReliability({
    signal_state: 'DEGRADED_SIGNAL',
    pdr_tier: 'INDOOR_PACING',
    sensor_metrics: { horizontal_accuracy_m: 12.0 },
    geofence_status: 'INSUFFICIENT_GPS',
  })
  assert.equal(pdrCase.isSignalDegraded, true)
  assert.equal(pdrCase.isLocationUnreliable, true)

  const coarseCase = resolveLocationReliability({
    signal_state: 'VALID',
    sensor_metrics: { horizontal_accuracy_m: 42.0 },
    geofence_status: 'INSUFFICIENT_GPS',
  })
  assert.equal(coarseCase.isSignalDegraded, false)
  assert.equal(coarseCase.isAccuracyDegraded, true)
  assert.equal(coarseCase.isLocationUnreliable, true)
})

test('CaregiverDashboard refuses calm STABLE labels when GPS is degraded or inaccurate', () => {
  assert.match(caregiverDashSrc, /if\s*\(isLocationUnreliable\)/)
  assert.match(caregiverDashSrc, /GPS Signal Degraded \(Indoor \/ PDR Fallback\)/)
  assert.match(caregiverDashSrc, /Location Unverified \(Low GPS Accuracy\)/)
  assert.match(caregiverDashSrc, /LOCATION UNVERIFIED/)
  assert.match(caregiverDashSrc, /alert\.zone_id === 'gps_degradation'/)
  assert.match(caregiverDashSrc, /Auto-Resolved \(Clear GPS Restored\)/)
  assert.match(caregiverDashSrc, /Last Known: Stationary \(Telemetry Silent\)/)
  assert.match(caregiverDashSrc, /LOCATION UNVERIFIED · TELEMETRY SILENT/)
  assert.match(caregiverDashSrc, /alert\.zone_id === 'telemetry_silence'/)
  assert.match(caregiverDashSrc, /Auto-Resolved \(Live Telemetry Resumed\)/)
})

test('MapPanel renders GPS uncertainty circle and avoids claiming All Looks Well on unverified GPS', () => {
  assert.match(mapPanelSrc, /isLocationUnverified/)
  assert.match(mapPanelSrc, /GPS Degraded · Location Unverified/)
  assert.match(mapPanelSrc, /Telemetry Silent · Location Stale/)
  assert.match(mapPanelSrc, /activePosition && isLocationUnverified && \(\s*<Circle/)
  assert.match(mapPanelSrc, /const caregiverStatusText =[\s\S]*?isLocationUnverified[\s\S]*?GPS Degraded · Location Unverified/)
})

test('App.jsx and AlertPanel.jsx propagate GPS reliability fields and blind-spot recovery labels', () => {
  assert.match(appSrc, /signalState:\s*payload\.signal_state\s*\|\|\s*null/)
  assert.match(appSrc, /geofenceStatus:\s*payload\.geofence_status\s*\|\|\s*null/)
  assert.match(alertPanelSrc, /alert\.zone_id === 'gps_degradation'/)
  assert.match(alertPanelSrc, /Prolonged GPS Signal Loss \/ Blind Spot/)
  assert.match(alertPanelSrc, /Auto-Resolved \(Clear GPS Restored\)/)
  assert.match(alertPanelSrc, /alert\.zone_id === 'telemetry_silence'/)
  assert.match(alertPanelSrc, /Telemetry Signal Lost \(Monitoring Interrupted\)/)
  assert.match(alertPanelSrc, /Auto-Resolved \(Live Telemetry Resumed\)/)
})
