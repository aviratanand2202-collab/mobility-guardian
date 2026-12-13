/**
 * Batch 5 Regression Tests — Frontend Safe-Zone Sync, Multi-Zone Map & Alert Parity.
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const appSrc = fs.readFileSync(path.resolve(__dirname, '../src/App.jsx'), 'utf8')
const mapPanelSrc = fs.readFileSync(path.resolve(__dirname, '../src/components/MapPanel.jsx'), 'utf8')
const caregiverDashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)

test('App.jsx keeps safeZones synchronized during polling, zone alerts, and auth/consent clear', () => {
  assert.match(
    appSrc,
    /refreshSafeZones\(userId\)/,
    'App.jsx polling loop must refresh safeZones periodically'
  )
  assert.match(
    appSrc,
    /payload\.zone_id\.startsWith\('zone_'\)[\s\S]*refreshSafeZones\(trimmedUser\)/,
    'App.jsx must refresh safeZones when a zone_* alert arrives over WebSocket'
  )
  assert.match(
    appSrc,
    /res\.status === 403 \|\| res\.status === 404[\s\S]*setSafeZones\(\[\]\)/,
    'App.jsx must clear safeZones when patient access/consent is missing or revoked'
  )
})

test('MapPanel.jsx renders valid DB safe zones without duplicate companion fallback circles', () => {
  assert.match(
    mapPanelSrc,
    /validSafeZones\.length === 0 && configuredSafeZone && configuredSafeZone\.configured && configuredSafeZone\.center/,
    'MapPanel must only fall back to companion configuredSafeZone when no active DB zones exist'
  )
  assert.match(
    mapPanelSrc,
    /validSafeZones\.length > 0[\s\S]*\+\$\{validSafeZones\.length - 1\} more/,
    'MapPanel legend must indicate multiple active safe zones cleanly'
  )
})

test('CaregiverDashboard.jsx formats zone departure descriptions using actual zone name', () => {
  assert.doesNotMatch(
    caregiverDashSrc,
    /Home geofence exit confirmed\. Monitored person departed/,
    'CaregiverDashboard must not hardcode "Home geofence" for non-Home zone alerts'
  )
  assert.match(
    caregiverDashSrc,
    /\$\{matchedZone\?\.name \? `\$\{matchedZone\.name\} geofence exit confirmed\.` : 'Safe-zone exit confirmed\.'\}/,
    'CaregiverDashboard must name the departed safe zone in departure alert copy'
  )
})
