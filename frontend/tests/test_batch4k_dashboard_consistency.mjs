/**
 * Batch 4K Regression Tests: Telemetry-to-Dashboard Frontend Consistency.
 *
 * Run with: node frontend/tests/test_batch4k_dashboard_consistency.mjs
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const appSrc = fs.readFileSync(path.resolve(__dirname, '../src/App.jsx'), 'utf8')
const dashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)
const riskPanelSrc = fs.readFileSync(path.resolve(__dirname, '../src/components/RiskPanel.jsx'), 'utf8')
const companionPanelSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/companion/TrustedCompanionPanel.jsx'),
  'utf8'
)
const mlStatusSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/mlEvaluationStatus.js'),
  'utf8'
)
const techDashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/technical/TechnicalDashboard.jsx'),
  'utf8'
)

test('App.jsx enforces WS user scoping, monotonic timestamps, and user-switch alert/history isolation', () => {
  // WS guards
  assert.match(appSrc, /if \(activeUserRef\.current !== trimmedUser\) return/)
  assert.match(appSrc, /if \(payload\.user_id && payload\.user_id !== trimmedUser\) return/)
  assert.match(appSrc, /payloadMs < prevHeadMs/)
  assert.match(appSrc, /isDupTimestamp/)

  // Wearable endpoint encoding + monotonicity
  assert.match(appSrc, /\/api\/wearable\/\$\{encodeURIComponent\(trimmedId\)\}\/latest/)
  assert.match(appSrc, /if \(existing\.user_id && existing\.user_id !== id\) \{\s*continue\s*\}/)

  // activeRisk picks strictly newer timestamp between latestRisk and latestHistory
  assert.match(appSrc, /if \(Number\.isFinite\(histMs\) && Number\.isFinite\(wsMs\) && histMs > wsMs\)/)

  // User switch clears alertMessages while disconnectSockets preserves alertMessages on disconnect
  assert.match(appSrc, /if \(loadedUserRef\.current !== trimmed\)\s*\{\s*setAlertMessages\(\[\]\)/)
  assert.match(appSrc, /const trimmedId = targetUserId\.trim\(\)/)
})

test('CaregiverDashboard and RiskPanel compute live wearable age from timestamp using authoritative 60s timeout', () => {
  assert.match(mlStatusSrc, /export const WEARABLE_FRESHNESS_TIMEOUT_SEC = 60/)
  assert.match(
    dashSrc,
    /const wearableTsMs = activeWearable\?\.timestamp \? Date\.parse\(activeWearable\.timestamp\) : NaN\s*const rawAge = Number\.isFinite\(wearableTsMs\)\s*\?\s*Math\.max\(0, Math\.floor\(\(now - wearableTsMs\) \/ 1000\)\)/
  )
  assert.match(dashSrc, /rawAge > freshnessTimeoutSec/)
  assert.match(riskPanelSrc, /wearableAgeSec > freshnessTimeoutSec/)
  assert.match(riskPanelSrc, /isNewerThanLast/)
})

test('Companion and consent panels guard against stale async responses on userId switch', () => {
  assert.match(companionPanelSrc, /if \(companionUserRef\.current !== trimmed\) return/)
  assert.match(companionPanelSrc, /if \(prevCompanionUserRef\.current !== trimmed\)/)
  assert.match(dashSrc, /if \(consentRequestUserRef\.current !== trimmed\) return/)
  assert.match(techDashSrc, /if \(activeTechUserRef\.current !== trimmed\) return/)
})
