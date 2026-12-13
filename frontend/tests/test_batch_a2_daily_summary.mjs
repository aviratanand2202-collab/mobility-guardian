/**
 * Batch A2 Regression Tests — Daily Movement Summary UI, Caveats, Date/TZ Controls & Formatting.
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  formatSummaryDistance,
  formatSummaryDuration,
} from '../src/components/caregiver/dailySummaryUtils.js'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const dailyPanelSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/DailySummaryPanel.jsx'),
  'utf8'
)
const caregiverDashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)

test('formatSummaryDistance and formatSummaryDuration never fabricate zero for null/missing evidence', () => {
  assert.equal(formatSummaryDistance(null), 'Unavailable')
  assert.equal(formatSummaryDistance(undefined), 'Unavailable')
  assert.equal(formatSummaryDistance(425.4), '425 m')
  assert.equal(formatSummaryDistance(1540), '1.54 km')

  assert.equal(formatSummaryDuration(null), 'Unverified')
  assert.equal(formatSummaryDuration(undefined), 'Unverified')
  assert.equal(formatSummaryDuration(45), '45s')
  assert.equal(formatSummaryDuration(300), '5m')
  assert.equal(formatSummaryDuration(3900), '1h 5m')
})

test('DailySummaryPanel queries daily-summary endpoint with date and tz and prevents stale race overrides', () => {
  assert.match(
    dailyPanelSrc,
    /\/api\/risk-history\/\$\{encodeURIComponent\(trimmed\)\}\/daily-summary/
  )
  assert.match(dailyPanelSrc, /date=\$\{encodeURIComponent\(targetDate\)\}&tz=\$\{encodeURIComponent\(targetTz\)\}/)
  assert.match(dailyPanelSrc, /if \(requestKeyRef\.current !== reqKey\) return/)
  assert.match(dailyPanelSrc, /!isConsented/)
  assert.match(dailyPanelSrc, /Daily movement summaries are paused until patient consent is granted\./)
})

test('DailySummaryPanel displays caveats, visited places, unusual event counts, and explicit selected-timezone disclosure', () => {
  assert.match(dailyPanelSrc, /aria-label="Data coverage caveats"/)
  assert.match(dailyPanelSrc, /Frequently Visited Saved Places/)
  assert.match(dailyPanelSrc, /Unusual Movement &amp; Safety Events/)
  assert.match(dailyPanelSrc, /type="date"/)
  assert.match(dailyPanelSrc, /aria-label="Selected Timezone"/)
  assert.doesNotMatch(dailyPanelSrc, /Patient Timezone/)
  assert.match(dailyPanelSrc, /per-patient timezones are not stored/i)
})

test('CaregiverDashboard mounts DailySummaryPanel with patient userId and consent state', () => {
  assert.match(caregiverDashSrc, /<DailySummaryPanel[\s\S]*userId=\{userId\}[\s\S]*patientConsent=\{patientConsent\}/)
})
