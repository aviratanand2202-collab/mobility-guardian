import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const obsSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/DailyCareLogPanel.jsx'),
  'utf8'
)
const caregiverDashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)

test('DailyCareLogPanel integrates typed observation categories and provenance separation', () => {
  assert.match(obsSrc, /\/api\/care\/observations\//)
  assert.match(obsSrc, /\/api\/care\/daily-care-summary\//)
  assert.match(obsSrc, /HYDRATION_NUTRITION/)
  assert.match(obsSrc, /FALL_INCIDENT/)
  assert.match(obsSrc, /BEHAVIOURAL/)
  assert.match(obsSrc, /MOBILITY/)
  assert.match(obsSrc, /SLEEP/)
  assert.match(caregiverDashSrc, /<DailyCareLogPanel/)
})
