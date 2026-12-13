import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const medSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/MedicationCarePanel.jsx'),
  'utf8'
)
const disSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/DischargeTasksPanel.jsx'),
  'utf8'
)
const famSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/family/FamilyDashboard.jsx'),
  'utf8'
)
const caregiverDashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)

test('MedicationCarePanel integrates medication list, schedule, administration outcomes, and safety note', () => {
  assert.match(medSrc, /\/api\/care\/medications\//)
  assert.match(medSrc, /\/administrations/)
  assert.match(medSrc, /GIVEN/)
  assert.match(medSrc, /MISSED/)
  assert.match(medSrc, /REFUSED/)
  assert.match(medSrc, /HELD/)
  assert.match(medSrc, /Never double or adjust a dose/i)
})

test('DischargeTasksPanel integrates configurable readiness checklist, disclaimer, and care tasks', () => {
  assert.match(disSrc, /\/api\/care\/discharge\//)
  assert.match(disSrc, /\/readiness\//)
  assert.match(disSrc, /\/api\/care\/tasks\//)
  assert.match(disSrc, /does not constitute clinical discharge approval/i)
})

test('FamilyDashboard and CaregiverDashboard integrate Phase 2 summaries and panels', () => {
  assert.match(famSrc, /pending_tasks_count/)
  assert.match(famSrc, /active_medications_count/)
  assert.match(famSrc, /discharge_readiness/)
  assert.match(caregiverDashSrc, /<MedicationCarePanel/)
  assert.match(caregiverDashSrc, /<DischargeTasksPanel/)
})
