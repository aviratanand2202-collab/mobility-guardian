/**
 * Batch A3 Regression Tests — Multi-Member Groups, Caregiver Role Management & Distinct Live Group Map.
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  CARE_GROUP_TYPES,
  GROUP_MEMBER_ROLES,
  CAREGIVER_ACCESS_DESCRIPTIONS,
  getCareGroupTypeMeta,
} from '../src/components/caregiver/groupRoleUtils.js'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const panelSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverTeamGroupsPanel.jsx'),
  'utf8'
)
const mapSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/MapPanel.jsx'),
  'utf8'
)
const dashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)

test('CARE_GROUP_TYPES covers Family, School Trip, and Care Group with safe fallback', () => {
  const values = CARE_GROUP_TYPES.map((t) => t.value)
  assert.deepEqual(values, ['family', 'school_trip', 'care_group'])
  assert.equal(getCareGroupTypeMeta('school_trip').label, 'School Trip')
  assert.equal(getCareGroupTypeMeta('unknown').value, 'care_group')
  assert.equal(GROUP_MEMBER_ROLES.length, 3)
  assert.match(CAREGIVER_ACCESS_DESCRIPTIONS.secondary_caregiver, /Read-only/i)
})

test('CaregiverTeamGroupsPanel calls caregiver role & group endpoints with RBAC & consent guards', () => {
  assert.match(panelSrc, /\/api\/auth\/caregivers\/\$\{encodeURIComponent\(trimmed\)\}/)
  assert.match(panelSrc, /\/api\/auth\/caregivers\/assign/)
  assert.match(panelSrc, /\/api\/auth\/caregivers\/revoke/)
  assert.match(panelSrc, /\/api\/groups\/patient\/\$\{encodeURIComponent\(trimmed\)\}/)
  assert.match(panelSrc, /if \(!canManageSafety/)
  assert.match(panelSrc, /Secondary \(Read-Only Config\)/)
  assert.match(panelSrc, /Show Live Group Map/)
})

test('MapPanel renders Live Group Map distinctly from Multi-Patient Historical Comparison', () => {
  assert.match(mapSrc, /liveGroupSnapshot\s*=\s*null/)
  assert.match(mapSrc, /const isShowingLiveGroup = isLiveGroupMode && !isMultiPatientView/)
  assert.match(mapSrc, /Live Group Map ·/)
  assert.match(mapSrc, /Multi-Patient Tracking · Trajectory Comparison/)
  assert.match(mapSrc, /Exit Live Group Map/)
  assert.match(mapSrc, /Historical recorded trajectory · Not live GPS/)
})

test('CaregiverDashboard mounts CaregiverTeamGroupsPanel and polls /api/groups/{id}/live cleanly', () => {
  assert.match(dashSrc, /<CaregiverTeamGroupsPanel[\s\S]*canManageSafety=\{canManageSafety\}/)
  assert.match(dashSrc, /\/api\/groups\/\$\{encodeURIComponent\(groupId\)\}\/live/)
  assert.match(dashSrc, /liveGroupSnapshot=\{liveGroupSnapshot\}/)
  assert.match(dashSrc, /onExitLiveGroup=\{/)
})
