import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  FAMILY_RELATIONSHIPS,
  formatAccessRoleLabel,
  formatMonitoringStatus,
  formatPlainAlertCopy,
  formatPlainRiskSummary,
  formatProvenanceTag,
  formatRelationshipLabel,
  formatRelativeActivity,
  getRelationshipIcon,
} from '../src/components/family/familyUtils.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const srcDir = path.resolve(__dirname, '../src')

// 1. Plain-language & provenance helper verification
assert.ok(FAMILY_RELATIONSHIPS.some((r) => r.value === 'mother' && r.label === 'Mother'))
assert.equal(formatRelationshipLabel('care_recipient'), 'Care Recipient')
assert.equal(getRelationshipIcon('grandparent'), '👵')
assert.equal(formatAccessRoleLabel('primary_guardian'), 'Primary Guardian')
assert.equal(formatAccessRoleLabel('secondary_caregiver'), 'Secondary Caregiver')

const consentStatus = formatMonitoringStatus({
  monitoring_status: 'CONSENT_REQUIRED',
  consent_status: 'NOT_GRANTED',
})
assert.equal(consentStatus.tone, 'consent')
assert.equal(consentStatus.label, 'Consent Required')

const liveStatus = formatMonitoringStatus({ monitoring_status: 'LIVE' })
assert.equal(liveStatus.tone, 'live')
assert.equal(liveStatus.label, 'Online Now')

const delayedStatus = formatMonitoringStatus({ monitoring_status: 'SIGNAL_DELAYED' })
assert.equal(delayedStatus.tone, 'stale')
assert.equal(delayedStatus.label, 'Signal Delayed')

const historicalStatus = formatMonitoringStatus({ monitoring_status: 'HISTORICAL_ONLY' })
assert.equal(historicalStatus.tone, 'historical')
assert.equal(historicalStatus.label, 'Offline · Saved History')

const emptyStatus = formatMonitoringStatus({ monitoring_status: 'NO_TELEMETRY' })
assert.equal(emptyStatus.tone, 'empty')

// Protected members never surface risk tier text
const withheldRisk = formatPlainRiskSummary({ protected_data_withheld: true, risk_tier: 3 })
assert.equal(withheldRisk.label, 'Private Until Consented')

const calmRisk = formatPlainRiskSummary({ protected_data_withheld: false, risk_tier: 1 })
assert.equal(calmRisk.label, 'Looking Steady')

const highRisk = formatPlainRiskSummary({ protected_data_withheld: false, risk_tier: 3 })
assert.equal(highRisk.label, 'Needs Immediate Check-In')
assert.equal(formatPlainRiskSummary({ protected_data_withheld: false, risk_tier: 'RED' }).label, 'Needs Immediate Check-In')
assert.equal(formatPlainRiskSummary({ protected_data_withheld: false, risk_tier: 'GREEN' }).label, 'Looking Steady')

assert.equal(formatProvenanceTag('REAL_DEVICE')?.label, 'Live Device Signal')
assert.equal(formatProvenanceTag('HISTORICAL_SAMPLE')?.label, 'Saved Sample Record')
assert.equal(formatProvenanceTag('SIMULATED')?.label, 'Practice Simulation')
assert.equal(formatProvenanceTag('NONE'), null)

const sosCopy = formatPlainAlertCopy({ zone_id: 'sos_emergency', alert_tier: 3 })
assert.equal(sosCopy.title, 'Emergency SOS Requested')
assert.ok(!/entropy|pdr|xgboost|shap/i.test(`${sosCopy.title} ${sosCopy.description}`))

assert.equal(formatRelativeActivity(null), 'No activity recorded')

// 2. Frontend integration & RBAC/consent UI contract verification
const appSrc = fs.readFileSync(path.join(srcDir, 'App.jsx'), 'utf8')
const familySrc = fs.readFileSync(path.join(srcDir, 'components/family/FamilyDashboard.jsx'), 'utf8')
const caregiverSrc = fs.readFileSync(
  path.join(srcDir, 'components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)
const patientInvitesSrc = fs.readFileSync(
  path.join(srcDir, 'components/family/PatientFamilyInvitesPanel.jsx'),
  'utf8'
)

// Family Hub top bar & URL invite handling
assert.ok(appSrc.includes("import FamilyDashboard from './components/family/FamilyDashboard'"))
assert.ok(appSrc.includes('Family Hub'))
assert.ok(appSrc.includes("new URLSearchParams(window.location.search).get('family_invite')"))
assert.ok(appSrc.includes("setActiveView('family')"))
assert.ok(appSrc.includes('handleOpenMemberFromFamily'))
assert.ok(appSrc.includes('refreshCurrentUserProfile'))
assert.ok(appSrc.includes("setUserId('')"))
assert.ok(appSrc.includes('onConsentUpdated={() => fetchHistory(userId)}'))

// FamilyDashboard uses real endpoints and preserves consent withholding + onboarding controls
assert.ok(familySrc.includes("fetch('/api/family/overview')"))
assert.ok(familySrc.includes("fetch('/api/family/members/managed'"))
assert.ok(familySrc.includes("fetch('/api/family/invitations'"))
assert.ok(familySrc.includes("fetch('/api/family/invitations/respond'"))
assert.ok(familySrc.includes('Invite Co-Caregiver'))
assert.ok(familySrc.includes("inviteTargetMode === 'co_caregiver'"))
assert.ok(familySrc.includes('confirm_unlink=true'))
assert.ok(familySrc.includes('member.protected_data_withheld'))
assert.ok(familySrc.includes('Complete Privacy Consent'))

// CaregiverDashboard supports switching back, quick member switching, and patient invite panel
assert.ok(caregiverSrc.includes('PatientFamilyInvitesPanel'))
assert.ok(caregiverSrc.includes('caregiver-member-switcher'))
assert.ok(caregiverSrc.includes('← Family Hub'))
assert.ok(patientInvitesSrc.includes('/api/family/invitations/respond'))

console.log('test_family_management.mjs: ALL PASSED')
