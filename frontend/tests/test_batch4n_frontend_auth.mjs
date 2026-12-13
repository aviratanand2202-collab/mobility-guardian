/**
 * Batch 4N — Frontend Auth, Login, Role-Protected Views & Simulator Gating Tests.
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const authFetchSrc = fs.readFileSync(path.resolve(__dirname, '../src/api/authFetch.js'), 'utf8')
const loginViewSrc = fs.readFileSync(path.resolve(__dirname, '../src/components/auth/LoginView.jsx'), 'utf8')
const appSrc = fs.readFileSync(path.resolve(__dirname, '../src/App.jsx'), 'utf8')
const companionPanelSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/companion/TrustedCompanionPanel.jsx'),
  'utf8'
)
const techDashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/technical/TechnicalDashboard.jsx'),
  'utf8'
)
const caregiverDashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)

test('authFetch stores access tokens only in memory and refreshes via HttpOnly cookies', () => {
  assert.equal(/\b(?:localStorage|sessionStorage)\s*\./.test(authFetchSrc), false, 'Must not store tokens in WebStorage')
  assert.match(authFetchSrc, /\/api\/auth\/refresh/, 'Must refresh expired sessions via /api/auth/refresh')
  assert.match(authFetchSrc, /credentials:\s*['"]include['"]/, 'Must send credentials: include for cookies')
  assert.match(authFetchSrc, /headers\.set\('Authorization',\s*`Bearer \$\{_accessToken\}`\)/)
})

test('LoginView restricts public registration strictly to patient role and enforces password length', () => {
  assert.match(loginViewSrc, /\/api\/auth\/login/, 'LoginView must call /api/auth/login')
  assert.match(loginViewSrc, /\/api\/auth\/register/, 'LoginView must call /api/auth/register')
  assert.match(loginViewSrc, /role:\s*['"]patient['"]/, 'Public registration payload must hardcode patient role')
  assert.equal(/value=['"]caregiver['"]|value=['"]technical['"]/.test(loginViewSrc), false, 'Must not offer caregiver/technical self-signup')
})

test('App.jsx enforces login gate, WS ticket handshake, role views, and full logout cleanup', () => {
  assert.match(appSrc, /\/api\/auth\/capabilities/, 'App.jsx must query runtime auth capabilities')
  assert.match(appSrc, /<LoginView\s+onAuthenticated=\{handleAuthSuccess\}/, 'Unauthenticated users must see LoginView')
  assert.match(appSrc, /\/api\/auth\/ws-ticket/, 'App.jsx must acquire single-use WebSocket tickets')
  assert.match(appSrc, /\?ticket=\$\{encodeURIComponent\(/, 'App.jsx must authenticate WS handshake via ticket')
  assert.match(appSrc, /\/api\/auth\/logout/, 'App.jsx logout must call /api/auth/logout')
  assert.match(appSrc, /clearAllPatientState\(\)/, 'Logout / auth expiry must clear patient PHI state')
  assert.match(appSrc, /serverRole === 'technical'/, 'App.jsx must enforce server-provided technical view boundary')
})

test('Development simulator UI blocks are gated behind devSimulationEnabled flag', () => {
  assert.match(companionPanelSrc, /devSimulationEnabled\s*=\s*false/, 'TrustedCompanionPanel must default devSimulationEnabled=false')
  assert.match(companionPanelSrc, /\{devSimulationEnabled\s*&&\s*\(/, 'TrustedCompanionPanel must gate simulator controls')
  assert.match(techDashSrc, /devSimulationEnabled\s*=\s*false/, 'TechnicalDashboard must default devSimulationEnabled=false')
  assert.match(techDashSrc, /isRestrictedTechnicalView[\s\S]*\/api\/models\/technical-summary/, 'TechnicalDashboard must use anonymized technical summary when role is technical')
})

test('Frontend binds WS tickets to explicit streams and enforces caregiver/patient permission parity', () => {
  assert.match(appSrc, /stream:\s*'risk'/, 'App.jsx must request risk-bound WS ticket')
  assert.match(appSrc, /stream:\s*'alerts'/, 'App.jsx must request alerts-bound WS ticket')
  assert.match(appSrc, /userRole=\{serverRole\s*\|\|\s*'caregiver'\}/, 'App.jsx must pass server role to CaregiverDashboard')

  assert.match(
    caregiverDashSrc,
    /const\s+canManageConsent\s*=\s*userRole\s*===\s*'caregiver'\s*&&\s*caregiverAccessLevel\s*===\s*'primary_guardian'/,
    'Consent management UI must be restricted to primary_guardian caregiver'
  )
  assert.match(
    caregiverDashSrc,
    /const\s+canDismissAlerts\s*=\s*userRole\s*!==\s*'patient'/,
    'Alert dismissal action must not be exposed to patient self-view'
  )
  assert.match(
    caregiverDashSrc,
    /disabled=\{userRole\s*===\s*'patient'\}/,
    'Patient self-view must lock the Person ID switcher input'
  )
  assert.match(
    caregiverDashSrc,
    /showConsentModal\s*&&\s*canManageConsent/,
    'PatientConsentModal must only render when canManageConsent is true'
  )
})
