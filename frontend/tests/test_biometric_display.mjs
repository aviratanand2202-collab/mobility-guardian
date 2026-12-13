import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  formatWearableAge,
  formatWearableTimestamp,
  resolveHeartbeatDisplay,
} from '../src/components/caregiver/wearableDisplayUtils.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const srcDir = path.resolve(__dirname, '../src')

const nowMs = Date.parse('2026-12-07T12:00:00Z')

// 1. Disconnected stream with valid historical hardware reading -> Last Recorded + actual timestamp
const hist = resolveHeartbeatDisplay({
  activeWearable: {
    heart_rate_bpm: 72,
    wear_state: 'ON_WRIST',
    sensor_status: 'BLE_WEARABLE_DEVICE',
    timestamp: '2026-12-07T11:45:00Z',
  },
  isRiskOnline: false,
  isRiskConnecting: false,
  isConsentWithheld: false,
  nowMs,
})
assert.equal(hist.mode, 'historical')
assert.equal(hist.valueDisplay, '72 BPM (Last Recorded)')
assert.match(hist.hintDisplay, /^Last Recorded: /)
assert.match(hist.hintDisplay, /15m ago/)
assert.match(hist.hintDisplay, /Hardware Wearable/)
assert.equal(hist.isLiveFresh, false)
assert.equal(hist.pulseActive, false)

// 2. Disconnected stream with no historical reading -> Stream Offline + no recorded reading
const offlineEmpty = resolveHeartbeatDisplay({
  activeWearable: null,
  isRiskOnline: false,
  isRiskConnecting: false,
  isConsentWithheld: false,
  nowMs,
})
assert.equal(offlineEmpty.mode, 'offline_empty')
assert.equal(offlineEmpty.valueDisplay, 'Stream Offline')
assert.match(offlineEmpty.hintDisplay, /No recorded reading/)

// 3. Connected live stream with fresh hardware reading -> Live Hardware + pulsing
const live = resolveHeartbeatDisplay({
  activeWearable: {
    heart_rate_bpm: 78,
    wear_state: 'ON_WRIST',
    sensor_status: 'BLE_WEARABLE_DEVICE',
    timestamp: '2026-12-07T11:59:55Z',
  },
  isRiskOnline: true,
  isRiskConnecting: false,
  isConsentWithheld: false,
  nowMs,
})
assert.equal(live.mode, 'live')
assert.equal(live.valueDisplay, '78 BPM (Live Hardware)')
assert.equal(live.isLiveFresh, true)
assert.equal(live.pulseActive, true)

// 4. Connected live stream with simulated stream
const simLive = resolveHeartbeatDisplay({
  activeWearable: {
    heart_rate_bpm: 95,
    wear_state: 'ON_WRIST',
    sensor_status: 'SIMULATED_TEST_STREAM',
    timestamp: '2026-12-07T11:59:56Z',
  },
  heartRateEvidence: { response_pattern: 'ELEVATED_UNUSUAL_RESTING' },
  isRiskOnline: true,
  isConsentWithheld: false,
  nowMs,
})
assert.equal(simLive.mode, 'live')
assert.equal(simLive.valueDisplay, '95 BPM (Simulated)')
assert.match(simLive.hintDisplay, /Unusual resting elevation/)

// 5. Connected stream with stale reading -> never labeled Live
const staleConnected = resolveHeartbeatDisplay({
  activeWearable: {
    heart_rate_bpm: 84,
    wear_state: 'ON_WRIST',
    sensor_status: 'BLE_WEARABLE_DEVICE',
    timestamp: '2026-12-07T11:50:00Z',
  },
  isRiskOnline: true,
  isConsentWithheld: false,
  nowMs,
})
assert.equal(staleConnected.mode, 'stale')
assert.equal(staleConnected.valueDisplay, '84 BPM (Stale)')
assert.match(staleConnected.hintDisplay, /Stale reading/)
assert.equal(staleConnected.isLiveFresh, false)
assert.equal(staleConnected.pulseActive, false)

// 6. Missing timestamp -> never claims Fresh or invents timestamp
const missingTs = resolveHeartbeatDisplay({
  activeWearable: {
    heart_rate_bpm: 70,
    wear_state: 'ON_WRIST',
    sensor_status: 'BLE_WEARABLE_DEVICE',
    timestamp: null,
  },
  isRiskOnline: true,
  isConsentWithheld: false,
  nowMs,
})
assert.equal(missingTs.mode, 'stale')
assert.equal(missingTs.hasValidTimestamp, false)
assert.match(missingTs.hintDisplay, /Timestamp unavailable/)
assert.ok(!/Fresh/i.test(`${missingTs.valueDisplay} ${missingTs.hintDisplay}`))

// 7. Consent withheld -> hides biometric BPM even if object passed
const blocked = resolveHeartbeatDisplay({
  activeWearable: {
    heart_rate_bpm: 104,
    wear_state: 'ON_WRIST',
    sensor_status: 'BLE_WEARABLE_DEVICE',
    timestamp: '2026-12-07T11:59:58Z',
  },
  isRiskOnline: true,
  isConsentWithheld: true,
  nowMs,
})
assert.equal(blocked.mode, 'consent_required')
assert.equal(blocked.bpm, null)
assert.equal(blocked.valueDisplay, 'Consent Required')
assert.ok(!blocked.hintDisplay.includes('104'))

// 8. Missing/invalid age/timestamp helpers
assert.equal(formatWearableTimestamp(null), null)
assert.equal(formatWearableTimestamp('not-a-date'), null)
assert.equal(formatWearableAge(null), null)
assert.equal(formatWearableAge(-5), null)
assert.equal(formatWearableAge(5), 'Fresh')

// 9. App.jsx & CaregiverDashboard.jsx integration checks
const appSrc = fs.readFileSync(path.join(srcDir, 'App.jsx'), 'utf8')
const dashSrc = fs.readFileSync(path.join(srcDir, 'components/caregiver/CaregiverDashboard.jsx'), 'utf8')
assert.ok(dashSrc.includes('resolveHeartbeatDisplay'))
assert.ok(appSrc.includes('wearRes.status === 401 || wearRes.status === 403'))
assert.ok(appSrc.includes('latestWearableRef.current = null'))
// disconnectSockets must NOT wipe persisted latestWearable (preserve Last Recorded on Stop Monitoring)
const disconnectBlock = appSrc.match(/const disconnectSockets = \(\) => \{[\s\S]*?\n  \}/)?.[0] || ''
assert.ok(disconnectBlock.includes('setRiskMessages([])'))
assert.ok(!disconnectBlock.includes('setLatestWearable(null)'))
// clearAllPatientState and 1008 revocation MUST clear latestWearable
assert.match(appSrc, /clearAllPatientState = \(\) => \{[\s\S]*?setLatestWearable\(null\)/)

console.log('test_biometric_display.mjs: ALL PASSED')
