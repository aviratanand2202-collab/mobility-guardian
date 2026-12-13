/**
 * Batch 11 — Bounded Jittered Exponential-Backoff WebSocket Reconnection
 * & Public Registration Policy Frontend Tests.
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  DEFAULT_BASE_DELAY_MS,
  DEFAULT_MAX_DELAY_MS,
  computeReconnectDelayMs,
  createWsReconnectController,
  shouldReconnectOnClose,
} from '../src/api/wsReconnect.js'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const appSrc = fs.readFileSync(path.resolve(__dirname, '../src/App.jsx'), 'utf8')
const loginViewSrc = fs.readFileSync(path.resolve(__dirname, '../src/components/auth/LoginView.jsx'), 'utf8')

function createFakeTimers() {
  let nextId = 1
  const timers = new Map()
  return {
    timers,
    setTimeoutFn(fn, delayMs) {
      const id = nextId++
      timers.set(id, { fn, delayMs })
      return id
    },
    clearTimeoutFn(id) {
      timers.delete(id)
    },
    fireNext() {
      const first = timers.entries().next()
      if (first.done) return null
      const [id, entry] = first.value
      timers.delete(id)
      entry.fn()
      return entry
    },
  }
}

test('computeReconnectDelayMs scales exponentially, applies bounded jitter, and respects maxDelayMs', () => {
  assert.equal(computeReconnectDelayMs(0, { randomFn: () => 0 }), DEFAULT_BASE_DELAY_MS)
  assert.equal(computeReconnectDelayMs(1, { randomFn: () => 0 }), 2000)
  assert.equal(computeReconnectDelayMs(2, { randomFn: () => 0 }), 4000)
  assert.equal(computeReconnectDelayMs(0, { randomFn: () => 1 }), 1250)
  assert.equal(computeReconnectDelayMs(10, { randomFn: () => 1 }), DEFAULT_MAX_DELAY_MS)
})

test('shouldReconnectOnClose honors 1008 revocation, manual disconnect, unmount, and attempt cap', () => {
  assert.equal(shouldReconnectOnClose({ code: 1006 }, { targetUserId: 'pat_1' }), true)
  assert.equal(shouldReconnectOnClose({ code: 1008 }, { targetUserId: 'pat_1' }), false)
  assert.equal(shouldReconnectOnClose({ code: 1006 }, { targetUserId: 'pat_1', manualDisconnect: true }), false)
  assert.equal(shouldReconnectOnClose({ code: 1006 }, { targetUserId: 'pat_1', isUnmounted: true }), false)
  assert.equal(shouldReconnectOnClose({ code: 1006 }, { targetUserId: 'pat_1', authRequired: true, hasSession: false }), false)
  assert.equal(shouldReconnectOnClose({ code: 1006 }, { targetUserId: 'pat_1', attempt: 12, maxAttempts: 12 }), false)
})

test('Coordinated reconnect coalesces dual-socket drops, backs off on repeated flaps, and resets only after stable open', () => {
  const fake = createFakeTimers()
  const ctrl = createWsReconnectController({
    baseDelayMs: 1000,
    maxDelayMs: 8000,
    jitterRatio: 0,
    maxAttempts: 4,
    stableOpenMs: 5000,
    randomFn: () => 0,
    setTimeoutFn: fake.setTimeoutFn,
    clearTimeoutFn: fake.clearTimeoutFn,
  })

  const reconnectCalls = []
  const openedRefreshes = []
  const stableResets = []

  // Initial session opens both sockets stably
  const s1 = ctrl.beginSession('pat_1', { isReconnect: false })
  ctrl.markOpen(s1.epoch, 'risk', { onReconnectOpened: (u) => openedRefreshes.push(u) })
  ctrl.markOpen(s1.epoch, 'alerts', {
    onReconnectOpened: (u) => openedRefreshes.push(u),
    onStableRecovery: (u) => stableResets.push(u),
  })
  assert.equal(openedRefreshes.length, 0, 'Initial connect should not trigger duplicate reconnect refresh')
  // Fire stability timer
  fake.fireNext()
  assert.equal(ctrl.getState().attempt, 0)

  // Both sockets drop simultaneously -> ONLY ONE reconnect timer is scheduled (1000ms)
  const r1 = ctrl.handleClose(s1.epoch, 'risk', { code: 1006 }, {
    onScheduleReconnect: (u, n) => reconnectCalls.push({ u, n }),
  })
  const r2 = ctrl.handleClose(s1.epoch, 'alerts', { code: 1006 }, {
    onScheduleReconnect: (u, n) => reconnectCalls.push({ u, n }),
  })
  assert.equal(r1.action, 'scheduled')
  assert.equal(r1.delayMs, 1000)
  assert.equal(r2.action, 'already_scheduled')
  assert.equal(fake.timers.size, 1)

  // Reconnect #1 fires and connects, then drops immediately (<5000ms stable) -> attempt MUST NOT reset
  fake.fireNext()
  assert.deepEqual(reconnectCalls, [{ u: 'pat_1', n: 1 }])
  const s2 = ctrl.beginSession('pat_1', { isReconnect: true })
  ctrl.markOpen(s2.epoch, 'risk', { onReconnectOpened: (u) => openedRefreshes.push(u) })
  ctrl.markOpen(s2.epoch, 'alerts', {
    onReconnectOpened: (u) => openedRefreshes.push(u),
    onStableRecovery: (u) => stableResets.push(u),
  })
  assert.deepEqual(openedRefreshes, ['pat_1'], 'Successful reconnect triggers one REST state refresh')

  // Drops immediately before stability timer -> stability timer cleared, next backoff is 2000ms
  const r3 = ctrl.handleClose(s2.epoch, 'risk', { code: 1006 }, {
    onScheduleReconnect: (u, n) => reconnectCalls.push({ u, n }),
  })
  assert.equal(r3.action, 'scheduled')
  assert.equal(r3.attempt, 2)
  assert.equal(r3.delayMs, 2000)
  assert.equal(fake.timers.size, 1)

  // Reconnect #2 stays open >= 5000ms -> resets backoff attempt back to 0
  fake.fireNext()
  const s3 = ctrl.beginSession('pat_1', { isReconnect: true })
  ctrl.markOpen(s3.epoch, 'risk', { onReconnectOpened: (u) => openedRefreshes.push(u) })
  ctrl.markOpen(s3.epoch, 'alerts', {
    onReconnectOpened: (u) => openedRefreshes.push(u),
    onStableRecovery: (u) => stableResets.push(u),
  })
  assert.equal(ctrl.getState().attempt, 2)
  fake.fireNext()
  assert.equal(ctrl.getState().attempt, 0)
  assert.deepEqual(stableResets, ['pat_1', 'pat_1'])
})

test('Reconnect controller stops at maxAttempts, never reconnects on 1008, and cancels cleanly on manual disconnect/unmount', () => {
  const fake = createFakeTimers()
  const ctrl = createWsReconnectController({
    maxAttempts: 2,
    randomFn: () => 0,
    setTimeoutFn: fake.setTimeoutFn,
    clearTimeoutFn: fake.clearTimeoutFn,
  })

  // 1. Exhaustion stops reconnect loop cleanly
  const s1 = ctrl.beginSession('pat_cap')
  let exhausted = false
  assert.equal(ctrl.handleClose(s1.epoch, 'risk', { code: 1006 }).action, 'scheduled')
  fake.fireNext()
  const s2 = ctrl.beginSession('pat_cap', { isReconnect: true })
  assert.equal(ctrl.handleClose(s2.epoch, 'risk', { code: 1006 }).action, 'scheduled')
  fake.fireNext()
  const s3 = ctrl.beginSession('pat_cap', { isReconnect: true })
  const rStop = ctrl.handleClose(s3.epoch, 'risk', { code: 1006 }, {
    onExhausted: () => {
      exhausted = true
    },
  })
  assert.equal(rStop.action, 'stopped')
  assert.equal(exhausted, true)
  assert.equal(fake.timers.size, 0)

  // 2. Close code 1008 revokes immediately with zero retries
  const sRev = ctrl.beginSession('pat_rev')
  let revokedReason = null
  const rRev = ctrl.handleClose(sRev.epoch, 'alerts', { code: 1008, reason: 'Consent revoked' }, {
    onRevoked1008: (ev) => {
      revokedReason = ev.reason
    },
  })
  assert.equal(rRev.action, 'revoked_1008')
  assert.equal(revokedReason, 'Consent revoked')
  assert.equal(fake.timers.size, 0)

  // 3. Manual disconnect & unmount cancel pending timers and ignore stale epoch close events
  const sMan = ctrl.beginSession('pat_man')
  let staleFired = false
  ctrl.handleClose(sMan.epoch, 'risk', { code: 1006 }, {
    onScheduleReconnect: () => {
      staleFired = true
    },
  })
  assert.equal(fake.timers.size, 1)
  ctrl.cancel({ manual: true, unmount: true })
  assert.equal(fake.timers.size, 0)
  assert.equal(ctrl.handleClose(sMan.epoch, 'alerts', { code: 1006 }).action, 'ignored')
  assert.equal(staleFired, false)
})

test('App.jsx and LoginView.jsx integrate wsReconnect controller and publicRegistrationEnabled gate', () => {
  assert.match(appSrc, /createWsReconnectController/, 'App.jsx must use createWsReconnectController')
  assert.match(appSrc, /public_registration_enabled/, 'App.jsx must read public_registration_enabled capability')
  assert.match(appSrc, /publicRegistrationEnabled=\{publicRegistrationEnabled\}/, 'App.jsx must pass publicRegistrationEnabled to LoginView')
  assert.match(appSrc, /refreshAfterReconnect/, 'App.jsx must refresh REST state after reconnect')
  assert.match(appSrc, /getWsController\(\)\.cancel\(\{\s*manual:\s*true,\s*unmount:\s*true\s*\}\)/, 'App.jsx must cancel timers on unmount')
  assert.match(loginViewSrc, /publicRegistrationEnabled\s*=\s*true/, 'LoginView must support publicRegistrationEnabled capability gate')
})
