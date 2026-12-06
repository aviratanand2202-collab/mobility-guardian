/**
 * Bounded jittered exponential-backoff WebSocket reconnection manager.
 *
 * Coordinates dual risk + alerts streams per patient epoch so transient network drops
 * recover automatically, while respecting close code 1008 revocation, manual disconnect,
 * logout, patient switches, and component unmount without duplicate sockets or loops.
 */

export const DEFAULT_BASE_DELAY_MS = 1000
export const DEFAULT_MAX_DELAY_MS = 30000
export const DEFAULT_JITTER_RATIO = 0.25
export const DEFAULT_MAX_ATTEMPTS = 12
export const DEFAULT_STABLE_OPEN_MS = 5000

/**
 * Compute bounded jittered exponential backoff delay in milliseconds.
 */
export function computeReconnectDelayMs(
  attempt,
  {
    baseDelayMs = DEFAULT_BASE_DELAY_MS,
    maxDelayMs = DEFAULT_MAX_DELAY_MS,
    jitterRatio = DEFAULT_JITTER_RATIO,
    randomFn = Math.random,
  } = {}
) {
  const safeAttempt = Math.max(0, Number(attempt) || 0)
  const rawExp = baseDelayMs * Math.pow(2, safeAttempt)
  const capped = Math.min(maxDelayMs, rawExp)
  const r = Math.max(0, Math.min(1, Number(randomFn()) || 0))
  const jitter = Math.round(capped * Math.max(0, jitterRatio) * r)
  return Math.min(maxDelayMs, capped + jitter)
}

/**
 * Determine whether an unexpected close should trigger automatic reconnection.
 */
export function shouldReconnectOnClose(
  closeEvent,
  {
    manualDisconnect = false,
    isUnmounted = false,
    targetUserId = '',
    authRequired = false,
    hasSession = true,
    attempt = 0,
    maxAttempts = DEFAULT_MAX_ATTEMPTS,
  } = {}
) {
  if (manualDisconnect || isUnmounted) return false
  if (!targetUserId || !String(targetUserId).trim()) return false
  if (closeEvent?.code === 1008) return false
  if (authRequired && !hasSession) return false
  if (attempt >= maxAttempts) return false
  return true
}

/**
 * Create a coordinated dual-stream reconnect state machine.
 */
export function createWsReconnectController({
  baseDelayMs = DEFAULT_BASE_DELAY_MS,
  maxDelayMs = DEFAULT_MAX_DELAY_MS,
  jitterRatio = DEFAULT_JITTER_RATIO,
  maxAttempts = DEFAULT_MAX_ATTEMPTS,
  stableOpenMs = DEFAULT_STABLE_OPEN_MS,
  randomFn = Math.random,
  setTimeoutFn = (...args) => setTimeout(...args),
  clearTimeoutFn = (id) => clearTimeout(id),
} = {}) {
  const state = {
    epoch: 0,
    attempt: 0,
    activePatientId: '',
    isReconnectAttempt: false,
    reconnectTimerId: null,
    stabilityTimerId: null,
    manualDisconnect: false,
    isUnmounted: false,
    riskOpen: false,
    alertsOpen: false,
    refreshedOnCurrentReconnect: false,
  }

  const clearTimers = () => {
    if (state.reconnectTimerId !== null) {
      clearTimeoutFn(state.reconnectTimerId)
      state.reconnectTimerId = null
    }
    if (state.stabilityTimerId !== null) {
      clearTimeoutFn(state.stabilityTimerId)
      state.stabilityTimerId = null
    }
  }

  return {
    getState() {
      return { ...state }
    },

    beginSession(targetUserId, { isReconnect = false } = {}) {
      clearTimers()
      state.epoch += 1
      state.activePatientId = String(targetUserId || '').trim()
      state.manualDisconnect = false
      state.isReconnectAttempt = Boolean(isReconnect)
      state.riskOpen = false
      state.alertsOpen = false
      state.refreshedOnCurrentReconnect = false
      if (!isReconnect) {
        state.attempt = 0
      }
      return { epoch: state.epoch, isReconnect: state.isReconnectAttempt }
    },

    cancel({ manual = true, unmount = false } = {}) {
      clearTimers()
      state.epoch += 1
      if (manual) state.manualDisconnect = true
      if (unmount) state.isUnmounted = true
      state.riskOpen = false
      state.alertsOpen = false
      state.isReconnectAttempt = false
      state.refreshedOnCurrentReconnect = false
      return state.epoch
    },

    markOpen(sessionEpoch, stream, { onReconnectOpened, onStableRecovery } = {}) {
      if (sessionEpoch !== state.epoch || state.isUnmounted || state.manualDisconnect) {
        return false
      }
      if (stream === 'risk') state.riskOpen = true
      if (stream === 'alerts') state.alertsOpen = true

      if (state.riskOpen && state.alertsOpen) {
        if (state.isReconnectAttempt && !state.refreshedOnCurrentReconnect) {
          state.refreshedOnCurrentReconnect = true
          onReconnectOpened?.(state.activePatientId)
        }
        if (state.stabilityTimerId === null) {
          state.stabilityTimerId = setTimeoutFn(() => {
            state.stabilityTimerId = null
            if (
              sessionEpoch === state.epoch &&
              !state.isUnmounted &&
              !state.manualDisconnect &&
              state.riskOpen &&
              state.alertsOpen
            ) {
              state.attempt = 0
              state.isReconnectAttempt = false
              onStableRecovery?.(state.activePatientId)
            }
          }, stableOpenMs)
        }
      }
      return true
    },

    scheduleRetryFromTransientError(
      sessionEpoch,
      { authRequired = false, hasSession = true, onScheduleReconnect, onExhausted } = {}
    ) {
      return this.handleClose(
        sessionEpoch,
        'handshake',
        { code: 1006, reason: 'Transient handshake failure' },
        { authRequired, hasSession, onScheduleReconnect, onExhausted }
      )
    },

    handleClose(
      sessionEpoch,
      stream,
      closeEvent,
      {
        authRequired = false,
        hasSession = true,
        onRevoked1008,
        onScheduleReconnect,
        onExhausted,
      } = {}
    ) {
      if (sessionEpoch !== state.epoch || state.isUnmounted || state.manualDisconnect) {
        return { action: 'ignored' }
      }

      if (stream === 'risk') state.riskOpen = false
      if (stream === 'alerts') state.alertsOpen = false

      if (state.stabilityTimerId !== null) {
        clearTimeoutFn(state.stabilityTimerId)
        state.stabilityTimerId = null
      }

      if (closeEvent?.code === 1008) {
        this.cancel({ manual: true })
        onRevoked1008?.(closeEvent)
        return { action: 'revoked_1008' }
      }

      const allowed = shouldReconnectOnClose(closeEvent, {
        manualDisconnect: state.manualDisconnect,
        isUnmounted: state.isUnmounted,
        targetUserId: state.activePatientId,
        authRequired,
        hasSession,
        attempt: state.attempt,
        maxAttempts,
      })

      if (!allowed) {
        this.cancel({ manual: true })
        onExhausted?.()
        return { action: 'stopped' }
      }

      if (state.reconnectTimerId !== null) {
        return { action: 'already_scheduled', attempt: state.attempt }
      }

      const delayMs = computeReconnectDelayMs(state.attempt, {
        baseDelayMs,
        maxDelayMs,
        jitterRatio,
        randomFn,
      })
      const nextAttempt = state.attempt + 1
      state.attempt = nextAttempt
      const patientToReconnect = state.activePatientId

      state.reconnectTimerId = setTimeoutFn(() => {
        state.reconnectTimerId = null
        if (sessionEpoch !== state.epoch || state.isUnmounted || state.manualDisconnect) {
          return
        }
        onScheduleReconnect?.(patientToReconnect, nextAttempt)
      }, delayMs)

      return { action: 'scheduled', attempt: nextAttempt, delayMs }
    },
  }
}
