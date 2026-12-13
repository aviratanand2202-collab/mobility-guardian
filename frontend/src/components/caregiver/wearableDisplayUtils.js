import { WEARABLE_FRESHNESS_TIMEOUT_SEC } from '../mlEvaluationStatus.js'

/**
 * Format an ISO timestamp into a concise local date/time string without inventing values.
 */
export function formatWearableTimestamp(timestamp) {
  if (typeof timestamp !== 'string' || !timestamp.trim()) return null
  const ms = Date.parse(timestamp)
  if (!Number.isFinite(ms)) return null
  try {
    return new Date(ms).toLocaleString([], {
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
    })
  } catch {
    return null
  }
}

/**
 * Format a non-negative age in seconds cleanly; returns null if missing or non-finite.
 */
export function formatWearableAge(ageSeconds) {
  if (ageSeconds == null || !Number.isFinite(ageSeconds) || ageSeconds < 0) return null
  const sec = Math.floor(ageSeconds)
  if (sec < 10) return 'Fresh'
  if (sec < 60) return `${sec}s ago`
  const min = Math.floor(sec / 60)
  if (min < 60) return `${min}m ago`
  const hr = Math.floor(min / 60)
  if (hr < 48) return `${hr}h ago`
  const days = Math.floor(hr / 24)
  return `${days}d ago`
}

/**
 * Derive truthful Patient Heartbeat display values & provenance state across
 * consent-withheld, live-stream, historical/last-recorded, stale, and offline states.
 */
export function resolveHeartbeatDisplay({
  activeWearable,
  heartRateEvidence = null,
  isRiskOnline = false,
  isRiskConnecting = false,
  isAwaitingTelemetry = false,
  isConsentWithheld = false,
  nowMs = Date.now(),
}) {
  if (isConsentWithheld) {
    return {
      mode: 'consent_required',
      bpm: null,
      wearState: 'UNKNOWN',
      sensorStatus: 'UNKNOWN',
      isSimulated: false,
      isHardware: false,
      isLiveFresh: false,
      isStale: false,
      hasValidTimestamp: false,
      recordedAtLabel: null,
      provenanceLabel: 'Consent Required',
      valueDisplay: 'Consent Required',
      hintDisplay: 'Biometric readings withheld until §2.7 consent is completed',
      showProvenanceBadge: false,
      pulseActive: false,
    }
  }

  const rawBpm = activeWearable?.heart_rate_bpm
  const parsedBpm =
    rawBpm != null && rawBpm !== '' && Number.isFinite(Number(rawBpm)) && Number(rawBpm) > 0
      ? Math.round(Number(rawBpm))
      : null

  const wearState = activeWearable?.wear_state || 'UNKNOWN'
  const sensorStatus = activeWearable?.sensor_status || 'UNKNOWN'
  const isSimulated = sensorStatus === 'SIMULATED_TEST_STREAM'
  const isHardware = sensorStatus === 'BLE_WEARABLE_DEVICE' || sensorStatus === 'HARDWARE'
  const provenanceLabel = isSimulated ? 'Simulated Stream' : isHardware ? 'Hardware Wearable' : 'Wearable'

  const tsStr = activeWearable?.timestamp
  const parsedTsMs = typeof tsStr === 'string' && tsStr.trim() ? Date.parse(tsStr) : NaN
  const hasValidTimestamp = Number.isFinite(parsedTsMs)
  const recordedAtLabel = hasValidTimestamp ? formatWearableTimestamp(tsStr) : null

  const rawAge = hasValidTimestamp
    ? Math.max(0, Math.floor((nowMs - parsedTsMs) / 1000))
    : (activeWearable?.age_seconds != null && Number.isFinite(Number(activeWearable.age_seconds))
        ? Math.max(0, Number(activeWearable.age_seconds))
        : null)

  const freshnessTimeoutSec =
    Number(activeWearable?.freshness_timeout_sec) > 0
      ? Number(activeWearable.freshness_timeout_sec)
      : WEARABLE_FRESHNESS_TIMEOUT_SEC

  const isStale =
    !hasValidTimestamp ||
    Boolean(activeWearable?.is_stale) ||
    (rawAge != null && rawAge > freshnessTimeoutSec)

  const ageText = formatWearableAge(rawAge)
  const isLiveFresh = Boolean(isRiskOnline && parsedBpm != null && hasValidTimestamp && !isStale)

  if (parsedBpm == null) {
    if (isRiskConnecting) {
      return {
        mode: 'connecting',
        bpm: null,
        wearState,
        sensorStatus,
        isSimulated,
        isHardware,
        isLiveFresh: false,
        isStale: false,
        hasValidTimestamp: false,
        recordedAtLabel: null,
        provenanceLabel,
        valueDisplay: 'Connecting...',
        hintDisplay: 'Establishing biometric stream...',
        showProvenanceBadge: false,
        pulseActive: false,
      }
    }
    if (!isRiskOnline) {
      return {
        mode: 'offline_empty',
        bpm: null,
        wearState,
        sensorStatus,
        isSimulated,
        isHardware,
        isLiveFresh: false,
        isStale: false,
        hasValidTimestamp: false,
        recordedAtLabel: null,
        provenanceLabel,
        valueDisplay: 'Stream Offline',
        hintDisplay: 'Biometric stream disconnected · No recorded reading',
        showProvenanceBadge: false,
        pulseActive: false,
      }
    }
    if (isAwaitingTelemetry) {
      return {
        mode: 'awaiting',
        bpm: null,
        wearState,
        sensorStatus,
        isSimulated,
        isHardware,
        isLiveFresh: false,
        isStale: false,
        hasValidTimestamp: false,
        recordedAtLabel: null,
        provenanceLabel,
        valueDisplay: 'Awaiting Fix',
        hintDisplay: 'Awaiting wearable sensor fix',
        showProvenanceBadge: false,
        pulseActive: false,
      }
    }
    return {
      mode: 'unavailable',
      bpm: null,
      wearState,
      sensorStatus,
      isSimulated,
      isHardware,
      isLiveFresh: false,
      isStale: false,
      hasValidTimestamp: false,
      recordedAtLabel: null,
      provenanceLabel,
      valueDisplay: 'Unavailable',
      hintDisplay: 'No wearable telemetry received',
      showProvenanceBadge: false,
      pulseActive: false,
    }
  }

  // Valid BPM exists: distinguish LIVE fresh stream vs HISTORICAL / LAST RECORDED / STALE
  if (!isRiskOnline) {
    const timeDetail = hasValidTimestamp
      ? `${recordedAtLabel}${ageText && ageText !== 'Fresh' ? ` (${ageText})` : ''}`
      : 'Timestamp unavailable'
    const patternSuffix =
      wearState !== 'OFF_WRIST' && heartRateEvidence?.response_pattern === 'ELEVATED_UNUSUAL_RESTING'
        ? ' · Elevated resting'
        : wearState !== 'OFF_WRIST' && heartRateEvidence?.response_pattern === 'EXERTION_CONCORDANT'
        ? ' · Exertion'
        : ''
    const statusWord = wearState === 'OFF_WRIST' ? 'Off-wrist · Last Recorded' : 'Last Recorded'

    return {
      mode: 'historical',
      bpm: parsedBpm,
      wearState,
      sensorStatus,
      isSimulated,
      isHardware,
      isLiveFresh: false,
      isStale: true,
      hasValidTimestamp,
      recordedAtLabel,
      provenanceLabel,
      valueDisplay: `${parsedBpm} BPM (${statusWord})`,
      hintDisplay: `Last Recorded: ${timeDetail} · ${provenanceLabel}${patternSuffix}`,
      showProvenanceBadge: true,
      pulseActive: false,
    }
  }

  // Live stream connected (`isRiskOnline === true`)
  if (wearState === 'OFF_WRIST') {
    const whenText = ageText || 'Timestamp unavailable'
    return {
      mode: isLiveFresh ? 'live_off_wrist' : 'stale',
      bpm: parsedBpm,
      wearState,
      sensorStatus,
      isSimulated,
      isHardware,
      isLiveFresh,
      isStale,
      hasValidTimestamp,
      recordedAtLabel,
      provenanceLabel,
      valueDisplay: `${parsedBpm} BPM (Off-wrist)`,
      hintDisplay: `Sensor off wrist · Baseline suspended (${whenText}) · ${provenanceLabel}`,
      showProvenanceBadge: true,
      pulseActive: false,
    }
  }

  if (isStale) {
    const timeDetail = hasValidTimestamp
      ? `${recordedAtLabel || ''}${recordedAtLabel && ageText ? ` (${ageText})` : ageText || ''}`
      : 'Timestamp unavailable'
    return {
      mode: 'stale',
      bpm: parsedBpm,
      wearState,
      sensorStatus,
      isSimulated,
      isHardware,
      isLiveFresh: false,
      isStale: true,
      hasValidTimestamp,
      recordedAtLabel,
      provenanceLabel,
      valueDisplay: `${parsedBpm} BPM (Stale)`,
      hintDisplay: `Stale reading · Last Recorded: ${timeDetail} · ${provenanceLabel}`,
      showProvenanceBadge: true,
      pulseActive: false,
    }
  }

  // Fresh live reading on active stream
  const provSuffix = isSimulated ? ' (Simulated)' : isHardware ? ' (Live Hardware)' : ' (Live)'
  const freshAgeText = ageText || 'Fresh'
  let hintDisplay = `Normal baseline (${freshAgeText}) · ${isSimulated ? 'Simulated test stream' : isHardware ? 'Hardware sensor on wrist' : 'Wearable sensor on wrist'}`
  if (heartRateEvidence?.response_pattern === 'ELEVATED_UNUSUAL_RESTING') {
    hintDisplay = `⚠️ Unusual resting elevation (${freshAgeText}) · ${provenanceLabel}`
  } else if (heartRateEvidence?.response_pattern === 'EXERTION_CONCORDANT') {
    hintDisplay = `⚡ Normal physical exertion (${freshAgeText}) · ${provenanceLabel}`
  }

  return {
    mode: 'live',
    bpm: parsedBpm,
    wearState,
    sensorStatus,
    isSimulated,
    isHardware,
    isLiveFresh: true,
    isStale: false,
    hasValidTimestamp,
    recordedAtLabel,
    provenanceLabel,
    valueDisplay: `${parsedBpm} BPM${provSuffix}`,
    hintDisplay,
    showProvenanceBadge: true,
    pulseActive: wearState === 'ON_WRIST',
  }
}
