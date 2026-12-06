/**
 * Shared frontend status normalization for ML shadow-inference evaluations.
 * Aligns UI panels with the 6-state backend EvaluationStatus contract:
 * WINDOW_EVALUATED, CARRIED_FORWARD, ACCUMULATING_WINDOW,
 * INSUFFICIENT_EVIDENCE, DEGRADED_SIGNAL_FALLBACK, and ERROR.
 */

// Mirrors ml.src.heart_rate.DEFAULT_HR_CONFIG.freshness_timeout_sec (60.0s)
export const WEARABLE_FRESHNESS_TIMEOUT_SEC = 60

// Mirrors backend/app/state_machines/geofence_boundary.py DEFAULT_GEOFENCE_CONFIG.max_horizontal_accuracy_m (25.0m)
export const GPS_MAX_HORIZONTAL_ACCURACY_M = 25

export function resolveLocationReliability(record) {
  if (!record) {
    return {
      gpsAccuracy: null,
      isSignalDegraded: false,
      isAccuracyDegraded: false,
      isLocationUnreliable: false,
      geofenceStatus: null,
    }
  }
  const rawAcc =
    record.sensor_metrics?.horizontal_accuracy_m ??
    record.accuracy ??
    record.horizontal_accuracy_m
  const gpsAccuracy =
    rawAcc != null && Number.isFinite(Number(rawAcc)) ? Number(rawAcc) : null
  const pdrTier = record.pdr_tier || record.pdrTier || null
  const signalState = record.signal_state || record.signalState || null
  const geofenceStatus = record.geofence_status || record.geofenceStatus || null
  const mlEvalStatus = record.ml_evaluation?.evaluation_status || null

  const isSignalDegraded = Boolean(
    pdrTier ||
      signalState === 'DEGRADED_SIGNAL' ||
      mlEvalStatus === 'DEGRADED_SIGNAL_FALLBACK'
  )
  const isAccuracyDegraded =
    gpsAccuracy != null && gpsAccuracy > GPS_MAX_HORIZONTAL_ACCURACY_M
  const isLocationUnreliable = Boolean(
    isSignalDegraded ||
      isAccuracyDegraded ||
      geofenceStatus === 'INSUFFICIENT_GPS'
  )
  return {
    gpsAccuracy,
    isSignalDegraded,
    isAccuracyDegraded,
    isLocationUnreliable,
    geofenceStatus,
  }
}

export function formatEvalTimestampShort(isoTs) {
  if (!isoTs) return null
  const parsed = new Date(isoTs)
  if (Number.isNaN(parsed.getTime())) return String(isoTs)
  return parsed.toISOString().replace('T', ' ').slice(0, 19) + 'Z'
}

export function resolveMlEvaluationState(mlEvaluation, { hasLiveConnection = true } = {}) {
  if (!hasLiveConnection) {
    return {
      status: 'AWAITING_STREAM',
      pillClass: 'collecting',
      pillText: 'Awaiting Telemetry',
      title: 'Awaiting live telemetry',
      description: 'Awaiting live telemetry for current connection. Safety cannot be verified from incomplete evidence.',
      isFresh: false,
      isCarriedForward: false,
      hasScore: false,
      evalTimeFormatted: null,
      sourceWindowId: null,
    }
  }

  if (!mlEvaluation) {
    return {
      status: 'UNAVAILABLE',
      pillClass: 'unavailable',
      pillText: 'Unavailable',
      title: 'ML Evaluation Unavailable',
      description: 'Observational signal offline. Operational risk monitoring remains active.',
      isFresh: false,
      isCarriedForward: false,
      hasScore: false,
      evalTimeFormatted: null,
      sourceWindowId: null,
    }
  }

  const engineStatus = mlEvaluation.engine_status || 'ACTIVE'
  const rawEvalStatus = mlEvaluation.evaluation_status
  const evidenceStatus = mlEvaluation.evidence_status
  const sourceWindowId = mlEvaluation.source_window_id || mlEvaluation.window_id || null
  const evalTimeFormatted = formatEvalTimestampShort(
    mlEvaluation.evaluation_timestamp || mlEvaluation.window_end_time
  )

  if (
    rawEvalStatus === 'ERROR' ||
    evidenceStatus === 'ERROR' ||
    (engineStatus !== 'ACTIVE' && engineStatus !== 'INACTIVE')
  ) {
    return {
      status: 'ERROR',
      pillClass: 'unavailable',
      pillText: 'Inference Error',
      title: engineStatus === 'TIMEOUT' ? 'ML Inference Timed Out' : 'ML Inference Failed',
      description: 'Observational ML inference encountered an error or timeout. Operational risk monitoring remains active.',
      isFresh: false,
      isCarriedForward: false,
      hasScore: false,
      evalTimeFormatted: null,
      sourceWindowId: null,
    }
  }

  if (
    rawEvalStatus === 'DEGRADED_SIGNAL_FALLBACK' ||
    evidenceStatus === 'DEGRADED_SIGNAL_FALLBACK' ||
    mlEvaluation.trigger_state?.frozen_reason === 'DEGRADED_SIGNAL_PDR_FALLBACK'
  ) {
    return {
      status: 'DEGRADED_SIGNAL_FALLBACK',
      pillClass: 'collecting',
      pillText: 'Degraded Fallback (PDR)',
      title: 'Degraded Signal Fallback Active',
      description: 'GPS telemetry is degraded; ML outlier scoring is suspended while PDR displacement fallback remains active.',
      isFresh: false,
      isCarriedForward: false,
      hasScore: false,
      evalTimeFormatted: null,
      sourceWindowId: null,
    }
  }

  const isExplicitCarriedForward =
    rawEvalStatus === 'CARRIED_FORWARD' ||
    evidenceStatus === 'CARRIED_FORWARD' ||
    mlEvaluation.is_carried_forward === true

  if (isExplicitCarriedForward) {
    const hasScore = mlEvaluation.calibrated_probability != null
    return {
      status: 'CARRIED_FORWARD',
      pillClass: 'collecting',
      pillText: 'Prior Window (Carried Forward)',
      title: 'Carried-Forward Window Prediction',
      description: evalTimeFormatted
        ? `Displaying previous window evaluation (${evalTimeFormatted}) while accumulating next 120s window.`
        : 'Displaying previous window evaluation while accumulating next 120s window.',
      isFresh: false,
      isCarriedForward: true,
      hasScore,
      evalTimeFormatted,
      sourceWindowId,
    }
  }

  const isExplicitFresh =
    rawEvalStatus === 'WINDOW_EVALUATED' ||
    mlEvaluation.is_fresh_evaluation === true ||
    (!rawEvalStatus && evidenceStatus === 'WINDOW_EVALUATED')

  if (isExplicitFresh && engineStatus === 'ACTIVE' && mlEvaluation.calibrated_probability != null) {
    return {
      status: 'WINDOW_EVALUATED',
      pillClass: 'evaluated',
      pillText: 'Window Evaluated',
      title: 'Current 120s Window Evaluated',
      description: evalTimeFormatted
        ? `Fresh ML outlier evaluation completed at ${evalTimeFormatted}.`
        : 'Fresh ML outlier evaluation completed for current 120s window.',
      isFresh: true,
      isCarriedForward: false,
      hasScore: true,
      evalTimeFormatted,
      sourceWindowId,
    }
  }

  if (
    rawEvalStatus === 'ACCUMULATING_WINDOW' ||
    (!rawEvalStatus && mlEvaluation.trigger_state?.status === 'ACCUMULATING_WINDOW')
  ) {
    return {
      status: 'ACCUMULATING_WINDOW',
      pillClass: 'collecting',
      pillText: 'Collecting Telemetry',
      title: 'Collecting telemetry',
      description: 'Accumulating 120s window telemetry. No ML prediction has completed yet for this window.',
      isFresh: false,
      isCarriedForward: false,
      hasScore: false,
      evalTimeFormatted: null,
      sourceWindowId: null,
    }
  }

  return {
    status: 'INSUFFICIENT_EVIDENCE',
    pillClass: 'collecting',
    pillText: 'Insufficient Evidence',
    title: 'Insufficient Evidence',
    description: 'Telemetry lacked sufficient kinematic movement, valid coordinates, or window span for ML evaluation.',
    isFresh: false,
    isCarriedForward: false,
    hasScore: false,
    evalTimeFormatted: null,
    sourceWindowId: null,
  }
}

export function formatMlEvalTableCell(mlEvaluation) {
  if (!mlEvaluation) return '-'
  const resolved = resolveMlEvaluationState(mlEvaluation, { hasLiveConnection: true })
  if (resolved.hasScore && mlEvaluation.calibrated_probability != null) {
    const pct = `${(Number(mlEvaluation.calibrated_probability) * 100).toFixed(1)}%`
    return resolved.isCarriedForward ? `${pct} (prior)` : pct
  }
  switch (resolved.status) {
    case 'ACCUMULATING_WINDOW':
      return 'Collecting'
    case 'INSUFFICIENT_EVIDENCE':
      return 'Insufficient'
    case 'DEGRADED_SIGNAL_FALLBACK':
      return 'Degraded (PDR)'
    case 'ERROR':
      return 'Error'
    default:
      return '-'
  }
}
