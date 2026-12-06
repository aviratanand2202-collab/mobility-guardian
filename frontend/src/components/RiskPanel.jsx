import React from 'react'
import RiskInterpretationPanel from './technical/RiskInterpretationPanel'
import { resolveMlEvaluationState, WEARABLE_FRESHNESS_TIMEOUT_SEC } from './mlEvaluationStatus'

export default function RiskPanel({
  currentRisk,
  historyEntries = [],
  alertMessages = [],
  isConnected = false,
  trailMetadata = [],
  userId = null,
  isRunCompleted = false,
  runStatus = null,
  latestWearable = null,
}) {
  // Derive effective risk evaluation: prefer live WebSocket currentRisk;
  // fall back to the most recent record from historyEntries when connected with existing history
  const safeHistory = Array.isArray(historyEntries) ? historyEntries : []
  const latestHistory = safeHistory.length > 0
    ? safeHistory[safeHistory.length - 1]
    : null

  // Determine if live score is a valid finite number
  const isLiveScoreValid =
    currentRisk?.risk_score != null &&
    typeof currentRisk.risk_score !== 'boolean' &&
    currentRisk.risk_score !== '' &&
    Number.isFinite(Number(currentRisk.risk_score))

  // Determine effective risk record:
  // Prefer live currentRisk when it contains a valid score; otherwise fall back to latest accepted history
  const effectiveRisk = isLiveScoreValid ? currentRisk : (latestHistory || currentRisk)

  // Derive active wearable biometrics reading & provenance
  const activeWearable = latestWearable || effectiveRisk?.wearable_metrics || null
  const heartRateBpm =
    activeWearable?.heart_rate_bpm != null && Number.isFinite(Number(activeWearable.heart_rate_bpm))
      ? Number(activeWearable.heart_rate_bpm)
      : null
  const wearState = activeWearable?.wear_state || 'UNKNOWN'
  const hrEvidence = activeWearable?.evidence || effectiveRisk?.ml_evaluation?.heart_rate_evidence || null
  const wearableTsMs = activeWearable?.timestamp ? Date.parse(activeWearable.timestamp) : NaN
  const wearableAgeSec = Number.isFinite(wearableTsMs)
    ? Math.max(0, Math.floor((Date.now() - wearableTsMs) / 1000))
    : (activeWearable?.age_seconds != null ? Number(activeWearable.age_seconds) : null)
  const freshnessTimeoutSec =
    Number(activeWearable?.freshness_timeout_sec) > 0
      ? Number(activeWearable.freshness_timeout_sec)
      : WEARABLE_FRESHNESS_TIMEOUT_SEC
  const isHrStale =
    Boolean(activeWearable?.is_stale) ||
    (wearableAgeSec != null && wearableAgeSec > freshnessTimeoutSec)
  const sensorStatus = activeWearable?.sensor_status || 'UNKNOWN'
  const isSimulated =
    sensorStatus === 'SIMULATED_TEST_STREAM' ||
    (Boolean(activeWearable?.evidence?.disclaimer) && !sensorStatus.includes('BLE'))
  const isHardware =
    sensorStatus === 'BLE_WEARABLE_DEVICE' ||
    sensorStatus === 'HARDWARE'
  const provenanceLabel = isSimulated
    ? 'Simulated Stream'
    : isHardware
    ? 'Hardware BLE Device'
    : sensorStatus !== 'UNKNOWN'
    ? `Wearable (${sensorStatus})`
    : 'Wearable (Unverified)'

  const riskTier = effectiveRisk?.risk_tier || 'QUIESCENT'
  const riskScoreRaw = effectiveRisk?.risk_score
  const hasValidScore =
    riskScoreRaw != null &&
    typeof riskScoreRaw !== 'boolean' &&
    riskScoreRaw !== '' &&
    Number.isFinite(Number(riskScoreRaw))
  const riskScore = hasValidScore ? Number(riskScoreRaw) : null

  const pollingMode = effectiveRisk?.polling_instruction?.mode || 'CONTINUOUS'
  const pollingTier = effectiveRisk?.polling_tier != null ? effectiveRisk.polling_tier : '-'
  const leadTimeSec = effectiveRisk?.predicted_lead_time_sec

  // Extract explainability top features
  const topFeatures = effectiveRisk?.explainability?.top_features || []

  // Derive observational shadow ML evaluation:
  // Prefer live WebSocket currentRisk.ml_evaluation; when currentRisk is present,
  // do not fall back to previous windows or history entries (strictly prevents stale carry-over).
  const mlEvaluation = currentRisk ? currentRisk.ml_evaluation : latestHistory?.ml_evaluation

  // Prepare trend data: take the most recent 15 points (oldest first -> newest last),
  // plus include currentRisk only when strictly newer (never duplicating or regressing timestamps)
  const points = [...safeHistory].slice(-15)
  if (currentRisk && isLiveScoreValid) {
    const lastHistTs = points.length > 0 && points[points.length - 1].timestamp
      ? Date.parse(points[points.length - 1].timestamp)
      : NaN
    const liveTs = currentRisk.timestamp ? Date.parse(currentRisk.timestamp) : NaN
    const isNewerThanLast =
      points.length === 0 ||
      !Number.isFinite(lastHistTs) ||
      (Number.isFinite(liveTs) && liveTs > lastHistTs)
    if (isNewerThanLast) {
      points.push({
        timestamp: currentRisk.timestamp,
        risk_score: Number(currentRisk.risk_score),
        risk_tier: currentRisk.risk_tier,
      })
    }
  }
  const trendPoints = points.slice(-15)

  // SVG Trendline calculations
  const svgWidth = 320
  const svgHeight = 90
  const padLeft = 24
  const padRight = 10
  const padTop = 10
  const padBottom = 16
  const plotW = svgWidth - padLeft - padRight
  const plotH = svgHeight - padTop - padBottom

  const getY = (score) => {
    const num = Number(score)
    const clamped = Math.max(0, Math.min(100, Number.isFinite(num) ? num : 0))
    return padTop + plotH - (clamped / 100) * plotH
  }

  const getX = (index, total) => {
    if (total <= 1) return padLeft + plotW / 2
    return padLeft + (index / (total - 1)) * plotW
  }

  const polylineCoords = trendPoints.map((p, idx) => {
    const x = getX(idx, trendPoints.length)
    const y = getY(p.risk_score)
    return `${x.toFixed(1)},${y.toFixed(1)}`
  }).join(' ')

  return (
    <div className="panel risk-panel-container">
      <div className="panel-header">
        <h2 className="panel-title">Risk Engine &amp; Explainability</h2>
        <span className={`tier-badge tier-${riskTier}`}>
          {riskTier}
        </span>
      </div>

      {/* Prominent Score Card */}
      <div className="risk-metric-card">
        <div className="metric-score-block">
          <div className="metric-label">Current Risk Score</div>
          <div className="metric-value-row">
            {hasValidScore ? (
              <>
                <span className={`metric-value tier-text-${riskTier}`}>
                  {riskScore.toFixed(1)}
                </span>
                <span className="metric-scale">/ 100</span>
              </>
            ) : (
              <>
                <span
                  className="metric-value metric-placeholder"
                  style={{ fontWeight: 500, color: '#9ca3af', letterSpacing: '2px' }}
                >
                  --
                </span>
                <span className="metric-scale">/ 100</span>
              </>
            )}
          </div>
          {leadTimeSec != null && (
            <div className="lead-time-notice">
              Est. Breach Lead Time: <strong>{leadTimeSec}s</strong>
            </div>
          )}
        </div>

        <div className="metric-details-block">
          <div className="detail-item">
            <span className="detail-label">Polling Mode:</span>
            <span className="detail-val mono">{pollingMode}</span>
          </div>
          <div className="detail-item">
            <span className="detail-label">Polling Tier:</span>
            <span className="detail-val mono">Tier {pollingTier}</span>
          </div>
          <div className="detail-item">
            <span className="detail-label">Battery Override:</span>
            <span className="detail-val mono">{effectiveRisk?.battery_override_active ? 'Active' : 'Normal'}</span>
          </div>
        </div>
      </div>

      {/* Lightweight SVG Trend Line Chart */}
      <div className="trend-chart-section">
        <div className="section-label">
          <span>Risk Score Trend (Last {trendPoints.length} Points)</span>
          {trendPoints.length > 0 && (
            <span className="mono" style={{ fontSize: '11px', color: '#6b7280' }}>
              Latest: {
                trendPoints[trendPoints.length - 1].risk_score != null &&
                Number.isFinite(Number(trendPoints[trendPoints.length - 1].risk_score))
                  ? Number(trendPoints[trendPoints.length - 1].risk_score).toFixed(1)
                  : '-'
              }
            </span>
          )}
        </div>

        {trendPoints.length === 0 ? (
          <div className="chart-empty">No score points recorded yet.</div>
        ) : (
          <div className="svg-container">
            <svg
              viewBox={`0 0 ${svgWidth} ${svgHeight}`}
              className="trend-svg"
              preserveAspectRatio="none"
            >
              {/* Reference Threshold Lines */}
              {/* Tier 1: 35 (NORMAL_TRANSIT) */}
              <line
                x1={padLeft}
                y1={getY(35)}
                x2={svgWidth - padRight}
                y2={getY(35)}
                stroke="#16a34a"
                strokeWidth="1"
                strokeDasharray="2,3"
                opacity="0.4"
              />
              <text x="2" y={getY(35) + 3} fontSize="8" fill="#16a34a" opacity="0.8">35</text>

              {/* Tier 2: 65 (SUSPICIOUS) */}
              <line
                x1={padLeft}
                y1={getY(65)}
                x2={svgWidth - padRight}
                y2={getY(65)}
                stroke="#ea580c"
                strokeWidth="1"
                strokeDasharray="2,3"
                opacity="0.4"
              />
              <text x="2" y={getY(65) + 3} fontSize="8" fill="#ea580c" opacity="0.8">65</text>

              {/* Tier 3: 85 (CRITICAL) */}
              <line
                x1={padLeft}
                y1={getY(85)}
                x2={svgWidth - padRight}
                y2={getY(85)}
                stroke="#dc2626"
                strokeWidth="1"
                strokeDasharray="2,3"
                opacity="0.4"
              />
              <text x="2" y={getY(85) + 3} fontSize="8" fill="#dc2626" opacity="0.8">85</text>

              {/* Polyline Path */}
              {trendPoints.length > 1 && (
                <polyline
                  fill="none"
                  stroke="#2563eb"
                  strokeWidth="2.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  points={polylineCoords}
                />
              )}

              {/* Data Point Circles */}
              {trendPoints.map((p, idx) => {
                const cx = getX(idx, trendPoints.length)
                const cy = getY(p.risk_score)
                const isLatest = idx === trendPoints.length - 1
                return (
                  <circle
                    key={idx}
                    cx={cx}
                    cy={cy}
                    r={isLatest ? 4 : 2.5}
                    fill={isLatest ? '#dc2626' : '#2563eb'}
                    stroke="#ffffff"
                    strokeWidth={isLatest ? 1.5 : 1}
                  />
                )
              })}
            </svg>
          </div>
        )}
      </div>

      {/* Observational Shadow ML Evaluation Display (rendered only when ml_evaluation is present) */}
      {mlEvaluation != null && (() => {
        const mlState = resolveMlEvaluationState(mlEvaluation, { hasLiveConnection: Boolean(currentRisk) })
        return (
        <div className="ml-evaluation-card" data-testid="ml-evaluation-card">
          <div className="ml-eval-header">
            <span className="ml-eval-title">
              <span aria-hidden="true">🔬</span> Observational ML Evaluation (Shadow Mode)
            </span>
            <span
              className={`ml-eval-pill ml-eval-pill-${mlState.pillClass}`}
              data-testid="ml-eval-status-pill"
            >
              {mlState.pillText}
            </span>
          </div>

          <div className="ml-eval-body">
            {mlState.hasScore ? (
              <div className="ml-eval-metric">
                <div className="ml-eval-metric-val" data-testid="ml-eval-probability">
                  {(mlEvaluation.calibrated_probability * 100).toFixed(1)}%
                </div>
                <div className="ml-eval-metric-label">
                  {mlState.isCarriedForward
                    ? `Prior Window Prediction${mlState.evalTimeFormatted ? ` (${mlState.evalTimeFormatted})` : ''} — Accumulating Next`
                    : 'Kinematic Outlier Probability (120s Window)'}
                </div>
              </div>
            ) : (
              <div className="ml-eval-status-block">
                <div
                  className="ml-eval-status-msg"
                  data-testid={mlState.status === 'ERROR' || mlState.status === 'UNAVAILABLE' ? 'ml-eval-unavailable-msg' : 'ml-eval-insufficient-msg'}
                >
                  {mlState.title}
                </div>
                <div className="ml-eval-status-desc">
                  {mlState.description}
                </div>
              </div>
            )}

            {mlState.hasScore && (
              <div className="ml-eval-meta-block">
                {mlEvaluation.decision_state && (
                  <div className="detail-item">
                    <span className="detail-label">Decision:</span>
                    <span className="detail-val mono">{mlEvaluation.decision_state}</span>
                  </div>
                )}
                {mlEvaluation.raw_probability != null && (
                  <div className="detail-item">
                    <span className="detail-label">Raw Prob:</span>
                    <span className="detail-val mono">{(mlEvaluation.raw_probability * 100).toFixed(1)}%</span>
                  </div>
                )}
                {mlState.isCarriedForward && mlState.sourceWindowId && (
                  <div className="detail-item">
                    <span className="detail-label">Source Window:</span>
                    <span className="detail-val mono">{mlState.sourceWindowId}</span>
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="ml-eval-disclaimer">
            Observational ML evaluation only — not a clinical prediction, diagnosis, or operational safety decision.
          </div>
        </div>
        )
      })()}

      {/* Patient Heartbeat & Wearable Biometrics */}
      <div className="biometrics-card" data-testid="biometrics-card">
        <div className="biometrics-header">
          <span className="biometrics-title">
            <span className="heartbeat-pulsing" aria-hidden="true">❤️</span> Patient Heartbeat &amp; Biometrics
            <span
              className="provenance-badge"
              style={{
                fontSize: '10px',
                fontWeight: 700,
                textTransform: 'uppercase',
                padding: '1px 5px',
                borderRadius: '4px',
                marginLeft: '6px',
                background: isSimulated ? '#fef3c7' : isHardware ? '#dcfce7' : '#f1f5f9',
                color: isSimulated ? '#b45309' : isHardware ? '#15803d' : '#64748b',
                border: `1px solid ${isSimulated ? '#fde68a' : isHardware ? '#bbf7d0' : '#cbd5e1'}`,
              }}
            >
              {isSimulated ? '[Simulated]' : isHardware ? '[Hardware]' : '[Unverified]'}
            </span>
          </span>
          <span
            className={`biometrics-pill ${
              wearState === 'ON_WRIST'
                ? isHrStale ? 'biometrics-pill-stale' : 'biometrics-pill-active'
                : wearState === 'OFF_WRIST'
                ? 'biometrics-pill-offwrist'
                : 'biometrics-pill-unknown'
            }`}
          >
            {wearState === 'ON_WRIST'
              ? isHrStale ? 'Stale Signal (>60s)' : 'On Wrist'
              : wearState === 'OFF_WRIST'
              ? 'Off Wrist'
              : 'Sensor Inactive'}
          </span>
        </div>

        <div className="biometrics-body">
          <div className="biometrics-metric">
            <div className="biometrics-bpm-row">
              <span className="biometrics-bpm-val">
                {heartRateBpm != null ? heartRateBpm : '--'}
              </span>
              <span className="biometrics-bpm-unit">BPM</span>
            </div>
            <div className="biometrics-bpm-hint">
              {heartRateBpm == null
                ? 'No wearable telemetry received'
                : wearState !== 'ON_WRIST'
                ? 'Device removed from wrist'
                : isHrStale
                ? 'Reading is stale (> 60s)'
                : hrEvidence?.response_pattern === 'ELEVATED_UNUSUAL_RESTING'
                ? '⚠️ Unusual resting elevation'
                : hrEvidence?.response_pattern === 'EXERTION_CONCORDANT'
                ? '⚡ Exertion concordant'
                : 'Normal resting baseline'}
            </div>
          </div>

          <div className="biometrics-details-block">
            <div className="detail-item">
              <span className="detail-label">Data Provenance:</span>
              <span className="detail-val mono" style={{ color: isSimulated ? '#b45309' : isHardware ? '#15803d' : '#64748b', fontWeight: 600 }}>
                {provenanceLabel}
              </span>
            </div>
            <div className="detail-item">
              <span className="detail-label">Wear State:</span>
              <span className="detail-val mono">{wearState}</span>
            </div>
            {hrEvidence?.baseline_mean_bpm != null && (
              <div className="detail-item">
                <span className="detail-label">Baseline Mean:</span>
                <span className="detail-val mono">{hrEvidence.baseline_mean_bpm} BPM</span>
              </div>
            )}
            {hrEvidence?.z_score != null && (
              <div className="detail-item">
                <span className="detail-label">Z-Score:</span>
                <span className="detail-val mono">
                  {hrEvidence.z_score > 0 ? `+${hrEvidence.z_score.toFixed(2)}` : hrEvidence.z_score.toFixed(2)}
                </span>
              </div>
            )}
            <div className="detail-item">
              <span className="detail-label">Sensor Status:</span>
              <span className="detail-val mono">{activeWearable?.sensor_status || 'NOMINAL'}</span>
            </div>
          </div>
        </div>

        <div className="biometrics-disclaimer">
          Associational wearable biometrics. Non-clinical monitoring only. Missing or normal heart rate never suppresses mobility alerts.
        </div>
      </div>

      {/* TreeSHAP Explainability Top Features */}
      <div className="explainability-section">
        <div className="section-label">Kinematic Explainability (TreeSHAP)</div>
        {topFeatures.length === 0 ? (
          <div className="features-empty">
            No anomalous kinematic patterns flagged for this window.
          </div>
        ) : (
          <div className="features-list">
            {topFeatures.map((feat, idx) => (
              <div key={idx} className="feature-item">
                <div className="feature-header">
                  <span className="feature-text">{feat.human_readable}</span>
                  <span className="feature-shap mono">
                    SHAP: {feat.shap_value > 0 ? `+${feat.shap_value.toFixed(2)}` : feat.shap_value.toFixed(2)}
                  </span>
                </div>
                <div className="feature-raw mono">{feat.feature}</div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Risk Interpretation & Decision Rationale Panel */}
      <RiskInterpretationPanel
        currentRisk={currentRisk}
        effectiveRisk={effectiveRisk}
        historyEntries={safeHistory}
        alertMessages={alertMessages}
        isConnected={isConnected}
        trailMetadata={trailMetadata}
        userId={userId}
        isRunCompleted={isRunCompleted}
        runStatus={runStatus}
      />
    </div>
  )
}
