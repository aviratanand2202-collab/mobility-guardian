import React, { useState, useEffect } from 'react'

function getRelativeTime(timestamp, currentTime) {
  if (!timestamp) return '-'
  try {
    const diffMs = currentTime - new Date(timestamp).getTime()
    const diffSec = Math.max(0, Math.floor(diffMs / 1000))
    if (diffSec < 60) return `${diffSec}s ago`
    const diffMin = Math.floor(diffSec / 60)
    if (diffMin < 60) return `${diffMin}m ago`
    const diffHours = Math.floor(diffMin / 60)
    return `${diffHours}h ago`
  } catch {
    return timestamp
  }
}

export default function AlertPanel({
  alerts = [],
  onAlertUpdate,
  userId = '',
  isLoading = false,
  error = null,
  safeZones = [],
}) {
  const [now, setNow] = useState(Date.now())
  const [dismissingIds, setDismissingIds] = useState(new Set())
  const [acknowledgingIds, setAcknowledgingIds] = useState(new Set())
  const [escalatingIds, setEscalatingIds] = useState(new Set())
  const [dismissErrors, setDismissErrors] = useState({})
  const [recalibrationPrompt, setRecalibrationPrompt] = useState(null)
  const [statusFilter, setStatusFilter] = useState('all')

  // Update relative timestamps every second
  useEffect(() => {
    const interval = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(interval)
  }, [])

  const isActionBusy = (alertId) =>
    acknowledgingIds.has(alertId) || escalatingIds.has(alertId) || dismissingIds.has(alertId)

  const handleAcknowledge = async (alert) => {
    const alertId = alert.alert_id
    if (!alertId || isActionBusy(alertId)) return
    setDismissErrors((prev) => {
      const next = { ...prev }
      delete next[alertId]
      return next
    })
    const previousStatus = alert.status
    setAcknowledgingIds((prev) => new Set(prev).add(alertId))
    if (onAlertUpdate) {
      onAlertUpdate(alertId, { status: 'ACKNOWLEDGED', isOptimistic: true })
    }
    try {
      const res = await fetch(`/api/alerts/${alertId}/acknowledge`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}: ${res.statusText}`)
      if (onAlertUpdate) {
        onAlertUpdate(alertId, {
          status: data.alert?.status || 'ACKNOWLEDGED',
          acknowledged_at: data.acknowledged_at ?? data.alert?.acknowledged_at ?? null,
          acknowledged_by: data.acknowledged_by ?? data.alert?.acknowledged_by ?? null,
          isOptimistic: false,
        })
      }
    } catch (err) {
      if (onAlertUpdate) {
        onAlertUpdate(alertId, { status: previousStatus, isOptimistic: false })
      }
      setDismissErrors((prev) => ({
        ...prev,
        [alertId]: `Acknowledge failed (${err.message}). State reverted to ${previousStatus}.`,
      }))
    } finally {
      setAcknowledgingIds((prev) => {
        const next = new Set(prev)
        next.delete(alertId)
        return next
      })
    }
  }

  const handleEscalate = async (alert) => {
    const alertId = alert.alert_id
    if (!alertId || isActionBusy(alertId)) return
    setDismissErrors((prev) => {
      const next = { ...prev }
      delete next[alertId]
      return next
    })
    const previousStatus = alert.status
    const previousTier = alert.alert_tier
    setEscalatingIds((prev) => new Set(prev).add(alertId))
    if (onAlertUpdate) {
      onAlertUpdate(alertId, { status: 'ESCALATED', alert_tier: 3, isOptimistic: true })
    }
    try {
      const res = await fetch(`/api/alerts/${alertId}/escalate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}: ${res.statusText}`)
      if (onAlertUpdate) {
        onAlertUpdate(alertId, {
          status: data.alert?.status || 'ESCALATED',
          alert_tier: data.alert?.alert_tier || 3,
          escalated_at: data.escalated_at ?? data.alert?.escalated_at ?? null,
          escalated_by: data.escalated_by ?? data.alert?.escalated_by ?? null,
          escalated_to: Array.isArray(data.escalated_to) ? data.escalated_to : [],
          isOptimistic: false,
        })
      }
    } catch (err) {
      if (onAlertUpdate) {
        onAlertUpdate(alertId, { status: previousStatus, alert_tier: previousTier, isOptimistic: false })
      }
      setDismissErrors((prev) => ({
        ...prev,
        [alertId]: `Escalation failed (${err.message}). State reverted to ${previousStatus}.`,
      }))
    } finally {
      setEscalatingIds((prev) => {
        const next = new Set(prev)
        next.delete(alertId)
        return next
      })
    }
  }

  const handleDismiss = async (alert) => {
    const alertId = alert.alert_id
    if (!alertId || isActionBusy(alertId)) return

    // Clear previous error for this alert
    setDismissErrors((prev) => {
      const next = { ...prev }
      delete next[alertId]
      return next
    })

    // Capture previous state snapshot for explicit rollback
    const previousStatus = alert.status
    const previousMultiplier = alert.sensitivity_multiplier

    // Mark as in-flight
    setDismissingIds((prev) => new Set(prev).add(alertId))

    // 1. Optimistic UI update: immediately show DISMISSED_SAFE
    if (onAlertUpdate) {
      onAlertUpdate(alertId, {
        status: 'DISMISSED_SAFE',
        isOptimistic: true,
      })
    }

    try {
      const res = await fetch(`/api/alerts/${alertId}/dismiss`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      })

      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}: ${res.statusText}`)
      }

      // Case A: 4th dismissal requiring formal recalibration
      if (data.status === 'recalibration_required') {
        // Rollback optimistic dismiss since alert wasn't dismissed
        if (onAlertUpdate) {
          onAlertUpdate(alertId, {
            status: previousStatus,
            isOptimistic: false,
          })
        }
        // Trigger recalibration prompt modal/banner
        setRecalibrationPrompt({
          alertId,
          gridCellId: alert.grid_cell_id,
          message: data.message || 'Routine change detected. Add this route to the Safe Mobility Profile permanently?',
        })
        return
      }

      // Case B: Normal dismissal with Stage 4 suppression multiplier
      if (onAlertUpdate) {
        onAlertUpdate(alertId, {
          status: 'DISMISSED_SAFE',
          sensitivity_multiplier: data.cell_sensitivity_multiplier,
          dismissal_count: data.dismissal_count_in_window,
          isOptimistic: false,
        })
      }
    } catch (err) {
      console.error(`Failed to dismiss alert ${alertId}:`, err)
      // 2. Explicit Rollback on failure: revert to previous status
      if (onAlertUpdate) {
        onAlertUpdate(alertId, {
          status: previousStatus,
          sensitivity_multiplier: previousMultiplier,
          isOptimistic: false,
        })
      }
      setDismissErrors((prev) => ({
        ...prev,
        [alertId]: `Dismissal failed (${err.message}). State reverted to ${previousStatus}.`,
      }))
    } finally {
      setDismissingIds((prev) => {
        const next = new Set(prev)
        next.delete(alertId)
        return next
      })
    }
  }

  const handleRecalibrationAnswer = (choice) => {
    if (choice === 'Yes') {
      console.info(
        `[Safe Mobility Profile] Caregiver accepted permanent safe-zone recalibration for cell ${recalibrationPrompt?.gridCellId}. Note: Backend endpoint for profile update is pending future stage.`
      )
    }
    setRecalibrationPrompt(null)
  }

  const safeAlerts = Array.isArray(alerts) ? alerts : []
  const filteredAlerts =
    statusFilter === 'active'
      ? safeAlerts.filter((a) => a.status === 'PENDING' || a.status === 'ACKNOWLEDGED' || a.status === 'ESCALATED')
      : statusFilter === 'history'
      ? safeAlerts.filter((a) => a.status === 'DISMISSED_SAFE' || a.status === 'AUTO_RESOLVED')
      : safeAlerts

  return (
    <div className="panel alert-panel-container" role="region" aria-label="Active Alerts">
      <div className="panel-header">
        <div className="alert-header-title-row">
          <h2 className="panel-title">Active Alerts &amp; Safety Events</h2>
          <span className="badge-count">
            {safeAlerts.length} alert{safeAlerts.length === 1 ? '' : 's'}
          </span>
        </div>
        <div className="alert-filter-tabs" role="tablist" aria-label="Filter safety events">
          <button
            type="button"
            className={`alert-filter-tab ${statusFilter === 'all' ? 'active' : ''}`}
            onClick={() => setStatusFilter('all')}
          >
            All
          </button>
          <button
            type="button"
            className={`alert-filter-tab ${statusFilter === 'active' ? 'active' : ''}`}
            onClick={() => setStatusFilter('active')}
          >
            Active
          </button>
          <button
            type="button"
            className={`alert-filter-tab ${statusFilter === 'history' ? 'active' : ''}`}
            onClick={() => setStatusFilter('history')}
          >
            History
          </button>
        </div>
      </div>

      {/* Recalibration Prompt Banner (4th dismissal flow) */}
      {recalibrationPrompt && (
        <div className="recalibration-banner">
          <div className="recalibration-title">
            ⚠️ Safe Mobility Profile Recalibration
          </div>
          <div className="recalibration-message">
            {recalibrationPrompt.message}
          </div>
          <div className="recalibration-subtext mono">
            Target H3 Cell: {recalibrationPrompt.gridCellId}
          </div>
          <div className="recalibration-actions">
            <button
              className="btn btn-primary"
              style={{ padding: '6px 14px', fontSize: '13px' }}
              onClick={() => handleRecalibrationAnswer('Yes')}
            >
              Yes, Add Permanently
            </button>
            <button
              className="btn btn-secondary"
              style={{ padding: '6px 14px', fontSize: '13px' }}
              onClick={() => handleRecalibrationAnswer('No')}
            >
              No, Dismiss Prompt
            </button>
          </div>
        </div>
      )}

      {/* Loading state */}
      {isLoading && safeAlerts.length === 0 && (
        <div className="empty-state">
          Loading active alerts for patient {userId || '...' }...
        </div>
      )}

      {/* Error state */}
      {error && safeAlerts.length === 0 && (
        <div className="empty-state" style={{ color: '#b91c1c' }}>
          Failed to load alerts: {error}
        </div>
      )}

      {/* Empty state */}
      {!isLoading && !error && safeAlerts.length === 0 && (
        <div className="empty-state">
          No active alerts for patient &ldquo;{userId || 'this patient'}&rdquo;. All spatial movements, geofences, and accompaniment statuses are within normal parameters.
        </div>
      )}

      {/* Alerts list */}
      {safeAlerts.length > 0 && (
        <div className="alerts-list">
          {filteredAlerts.length === 0 ? (
            <div className="empty-state">No alerts match the selected filter.</div>
          ) : filteredAlerts.map((alert) => {
            const isDismissing = dismissingIds.has(alert.alert_id)
            const isAcknowledging = acknowledgingIds.has(alert.alert_id)
            const isEscalating = escalatingIds.has(alert.alert_id)
            const isBusy = isDismissing || isAcknowledging || isEscalating
            const isRecalibrating = recalibrationPrompt?.alertId === alert.alert_id
            const errorMsg = dismissErrors[alert.alert_id]
            const isPending = alert.status === 'PENDING'
            const isAcknowledged = alert.status === 'ACKNOWLEDGED'
            const isEscalated = alert.status === 'ESCALATED'
            const isActionable = isPending || isAcknowledged || isEscalated
            const isDismissed = alert.status === 'DISMISSED_SAFE'
            const isAutoResolved = alert.status === 'AUTO_RESOLVED'
            const isSos = alert.zone_id === 'sos_emergency'
            const isGroupSeparation = alert.zone_id === 'group_separation'
            const isLoop = alert.zone_id === 'loop_detection'
            const isBehavioral = alert.zone_id === 'behavioral_escalation'
            const isGpsDegradation = alert.zone_id === 'gps_degradation'
            const isTelemetrySilence = alert.zone_id === 'telemetry_silence'
            const isSafeZoneDeparture = Boolean(alert.zone_id && alert.zone_id.startsWith('zone_'))
            const matchedZone = isSafeZoneDeparture
              ? safeZones.find((z) => z.zone_id === alert.zone_id)
              : null
            const zoneName = matchedZone?.name || 'Home Safe Zone'

            const alertTitle = isSos
              ? '🆘 Emergency SOS Triggered'
              : isGroupSeparation
              ? '👥 Group Separation Alert'
              : isLoop
              ? '🔄 Repetitive Looping Outlier'
              : isBehavioral
              ? '⚠️ Behavioral Trajectory Escalation'
              : isGpsDegradation
              ? '🛰️ Prolonged GPS Signal Loss / Blind Spot'
              : isTelemetrySilence
              ? '📡 Telemetry Signal Lost (Monitoring Interrupted)'
              : isSafeZoneDeparture
              ? `🛡️ Safe Zone Departure (${zoneName})`
              : '📍 Spatial Boundary Deviation'

            return (
              <div
                key={alert.alert_id}
                className={`alert-card tier-border-${alert.alert_tier}`}
              >
                <div className="alert-card-header">
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <span className={`alert-tier-pill tier-${alert.alert_tier === 2 ? 'SUSPICIOUS' : 'CRITICAL'}`}>
                      {alert.alert_tier === 3 ? '🚨 CRITICAL (Tier 3)' : '⚠️ SUSPICIOUS (Tier 2)'}
                    </span>
                    <span className="alert-status-text">
                      <strong>{alert.status}</strong>
                    </span>
                  </div>
                  <span
                    className="alert-time-text"
                    title={alert.timestamp ? new Date(alert.timestamp).toLocaleString() : ''}
                  >
                    {getRelativeTime(alert.timestamp, now)}
                  </span>
                </div>

                <div className="alert-card-body">
                  <div className="alert-info-row">
                    <span className="alert-label">Alert Type:</span>
                    <span className="alert-val" style={{ fontWeight: 600 }}>{alertTitle}</span>
                  </div>
                  <div className="alert-info-row">
                    <span className="alert-label">Patient ID:</span>
                    <span className="mono alert-val">{alert.user_id || userId}</span>
                  </div>
                  {isSafeZoneDeparture && (
                    <div className="alert-info-row">
                      <span className="alert-label">Boundary Event:</span>
                      <span className="alert-val" style={{ color: '#b91c1c', fontWeight: 600 }}>
                        Home geofence exit confirmed ({zoneName})
                      </span>
                    </div>
                  )}
                  {isBehavioral && (
                    <div className="alert-info-row">
                      <span className="alert-label">Escalation Evidence:</span>
                      <span className="alert-val" style={{ color: '#b45309', fontWeight: 600 }}>
                        Sustained anomalous movement pattern outside safe context
                      </span>
                    </div>
                  )}
                  {isGroupSeparation && (
                    <div className="alert-info-row">
                      <span className="alert-label">Companion Association:</span>
                      <span className="alert-val" style={{ color: '#0369a1' }}>
                        Authorized Companion (Separation Persistence Confirmed)
                      </span>
                    </div>
                  )}
                  <div className="alert-info-row">
                    <span className="alert-label">H3 Grid Cell:</span>
                    <span className="mono alert-val">{alert.grid_cell_id}</span>
                  </div>
                  <div className="alert-info-row">
                    <span className="alert-label">Alert ID:</span>
                    <span className="mono alert-val" style={{ fontSize: '11px' }}>
                      {alert.alert_id}
                    </span>
                  </div>

                  {/* Physiological Corroboration for Group Separation */}
                  {isGroupSeparation && alert.alert_tier === 3 && (
                    <div className="suppression-pill" style={{ backgroundColor: 'rgba(239, 68, 68, 0.1)', borderColor: 'rgba(239, 68, 68, 0.3)', color: '#b91c1c' }}>
                      💓 Physiological Arousal: Elevated heart rate corroborated relative to personal empirical baseline.
                    </div>
                  )}

                  {/* Suppression Multiplier Indicator */}
                  {(() => {
                    const dismissalCount = alert.dismissal_count ?? alert.dismissal_count_in_window ?? alert.dismissal?.dismissal_count_in_window
                    const sensitivityMultiplier = alert.sensitivity_multiplier ?? (dismissalCount != null ? 1.0 - Math.min(0.30, 0.10 * dismissalCount) : null)
                    if (sensitivityMultiplier == null) return null
                    return (
                      <div className="suppression-pill">
                        🛡️ Suppression Applied: <strong>{sensitivityMultiplier.toFixed(2)}x</strong> multiplier
                        {dismissalCount != null && (
                          <span> (Dismissal #{dismissalCount})</span>
                        )}
                      </div>
                    )
                  })()}

                  {isEscalated && Array.isArray(alert.escalated_to) && alert.escalated_to.length > 0 && (
                    <div className="suppression-pill" style={{ backgroundColor: 'rgba(220, 38, 38, 0.08)', borderColor: 'rgba(220, 38, 38, 0.3)', color: '#b91c1c' }}>
                      📣 Escalated to: {alert.escalated_to.map((t) => t.display_name || t.caregiver_id).join(', ')}
                    </div>
                  )}

                  {errorMsg && (
                    <div className="alert-error-banner">
                      {errorMsg}
                    </div>
                  )}
                </div>

                <div className="alert-card-footer">
                  {isActionable ? (
                    <div className="alert-action-buttons-group">
                      {isPending && (
                        <button
                          className="btn btn-secondary btn-sm"
                          disabled={isBusy}
                          onClick={() => handleAcknowledge(alert)}
                        >
                          {isAcknowledging ? 'Acknowledging...' : 'Acknowledge'}
                        </button>
                      )}
                      {(isPending || isAcknowledged) && (
                        <button
                          className="btn btn-sm alert-escalate-btn"
                          disabled={isBusy}
                          onClick={() => handleEscalate(alert)}
                        >
                          {isEscalating ? 'Escalating...' : 'Escalate'}
                        </button>
                      )}
                      <button
                        className="btn btn-primary btn-sm"
                        disabled={isBusy || isRecalibrating}
                        onClick={() => handleDismiss(alert)}
                      >
                        {isDismissing
                          ? 'Updating Suppression...'
                          : isRecalibrating
                          ? 'Recalibration Pending'
                          : 'Mark User Safe'}
                      </button>
                    </div>
                  ) : isAutoResolved ? (
                    <span className="dismissed-label" style={{ color: '#059669' }}>
                      {isGroupSeparation
                        ? '✓ Auto-Resolved (Group Reunited)'
                        : isLoop
                        ? '✓ Auto-Resolved (Looping Resolved)'
                        : isBehavioral
                        ? '✓ Auto-Resolved (Movement Normalized)'
                        : isGpsDegradation
                        ? '✓ Auto-Resolved (Clear GPS Restored)'
                        : isTelemetrySilence
                        ? '✓ Auto-Resolved (Live Telemetry Resumed)'
                        : isSafeZoneDeparture
                        ? '✓ Auto-Resolved (Safe Zone Re-entered)'
                        : '✓ Auto-Resolved'}
                    </span>
                  ) : isDismissed ? (
                    <span className="dismissed-label">
                      ✓ Caregiver Marked Safe
                    </span>
                  ) : (
                    <span className="status-label">{alert.status}</span>
                  )}
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
