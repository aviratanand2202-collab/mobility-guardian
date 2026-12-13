import React, { useState, useEffect, useRef } from 'react'
import { getSafeZoneCategoryMeta } from './safeZoneCategories.js'
import {
  COMMON_TIMEZONES,
  formatSummaryDistance,
  formatSummaryDuration,
  getDefaultBrowserTimezone,
  getDefaultLocalDate,
} from './dailySummaryUtils.js'

const COVERAGE_BADGE_MAP = {
  GOOD: { label: 'Good Coverage', className: 'coverage-good' },
  PARTIAL: { label: 'Partial Coverage', className: 'coverage-partial' },
  INSUFFICIENT_EVIDENCE: { label: 'Insufficient Data', className: 'coverage-insufficient' },
  NO_DATA: { label: 'No Telemetry', className: 'coverage-empty' },
}

const EVENT_TYPE_LABELS = {
  loop_detection: '🔄 Repetitive Looping',
  behavioral_escalation: '⚠️ Behavioral Anomaly',
  geofence_departure: '🛡️ Safe Zone Departure',
  group_separation: '👥 Group Separation',
  unusual_movement: '⚠️ Unusual Movement',
}

export default function DailySummaryPanel({
  userId,
  patientConsent = null,
}) {
  const browserTz = getDefaultBrowserTimezone()
  const tzOptions = COMMON_TIMEZONES.includes(browserTz)
    ? COMMON_TIMEZONES
    : [browserTz, ...COMMON_TIMEZONES]

  const [selectedTz, setSelectedTz] = useState(browserTz)
  const [selectedDate, setSelectedDate] = useState(() => getDefaultLocalDate(browserTz))
  const [summary, setSummary] = useState(null)
  const [loading, setLoading] = useState(false)
  const [errorMsg, setErrorMsg] = useState(null)
  const requestKeyRef = useRef('')

  const consentPending = patientConsent === null
  const isConsented = patientConsent == null ? true : patientConsent.isConsented !== false

  const fetchSummary = async (targetUser = userId, targetDate = selectedDate, targetTz = selectedTz) => {
    const trimmed = (targetUser || '').trim()
    if (!trimmed || !targetDate || consentPending) {
      setSummary(null)
      return
    }
    if (!isConsented) {
      setSummary(null)
      setErrorMsg(null)
      return
    }

    const reqKey = `${trimmed}|${targetDate}|${targetTz}`
    requestKeyRef.current = reqKey
    setLoading(true)
    setErrorMsg(null)
    try {
      const url =
        `/api/risk-history/${encodeURIComponent(trimmed)}/daily-summary` +
        `?date=${encodeURIComponent(targetDate)}&tz=${encodeURIComponent(targetTz)}`
      const res = await fetch(url)
      if (requestKeyRef.current !== reqKey) return
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}))
        throw new Error(errData.detail || `HTTP ${res.status}: ${res.statusText}`)
      }
      const data = await res.json()
      if (requestKeyRef.current !== reqKey) return
      setSummary(data)
    } catch (err) {
      if (requestKeyRef.current !== reqKey) return
      setSummary(null)
      setErrorMsg(err.message || 'Unable to load daily summary.')
    } finally {
      if (requestKeyRef.current === reqKey) {
        setLoading(false)
      }
    }
  }

  useEffect(() => {
    fetchSummary(userId, selectedDate, selectedTz)
  }, [userId, selectedDate, selectedTz, isConsented, consentPending])

  const coverage = summary?.data_coverage || null
  const coverageMeta = COVERAGE_BADGE_MAP[coverage?.coverage_status] || {
    label: 'Unverified',
    className: 'coverage-insufficient',
  }
  const unusual = summary?.unusual_events || null
  const visitedPlaces = Array.isArray(summary?.frequently_visited_places)
    ? summary.frequently_visited_places
    : []

  return (
    <div className="panel daily-summary-card" role="region" aria-label="Daily Movement Summary">
      <div className="panel-header">
        <div className="daily-summary-title-group">
          <h2 className="panel-title">📅 Daily Movement Summary</h2>
          {coverage && (
            <span className={`daily-coverage-pill ${coverageMeta.className}`}>
              {coverageMeta.label}
            </span>
          )}
        </div>
        <button
          type="button"
          className="saved-place-action-btn"
          disabled={loading || !isConsented}
          onClick={() => fetchSummary(userId, selectedDate, selectedTz)}
        >
          {loading ? 'Refreshing...' : '↻ Refresh'}
        </button>
      </div>

      <div className="daily-summary-controls">
        <label className="daily-summary-control-field">
          <span>Date</span>
          <input
            type="date"
            aria-label="Summary Date"
            value={selectedDate}
            onChange={(e) => setSelectedDate(e.target.value)}
          />
        </label>
        <label className="daily-summary-control-field">
          <span>Selected Timezone</span>
          <select
            aria-label="Selected Timezone"
            value={selectedTz}
            onChange={(e) => setSelectedTz(e.target.value)}
          >
            {tzOptions.map((tz) => (
              <option key={tz} value={tz}>
                {tz}{tz === browserTz ? ' (Browser)' : ''}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="daily-timezone-disclosure">
        Day boundaries use your selected timezone ({selectedTz}); per-patient timezones are not stored.
      </div>

      {consentPending ? (
        <div className="saved-places-readonly-note">Checking patient consent status...</div>
      ) : !isConsented ? (
        <div className="saved-places-readonly-note">
          Daily movement summaries are paused until patient consent is granted.
        </div>
      ) : errorMsg ? (
        <div className="alert-error-banner">Unable to load daily summary: {errorMsg}</div>
      ) : loading && !summary ? (
        <div className="saved-places-empty">Calculating daily summary from recorded telemetry...</div>
      ) : summary ? (
        <div className="daily-summary-body">
          {/* 4-Metric Summary Grid */}
          <div className="daily-summary-metrics-grid">
            <div className="daily-summary-stat">
              <span className="daily-stat-label">Verified Distance</span>
              <strong className="daily-stat-val">
                {formatSummaryDistance(summary.distance_travelled_m)}
              </strong>
            </div>
            <div className="daily-summary-stat">
              <span className="daily-stat-label">Inside Safe Zones</span>
              <strong className="daily-stat-val">
                {formatSummaryDuration(summary.time_inside_safe_zones_sec)}
              </strong>
            </div>
            <div className="daily-summary-stat">
              <span className="daily-stat-label">Outside Safe Zones</span>
              <strong className="daily-stat-val">
                {formatSummaryDuration(summary.time_outside_safe_zones_sec)}
              </strong>
            </div>
            <div className="daily-summary-stat">
              <span className="daily-stat-label">Unverified / Gaps</span>
              <strong className="daily-stat-val">
                {formatSummaryDuration(summary.unverified_time_sec)}
              </strong>
            </div>
          </div>

          {/* Data-Coverage Caveats */}
          {Array.isArray(coverage?.caveats) && coverage.caveats.length > 0 && (
            <div className="daily-summary-caveats" role="note" aria-label="Data coverage caveats">
              <div className="daily-caveats-heading">
                Data Coverage ({coverage.valid_points}/{coverage.total_points} valid fixes)
              </div>
              <ul className="daily-caveats-list">
                {coverage.caveats.map((msg, idx) => (
                  <li key={idx}>{msg}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Frequently Visited Saved Places */}
          <div className="daily-summary-section">
            <h3 className="daily-section-heading">Frequently Visited Saved Places</h3>
            {visitedPlaces.length === 0 ? (
              <div className="daily-empty-sub">
                No verified stays inside configured saved places recorded on {summary.date}.
              </div>
            ) : (
              <div className="daily-visited-list">
                {visitedPlaces.map((place) => {
                  const meta = getSafeZoneCategoryMeta(place.category)
                  return (
                    <div key={place.zone_id} className="daily-visited-row">
                      <span className="daily-visited-name">
                        {meta.icon} <strong>{place.name}</strong> ({meta.label})
                      </span>
                      <span className="daily-visited-meta">
                        {place.is_brief_pass_through
                          ? `Brief pass-through · ${place.visit_count} visit${place.visit_count === 1 ? '' : 's'}`
                          : `${formatSummaryDuration(place.total_dwell_sec)} · ${place.visit_count} visit${place.visit_count === 1 ? '' : 's'}`}
                      </span>
                    </div>
                  )
                })}
              </div>
            )}
          </div>

          {/* Unusual Movement & Looping Events */}
          <div className="daily-summary-section">
            <h3 className="daily-section-heading">
              Unusual Movement &amp; Safety Events ({unusual?.total_count ?? 0})
            </h3>
            <div className="daily-events-chips">
              <span className="daily-event-chip">🔄 Looping: {unusual?.loop_events ?? 0}</span>
              <span className="daily-event-chip">⚠️ Behavioral: {unusual?.behavioral_events ?? 0}</span>
              <span className="daily-event-chip">🛡️ Zone Departures: {unusual?.geofence_events ?? 0}</span>
              <span className="daily-event-chip">👥 Separation: {unusual?.separation_events ?? 0}</span>
            </div>
            {Array.isArray(unusual?.events) && unusual.events.length > 0 && (
              <div className="daily-event-log">
                {unusual.events.slice(0, 5).map((ev) => (
                  <div key={ev.alert_id} className="daily-event-log-row">
                    <span>
                      {EVENT_TYPE_LABELS[ev.event_type] || ev.event_type}
                      {ev.zone_name ? ` (${ev.zone_name})` : ''}
                    </span>
                    <span className="daily-event-log-meta">
                      Tier {ev.alert_tier} · {ev.status}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      ) : null}
    </div>
  )
}
