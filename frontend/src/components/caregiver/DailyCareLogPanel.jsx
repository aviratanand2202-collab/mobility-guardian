import React, { useEffect, useRef, useState } from 'react'

const QUICK_CATEGORIES = [
  { key: 'HYDRATION_NUTRITION', label: 'Meals & Fluids' },
  { key: 'SLEEP', label: 'Sleep' },
  { key: 'MOBILITY', label: 'Mobility' },
  { key: 'BEHAVIOURAL', label: 'Behaviour' },
  { key: 'FALL_INCIDENT', label: 'Fall / Near-Fall' },
]

export default function DailyCareLogPanel({ userId, userRole }) {
  const [activeCat, setActiveCat] = useState(null)
  const [observations, setObservations] = useState([])
  const [dailySummary, setDailySummary] = useState(null)
  const [loading, setLoading] = useState(false)
  const [saving, setSaving] = useState(false)
  const [errorMsg, setErrorMsg] = useState(null)
  const [statusMsg, setStatusMsg] = useState(null)

  const [severity, setSeverity] = useState('INFO')
  const [notes, setNotes] = useState('')
  const [intakeKind, setIntakeKind] = useState('FLUIDS')
  const [intakeAmount, setIntakeAmount] = useState('ADEQUATE')
  const [sleepHours, setSleepHours] = useState(7)
  const [nightWandering, setNightWandering] = useState(false)
  const [mobilityStatus, setMobilityStatus] = useState('INDEPENDENT')
  const [behaviourSymptom, setBehaviourSymptom] = useState('AGITATION')
  const [fallInjury, setFallInjury] = useState(false)
  const [fallHeadImpact, setFallHeadImpact] = useState(false)

  const activeUserRef = useRef((userId || '').trim())
  const abortControllerRef = useRef(null)
  const requestGenRef = useRef(0)

  const loadObservations = async (targetUserId = userId) => {
    const trimmed = (targetUserId || '').trim()
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
    }
    const reqGen = ++requestGenRef.current
    if (!trimmed) {
      setObservations([])
      setDailySummary(null)
      setLoading(false)
      return
    }
    const controller = new AbortController()
    abortControllerRef.current = controller
    setLoading(true)
    setErrorMsg(null)
    try {
      const tz = Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC'
      const [obsRes, sumRes] = await Promise.all([
        fetch(`/api/care/observations/${encodeURIComponent(trimmed)}`, { signal: controller.signal }),
        fetch(`/api/care/daily-care-summary/${encodeURIComponent(trimmed)}?tz=${encodeURIComponent(tz)}`, {
          signal: controller.signal,
        }),
      ])
      if (activeUserRef.current !== trimmed || requestGenRef.current !== reqGen) return
      if (obsRes.ok) {
        const data = await obsRes.json()
        if (activeUserRef.current !== trimmed || requestGenRef.current !== reqGen) return
        setObservations(Array.isArray(data) ? data : [])
      }
      if (sumRes.ok) {
        const sumData = await sumRes.json()
        if (activeUserRef.current !== trimmed || requestGenRef.current !== reqGen) return
        setDailySummary(sumData)
      }
    } catch (err) {
      if (err?.name === 'AbortError') return
      if (activeUserRef.current === trimmed && requestGenRef.current === reqGen) {
        setErrorMsg(`Unable to load care observations: ${err.message}`)
      }
    } finally {
      if (activeUserRef.current === trimmed && requestGenRef.current === reqGen) {
        setLoading(false)
      }
    }
  }

  useEffect(() => {
    const trimmed = (userId || '').trim()
    activeUserRef.current = trimmed
    setObservations([])
    setDailySummary(null)
    setActiveCat(null)
    setStatusMsg(null)
    setErrorMsg(null)
    loadObservations(trimmed)
    return () => {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort()
      }
    }
  }, [userId])

  const handleSubmit = async (e) => {
    e.preventDefault()
    const trimmed = (userId || '').trim()
    if (!trimmed || !activeCat) return
    setSaving(true)
    setErrorMsg(null)
    setStatusMsg(null)

    let details
    if (activeCat === 'HYDRATION_NUTRITION') {
      details = { observation_type: 'HYDRATION_NUTRITION', intake_kind: intakeKind, amount: intakeAmount }
    } else if (activeCat === 'SLEEP') {
      details = {
        observation_type: 'SLEEP',
        duration_hours: Number(sleepHours) || 0,
        disturbance_count: 0,
        night_wandering: nightWandering,
      }
    } else if (activeCat === 'MOBILITY') {
      details = { observation_type: 'MOBILITY', mobility_status: mobilityStatus }
    } else if (activeCat === 'BEHAVIOURAL') {
      details = { observation_type: 'BEHAVIOURAL', symptom: behaviourSymptom }
    } else {
      details = {
        observation_type: 'FALL_INCIDENT',
        witnessed: true,
        suspected_injury: fallInjury,
        head_impact: fallHeadImpact,
        assistance_needed: false,
      }
    }

    try {
      const res = await fetch(`/api/care/observations/${encodeURIComponent(trimmed)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source_kind: userRole === 'clinician' ? 'CLINICIAN' : 'CAREGIVER',
          severity,
          details,
          notes: notes.trim() || null,
        }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`)
      }
      setActiveCat(null)
      setNotes('')
      setSeverity('INFO')
      setStatusMsg('Observation recorded.')
      await loadObservations()
    } catch (err) {
      setErrorMsg(`Unable to record observation: ${err.message}`)
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="panel daily-care-log-panel" role="region" aria-label="Daily Care Observations">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">📝 Daily Care Log</h2>
          <p className="panel-subtitle" style={{ margin: 0, fontSize: '12px', color: '#64748b' }}>
            {dailySummary?.provenance_note ||
              'Recorded caregiver observations (kept separate from automated sensor inferences).'}
          </p>
        </div>
        {dailySummary && (
          <span className="badge-count">{dailySummary.total_recorded_observations} today</span>
        )}
      </div>

      {statusMsg && <div className="saved-places-success-banner">{statusMsg}</div>}
      {errorMsg && <div className="alert-error-banner" role="alert">{errorMsg}</div>}

      {userRole !== 'patient' && (
        <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', marginTop: '8px', marginBottom: '10px' }}>
          {QUICK_CATEGORIES.map((c) => (
            <button
              key={c.key}
              type="button"
              className={`saved-place-pick-btn ${activeCat === c.key ? 'picking-active' : ''}`}
              onClick={() => setActiveCat(activeCat === c.key ? null : c.key)}
            >
              + {c.label}
            </button>
          ))}
        </div>
      )}

      {activeCat && (
        <form onSubmit={handleSubmit} className="saved-place-form" style={{ marginBottom: '10px' }}>
          {activeCat === 'HYDRATION_NUTRITION' && (
            <div className="saved-place-form-grid">
              <label className="saved-place-field">
                <span>Intake Type</span>
                <select value={intakeKind} onChange={(e) => setIntakeKind(e.target.value)}>
                  <option value="FLUIDS">Fluids</option>
                  <option value="MEAL">Meal</option>
                </select>
              </label>
              <label className="saved-place-field">
                <span>Amount</span>
                <select value={intakeAmount} onChange={(e) => setIntakeAmount(e.target.value)}>
                  <option value="ADEQUATE">Adequate</option>
                  <option value="REDUCED">Reduced</option>
                  <option value="REFUSED">Refused</option>
                </select>
              </label>
            </div>
          )}

          {activeCat === 'SLEEP' && (
            <div className="saved-place-form-grid">
              <label className="saved-place-field">
                <span>Hours Slept</span>
                <input
                  type="number"
                  min={0}
                  max={24}
                  step="0.5"
                  value={sleepHours}
                  onChange={(e) => setSleepHours(e.target.value)}
                />
              </label>
              <label className="saved-place-checkbox">
                <input
                  type="checkbox"
                  checked={nightWandering}
                  onChange={(e) => setNightWandering(e.target.checked)}
                />
                <span>Night wandering observed</span>
              </label>
            </div>
          )}

          {activeCat === 'MOBILITY' && (
            <label className="saved-place-field">
              <span>Mobility Status</span>
              <select value={mobilityStatus} onChange={(e) => setMobilityStatus(e.target.value)}>
                <option value="INDEPENDENT">Independent</option>
                <option value="ASSISTED">Assisted</option>
                <option value="UNSTEADY">Unsteady</option>
                <option value="UNABLE">Unable</option>
              </select>
            </label>
          )}

          {activeCat === 'BEHAVIOURAL' && (
            <label className="saved-place-field">
              <span>Observed Change</span>
              <select value={behaviourSymptom} onChange={(e) => setBehaviourSymptom(e.target.value)}>
                <option value="AGITATION">Agitation</option>
                <option value="CONFUSION">Confusion</option>
                <option value="DISTRESS">Distress</option>
                <option value="WANDERING_ATTEMPT">Wandering Attempt</option>
                <option value="REPEATED_QUESTIONS">Repeated Questions</option>
              </select>
            </label>
          )}

          {activeCat === 'FALL_INCIDENT' && (
            <div className="saved-place-form-grid">
              <label className="saved-place-checkbox">
                <input
                  type="checkbox"
                  checked={fallInjury}
                  onChange={(e) => setFallInjury(e.target.checked)}
                />
                <span>Suspected injury</span>
              </label>
              <label className="saved-place-checkbox">
                <input
                  type="checkbox"
                  checked={fallHeadImpact}
                  onChange={(e) => setFallHeadImpact(e.target.checked)}
                />
                <span>Head impact suspected</span>
              </label>
            </div>
          )}

          <div className="saved-place-form-grid" style={{ marginTop: '6px' }}>
            <label className="saved-place-field">
              <span>Concern Level</span>
              <select value={severity} onChange={(e) => setSeverity(e.target.value)}>
                <option value="INFO">Info</option>
                <option value="CONCERN">Concern</option>
                <option value="URGENT">Urgent</option>
              </select>
            </label>
            <label className="saved-place-field">
              <span>Short Note (optional)</span>
              <input
                type="text"
                maxLength={500}
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Context for next caregiver"
              />
            </label>
          </div>
          <div style={{ display: 'flex', gap: '8px', marginTop: '8px' }}>
            <button type="submit" className="btn btn-primary btn-sm" disabled={saving}>
              {saving ? 'Saving...' : 'Save Observation'}
            </button>
            <button type="button" className="btn-saved-place-cancel" onClick={() => setActiveCat(null)}>
              Cancel
            </button>
          </div>
        </form>
      )}

      {loading ? (
        <div className="daily-empty-sub">Loading observations...</div>
      ) : observations.length === 0 ? (
        <div className="daily-empty-sub">No daily care observations logged yet.</div>
      ) : (
        <div style={{ display: 'grid', gap: '6px' }}>
          {observations.slice(0, 6).map((obs) => (
            <div
              key={obs.obs_id}
              style={{
                padding: '6px 8px',
                borderRadius: '6px',
                border: '1px solid #e2e8f0',
                fontSize: '12px',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between' }}>
                <strong>
                  {obs.observation_type} · {obs.severity}
                </strong>
                <span style={{ color: '#64748b' }}>
                  {obs.observed_at ? new Date(obs.observed_at).toLocaleString() : ''}
                </span>
              </div>
              {obs.notes && <div style={{ color: '#334155', marginTop: '2px' }}>{obs.notes}</div>}
            </div>
          ))}
        </div>
      )}
    </div>
  )
}
