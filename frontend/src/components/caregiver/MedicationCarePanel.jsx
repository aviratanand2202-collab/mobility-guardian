import React, { useEffect, useRef, useState } from 'react'

export default function MedicationCarePanel({
  userId,
  userRole,
  canManageSafety = false,
}) {
  const activeUserRef = useRef((userId || '').trim())
  const abortControllerRef = useRef(null)
  const requestGenRef = useRef(0)
  const [medications, setMedications] = useState([])
  const [administrations, setAdministrations] = useState([])
  const [loading, setLoading] = useState(false)
  const [errorMsg, setErrorMsg] = useState(null)
  const [statusMsg, setStatusMsg] = useState(null)

  const [showAddMed, setShowAddMed] = useState(false)
  const [savingMed, setSavingMed] = useState(false)
  const [medForm, setMedForm] = useState({
    name: '',
    prescribed_dose: '',
    route: 'Oral',
    frequency_text: 'Once daily',
    reconciliation_status: 'CONTINUED',
    instructions: '',
    source_label: '',
    schedule_type: 'RECURRING',
    time_slots_text: '08:00',
    timezone: Intl.DateTimeFormat().resolvedOptions().timeZone || 'UTC',
    prn_min_interval_minutes: 240,
  })

  const [busyOccurrenceKey, setBusyOccurrenceKey] = useState(null)

  const loadMedications = async (targetUserId = userId) => {
    const trimmed = (targetUserId || '').trim()
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
    }
    const reqGen = ++requestGenRef.current
    if (!trimmed) {
      setMedications([])
      setAdministrations([])
      setLoading(false)
      return
    }
    const controller = new AbortController()
    abortControllerRef.current = controller
    setLoading(true)
    setErrorMsg(null)
    try {
      const [medRes, admRes] = await Promise.all([
        fetch(`/api/care/medications/${encodeURIComponent(trimmed)}`, { signal: controller.signal }),
        fetch(`/api/care/medications/${encodeURIComponent(trimmed)}/administrations`, { signal: controller.signal }),
      ])
      if (activeUserRef.current !== trimmed || requestGenRef.current !== reqGen) return
      if (medRes.ok) {
        const medData = await medRes.json()
        if (activeUserRef.current !== trimmed || requestGenRef.current !== reqGen) return
        setMedications(Array.isArray(medData) ? medData : [])
      }
      if (admRes.ok) {
        const admData = await admRes.json()
        if (activeUserRef.current !== trimmed || requestGenRef.current !== reqGen) return
        setAdministrations(Array.isArray(admData) ? admData : [])
      }
    } catch (err) {
      if (err?.name === 'AbortError') return
      if (activeUserRef.current === trimmed && requestGenRef.current === reqGen) {
        setErrorMsg(`Unable to load medications: ${err.message}`)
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
    setMedications([])
    setAdministrations([])
    setBusyOccurrenceKey(null)
    setShowAddMed(false)
    setStatusMsg(null)
    setErrorMsg(null)
    loadMedications(trimmed)
    return () => {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort()
      }
    }
  }, [userId])

  const canAuthorMeds = canManageSafety || userRole === 'clinician'

  const handleAddMedication = async (e) => {
    e.preventDefault()
    const trimmed = (userId || '').trim()
    if (!trimmed || !medForm.name.trim()) return
    setSavingMed(true)
    setErrorMsg(null)
    setStatusMsg(null)
    try {
      const medRes = await fetch(`/api/care/medications/${encodeURIComponent(trimmed)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: medForm.name.trim(),
          prescribed_dose: medForm.prescribed_dose.trim(),
          route: medForm.route.trim(),
          frequency_text: medForm.frequency_text.trim(),
          reconciliation_status: medForm.reconciliation_status,
          instructions: medForm.instructions.trim() || null,
          source_label: medForm.source_label.trim() || null,
        }),
      })
      const medData = await medRes.json().catch(() => ({}))
      if (!medRes.ok) {
        throw new Error(medData.detail || `HTTP ${medRes.status}`)
      }

      const slots = medForm.time_slots_text
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)
      const schedRes = await fetch(
        `/api/care/medications/${encodeURIComponent(trimmed)}/${encodeURIComponent(medData.med_id)}/schedules`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            schedule_type: medForm.schedule_type,
            time_slots: medForm.schedule_type === 'RECURRING' ? (slots.length ? slots : ['08:00']) : [],
            timezone: medForm.timezone || 'UTC',
            prn_min_interval_minutes:
              medForm.schedule_type === 'PRN' ? Number(medForm.prn_min_interval_minutes) || 240 : null,
          }),
        }
      )
      if (!schedRes.ok) {
        const sErr = await schedRes.json().catch(() => ({}))
        throw new Error(sErr.detail || `Schedule HTTP ${schedRes.status}`)
      }

      if (activeUserRef.current !== trimmed) return
      setShowAddMed(false)
      setMedForm((prev) => ({
        ...prev,
        name: '',
        prescribed_dose: '',
        instructions: '',
        source_label: '',
      }))
      setStatusMsg('Medication and schedule saved.')
      await loadMedications(trimmed)
    } catch (err) {
      if (activeUserRef.current === trimmed) {
        setErrorMsg(`Unable to save medication: ${err.message}`)
      }
    } finally {
      if (activeUserRef.current === trimmed) {
        setSavingMed(false)
      }
    }
  }

  const handleRecordAdministration = async (scheduleId, statusValue, slotInfo = null) => {
    const trimmed = (userId || '').trim()
    const occKey = slotInfo ? `${scheduleId}:${slotInfo.scheduled_for_utc}` : scheduleId
    if (!trimmed || !scheduleId || busyOccurrenceKey) return
    setBusyOccurrenceKey(occKey)
    setErrorMsg(null)
    setStatusMsg(null)
    try {
      const bodyPayload = slotInfo
        ? {
            schedule_id: scheduleId,
            scheduled_date: slotInfo.scheduled_date,
            time_slot: slotInfo.time_slot,
            scheduled_for: slotInfo.scheduled_for_utc,
            status: statusValue,
          }
        : {
            schedule_id: scheduleId,
            scheduled_for: new Date().toISOString(),
            status: statusValue,
          }
      const res = await fetch(`/api/care/medications/${encodeURIComponent(trimmed)}/administrations`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(bodyPayload),
      })
      const data = await res.json().catch(() => ({}))
      if (activeUserRef.current !== trimmed) return
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`)
      }
      setStatusMsg(`Recorded dose as ${statusValue}.`)
      await loadMedications(trimmed)
    } catch (err) {
      if (activeUserRef.current === trimmed) {
        setErrorMsg(`Unable to record medication administration: ${err.message}`)
      }
    } finally {
      if (activeUserRef.current === trimmed) {
        setBusyOccurrenceKey(null)
      }
    }
  }

  return (
    <div className="panel medication-care-panel" role="region" aria-label="Medication Management">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">💊 Medication</h2>
          <p className="panel-subtitle" style={{ margin: 0, fontSize: '12px', color: '#64748b' }}>
            Follow prescribed instructions only. Never double or adjust a dose without clinician guidance.
          </p>
        </div>
        {canAuthorMeds && !showAddMed && (
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => setShowAddMed(true)}>
            + Add Medication
          </button>
        )}
      </div>

      {statusMsg && <div className="saved-places-success-banner">{statusMsg}</div>}
      {errorMsg && <div className="alert-error-banner" role="alert">{errorMsg}</div>}

      {showAddMed && canAuthorMeds && (
        <form onSubmit={handleAddMedication} className="saved-place-form" style={{ marginTop: '10px' }}>
          <div className="saved-place-form-grid">
            <label className="saved-place-field">
              <span>Medication Name *</span>
              <input
                type="text"
                required
                value={medForm.name}
                onChange={(e) => setMedForm({ ...medForm, name: e.target.value })}
                placeholder="e.g. Donepezil"
              />
            </label>
            <label className="saved-place-field">
              <span>Prescribed Dose *</span>
              <input
                type="text"
                required
                value={medForm.prescribed_dose}
                onChange={(e) => setMedForm({ ...medForm, prescribed_dose: e.target.value })}
                placeholder="e.g. 5 mg"
              />
            </label>
            <label className="saved-place-field">
              <span>Route</span>
              <input
                type="text"
                required
                value={medForm.route}
                onChange={(e) => setMedForm({ ...medForm, route: e.target.value })}
              />
            </label>
            <label className="saved-place-field">
              <span>Reconciliation Status</span>
              <select
                value={medForm.reconciliation_status}
                onChange={(e) => setMedForm({ ...medForm, reconciliation_status: e.target.value })}
              >
                <option value="CONTINUED">Continued</option>
                <option value="NEW">New</option>
                <option value="CHANGED">Changed</option>
                <option value="HELD">Held</option>
                <option value="DISCONTINUED">Discontinued</option>
              </select>
            </label>
            <label className="saved-place-field">
              <span>Schedule Type</span>
              <select
                value={medForm.schedule_type}
                onChange={(e) => setMedForm({ ...medForm, schedule_type: e.target.value })}
              >
                <option value="RECURRING">Recurring</option>
                <option value="PRN">PRN (As Needed)</option>
              </select>
            </label>
            {medForm.schedule_type === 'RECURRING' ? (
              <label className="saved-place-field">
                <span>Time Slots (comma-separated HH:MM)</span>
                <input
                  type="text"
                  value={medForm.time_slots_text}
                  onChange={(e) => setMedForm({ ...medForm, time_slots_text: e.target.value })}
                />
              </label>
            ) : (
              <label className="saved-place-field">
                <span>Minimum PRN Interval (minutes)</span>
                <input
                  type="number"
                  min={15}
                  value={medForm.prn_min_interval_minutes}
                  onChange={(e) => setMedForm({ ...medForm, prn_min_interval_minutes: e.target.value })}
                />
              </label>
            )}
          </div>
          <label className="saved-place-field">
            <span>Prescriber / Discharge Instructions</span>
            <input
              type="text"
              value={medForm.instructions}
              onChange={(e) => setMedForm({ ...medForm, instructions: e.target.value })}
              placeholder="Take in the evening with water"
            />
          </label>
          <div style={{ display: 'flex', gap: '8px', marginTop: '8px' }}>
            <button type="submit" className="btn btn-primary btn-sm" disabled={savingMed}>
              {savingMed ? 'Saving...' : 'Save Medication'}
            </button>
            <button type="button" className="btn-saved-place-cancel" onClick={() => setShowAddMed(false)}>
              Cancel
            </button>
          </div>
        </form>
      )}

      {loading ? (
        <div className="daily-empty-sub">Loading medications...</div>
      ) : medications.length === 0 ? (
        <div className="daily-empty-sub">No medications recorded for this patient yet.</div>
      ) : (
        <div style={{ display: 'grid', gap: '8px', marginTop: '10px' }}>
          {medications.map((med) => (
            <div
              key={med.med_id}
              style={{
                padding: '10px',
                borderRadius: '8px',
                border: '1px solid #e2e8f0',
                background: '#ffffff',
                fontSize: '13px',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '6px' }}>
                <div>
                  <strong>{med.name}</strong> · {med.prescribed_dose} ({med.route}) · {med.frequency_text}
                </div>
                <span style={{ fontSize: '11px', fontWeight: 600, padding: '2px 6px', borderRadius: '4px', background: '#f1f5f9' }}>
                  {med.reconciliation_status}
                </span>
              </div>
              {med.instructions && <div style={{ color: '#475569', marginTop: '4px' }}>{med.instructions}</div>}
              {Array.isArray(med.schedules) &&
                med.schedules.map((sch) => (
                  <div
                    key={sch.schedule_id}
                    style={{
                      marginTop: '6px',
                      paddingTop: '6px',
                      borderTop: '1px dashed #e2e8f0',
                      display: 'grid',
                      gap: '6px',
                    }}
                  >
                    <span style={{ fontSize: '12px', color: '#475569' }}>
                      {sch.schedule_type === 'PRN'
                        ? `PRN (min ${sch.prn_min_interval_minutes || '-'} min) · ${sch.timezone}`
                        : `Schedule: ${(sch.time_slots || []).join(', ')} (${sch.timezone})`}
                    </span>
                    {sch.schedule_type === 'RECURRING' && Array.isArray(sch.today_slots_status) && sch.today_slots_status.length > 0 ? (
                      sch.today_slots_status.map((slot) => {
                        const occKey = `${sch.schedule_id}:${slot.scheduled_for_utc}`
                        const alreadyRecorded = Boolean(slot.recorded_status)
                        return (
                          <div
                            key={slot.time_slot}
                            style={{
                              display: 'flex',
                              justifyContent: 'space-between',
                              alignItems: 'center',
                              flexWrap: 'wrap',
                              gap: '6px',
                              fontSize: '12px',
                            }}
                          >
                            <span>
                              Slot <strong>{slot.time_slot}</strong> ({slot.scheduled_date})
                              {alreadyRecorded ? ` · ✓ ${slot.recorded_status}` : ''}
                            </span>
                            {userRole !== 'patient' && !alreadyRecorded && (
                              <div style={{ display: 'flex', gap: '4px', flexWrap: 'wrap' }}>
                                {['GIVEN', 'MISSED', 'REFUSED', 'HELD'].map((st) => (
                                  <button
                                    key={st}
                                    type="button"
                                    className="saved-place-action-btn"
                                    disabled={busyOccurrenceKey === occKey}
                                    onClick={() => handleRecordAdministration(sch.schedule_id, st, slot)}
                                  >
                                    {st}
                                  </button>
                                ))}
                              </div>
                            )}
                          </div>
                        )
                      })
                    ) : (
                      userRole !== 'patient' && (
                        <div style={{ display: 'flex', gap: '4px', flexWrap: 'wrap' }}>
                          {['GIVEN', 'MISSED', 'REFUSED', 'HELD'].map((st) => (
                            <button
                              key={st}
                              type="button"
                              className="saved-place-action-btn"
                              disabled={busyOccurrenceKey === sch.schedule_id}
                              onClick={() => handleRecordAdministration(sch.schedule_id, st)}
                            >
                              {st}
                            </button>
                          ))}
                        </div>
                      )
                    )}
                  </div>
                ))}
            </div>
          ))}
        </div>
      )}

      {administrations.length > 0 && (
        <div style={{ marginTop: '12px', borderTop: '1px solid #e2e8f0', paddingTop: '8px' }}>
          <strong style={{ fontSize: '13px' }}>Recent Medication History</strong>
          <div style={{ display: 'grid', gap: '4px', marginTop: '6px', fontSize: '12px' }}>
            {administrations.slice(0, 6).map((adm) => (
              <div key={adm.admin_id} style={{ display: 'flex', justifyContent: 'space-between', color: '#334155' }}>
                <span>
                  <strong>{adm.status}</strong> · Recorded by {adm.recorded_by}
                </span>
                <span>{adm.recorded_at ? new Date(adm.recorded_at).toLocaleString() : ''}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
