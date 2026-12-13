import React, { useEffect, useRef, useState } from 'react'

const CERTAINTY_LABELS = {
  CLINICIAN_CONFIRMED: { label: 'Clinician Confirmed', tone: 'badge-confirmed' },
  TRANSCRIBED_FROM_CLINICIAN_DOCUMENT: { label: 'From Clinician Document', tone: 'badge-transcribed' },
  CAREGIVER_REPORTED: { label: 'Caregiver Reported', tone: 'badge-reported' },
  SUSPECTED: { label: 'Suspected', tone: 'badge-suspected' },
}

const RECORD_TYPE_LABELS = {
  DIAGNOSIS: 'Diagnosis',
  DEMENTIA_STAGE: 'Dementia / Cognitive Stage',
  MEDICAL_INSTRUCTION: 'Medical Instruction',
  CLINICAL_NOTE: 'Clinical Note',
}

export default function PatientCareProfilePanel({
  userId,
  userRole,
  canManageSafety = false,
  onProfileLoaded,
}) {
  const [profile, setProfile] = useState(null)
  const [clinicalRecords, setClinicalRecords] = useState([])
  const [loading, setLoading] = useState(false)
  const [errorMsg, setErrorMsg] = useState(null)
  const [statusMsg, setStatusMsg] = useState(null)

  const [editingProfile, setEditingProfile] = useState(false)
  const [savingProfile, setSavingProfile] = useState(false)
  const [draft, setDraft] = useState({
    emergency_contacts: [],
    allergies_text: '',
    comorbidities_text: '',
    communication_needs: '',
    preferred_language: '',
    baseline_cognition_notes: '',
    baseline_mobility_notes: '',
    mobility_aids: '',
    supervision_requirement: '',
    triggers_text: '',
    calming_text: '',
    safety_instructions: '',
  })

  const [showClinicalForm, setShowClinicalForm] = useState(false)
  const [savingClinical, setSavingClinical] = useState(false)
  const [supersedeTargetId, setSupersedeTargetId] = useState(null)
  const [clinForm, setClinForm] = useState({
    record_type: 'MEDICAL_INSTRUCTION',
    title: '',
    clinical_stage: '',
    certainty_status:
      userRole === 'clinician' ? 'CLINICIAN_CONFIRMED' : 'TRANSCRIBED_FROM_CLINICIAN_DOCUMENT',
    source_label: '',
    details: '',
  })

  const activeUserRef = useRef((userId || '').trim())
  const abortControllerRef = useRef(null)
  const requestGenRef = useRef(0)

  const loadData = async (targetUserId = userId) => {
    const trimmed = (targetUserId || '').trim()
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
    }
    const reqGen = ++requestGenRef.current
    if (!trimmed) {
      setProfile(null)
      setClinicalRecords([])
      setLoading(false)
      return
    }
    const controller = new AbortController()
    abortControllerRef.current = controller
    setLoading(true)
    setErrorMsg(null)
    try {
      const [profRes, clinRes] = await Promise.all([
        fetch(`/api/care/profile/${encodeURIComponent(trimmed)}`, { signal: controller.signal }),
        fetch(`/api/care/clinical/${encodeURIComponent(trimmed)}`, { signal: controller.signal }),
      ])
      if (activeUserRef.current !== trimmed || requestGenRef.current !== reqGen) return
      if (profRes.ok) {
        const profData = await profRes.json()
        if (activeUserRef.current !== trimmed || requestGenRef.current !== reqGen) return
        setProfile(profData)
        if (typeof onProfileLoaded === 'function') {
          onProfileLoaded(profData)
        }
      } else {
        setProfile(null)
      }
      if (clinRes.ok) {
        const clinData = await clinRes.json()
        if (activeUserRef.current !== trimmed || requestGenRef.current !== reqGen) return
        setClinicalRecords(Array.isArray(clinData) ? clinData : [])
      } else {
        setClinicalRecords([])
      }
    } catch (err) {
      if (err?.name === 'AbortError') return
      if (activeUserRef.current === trimmed && requestGenRef.current === reqGen) {
        setErrorMsg(`Unable to load patient care profile: ${err.message}`)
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
    setProfile(null)
    setClinicalRecords([])
    setEditingProfile(false)
    setShowClinicalForm(false)
    setSupersedeTargetId(null)
    setStatusMsg(null)
    setErrorMsg(null)
    loadData(trimmed)
    return () => {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort()
      }
    }
  }, [userId])

  const openEditProfile = () => {
    const p = profile || {}
    setDraft({
      emergency_contacts: Array.isArray(p.emergency_contacts) ? p.emergency_contacts : [],
      allergies_text: (p.allergies || [])
        .map((a) => [a.allergen, a.reaction, a.severity].filter(Boolean).join(' | '))
        .join('\n'),
      comorbidities_text: (p.comorbidities || []).join(', '),
      communication_needs: p.communication_needs || '',
      preferred_language: p.preferred_language || '',
      baseline_cognition_notes: p.baseline_cognition_notes || '',
      baseline_mobility_notes: p.baseline_mobility_notes || '',
      mobility_aids: p.mobility_aids || '',
      supervision_requirement: p.supervision_requirement || '',
      triggers_text: (p.known_triggers || []).join(', '),
      calming_text: (p.calming_strategies || []).join(', '),
      safety_instructions: p.safety_instructions || '',
    })
    setEditingProfile(true)
    setStatusMsg(null)
    setErrorMsg(null)
  }

  const handleAddContactRow = () => {
    setDraft((prev) => ({
      ...prev,
      emergency_contacts: [
        ...prev.emergency_contacts,
        { name: '', relationship: '', phone: '', notes: '' },
      ],
    }))
  }

  const handleSaveProfile = async (e) => {
    e.preventDefault()
    const trimmed = (userId || '').trim()
    if (!trimmed) return
    setSavingProfile(true)
    setErrorMsg(null)
    setStatusMsg(null)

    const allergies = draft.allergies_text
      .split('\n')
      .map((line) => line.trim())
      .filter(Boolean)
      .map((line) => {
        const [allergen, reaction, severity] = line.split('|').map((s) => s.trim())
        return { allergen, reaction: reaction || null, severity: severity || null }
      })
      .filter((a) => a.allergen)

    const splitCsv = (txt) =>
      txt
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean)

    const payload = {
      emergency_contacts: draft.emergency_contacts
        .map((c) => ({
          name: (c.name || '').trim(),
          relationship: (c.relationship || '').trim(),
          phone: (c.phone || '').trim(),
          notes: (c.notes || '').trim() || null,
        }))
        .filter((c) => c.name && c.relationship && c.phone),
      allergies,
      comorbidities: splitCsv(draft.comorbidities_text),
      communication_needs: draft.communication_needs.trim() || null,
      preferred_language: draft.preferred_language.trim() || null,
      baseline_cognition_notes: draft.baseline_cognition_notes.trim() || null,
      baseline_mobility_notes: draft.baseline_mobility_notes.trim() || null,
      mobility_aids: draft.mobility_aids.trim() || null,
      supervision_requirement: draft.supervision_requirement.trim() || null,
      known_triggers: splitCsv(draft.triggers_text),
      calming_strategies: splitCsv(draft.calming_text),
      safety_instructions: draft.safety_instructions.trim() || null,
    }

    try {
      const res = await fetch(`/api/care/profile/${encodeURIComponent(trimmed)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`)
      }
      setProfile(data)
      if (typeof onProfileLoaded === 'function') {
        onProfileLoaded(data)
      }
      setEditingProfile(false)
      setStatusMsg('Patient care profile saved.')
    } catch (err) {
      setErrorMsg(`Unable to save care profile: ${err.message}`)
    } finally {
      setSavingProfile(false)
    }
  }

  const handleSaveClinical = async (e) => {
    e.preventDefault()
    const trimmed = (userId || '').trim()
    if (!trimmed || !clinForm.title.trim()) return
    setSavingClinical(true)
    setErrorMsg(null)
    setStatusMsg(null)

    try {
      const res = await fetch(`/api/care/clinical/${encodeURIComponent(trimmed)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          record_type: clinForm.record_type,
          title: clinForm.title.trim(),
          clinical_stage: clinForm.clinical_stage.trim() || null,
          certainty_status: clinForm.certainty_status,
          source_label: clinForm.source_label.trim() || null,
          details: clinForm.details.trim() || null,
          supersedes_record_id: supersedeTargetId || null,
        }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`)
      }
      setShowClinicalForm(false)
      setSupersedeTargetId(null)
      setClinForm({
        record_type: 'MEDICAL_INSTRUCTION',
        title: '',
        clinical_stage: '',
        certainty_status:
          userRole === 'clinician' ? 'CLINICIAN_CONFIRMED' : 'TRANSCRIBED_FROM_CLINICIAN_DOCUMENT',
        source_label: '',
        details: '',
      })
      setStatusMsg('Clinical record added with full provenance.')
      await loadData()
    } catch (err) {
      setErrorMsg(`Unable to add clinical record: ${err.message}`)
    } finally {
      setSavingClinical(false)
    }
  }

  const contacts = profile?.emergency_contacts || []
  const allergies = profile?.allergies || []
  const calming = profile?.calming_strategies || []
  const triggers = profile?.known_triggers || []

  return (
    <div className="panel patient-care-profile-panel" role="region" aria-label="Patient Information and Care Plan">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">🩺 Patient Info &amp; Care Plan</h2>
          <p className="panel-subtitle" style={{ margin: 0, fontSize: '12px', color: '#64748b' }}>
            Essential medical context, emergency contacts, and calming guidance for {userId}
          </p>
        </div>
        {canManageSafety && !editingProfile && (
          <button type="button" className="btn btn-secondary btn-sm" onClick={openEditProfile}>
            Edit Care Profile
          </button>
        )}
      </div>

      {statusMsg && <div className="saved-places-success-banner">{statusMsg}</div>}
      {errorMsg && <div className="alert-error-banner" role="alert">{errorMsg}</div>}

      {loading ? (
        <div className="daily-empty-sub">Loading patient care profile...</div>
      ) : editingProfile ? (
        <form onSubmit={handleSaveProfile} className="care-profile-form" style={{ display: 'grid', gap: '10px', marginTop: '10px' }}>
          <div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <strong>Emergency Contacts</strong>
              <button type="button" className="saved-place-pick-btn" onClick={handleAddContactRow}>
                + Add Contact
              </button>
            </div>
            {draft.emergency_contacts.map((c, idx) => (
              <div key={idx} style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr auto', gap: '6px', marginTop: '6px' }}>
                <input
                  type="text"
                  placeholder="Name"
                  value={c.name}
                  onChange={(e) => {
                    const next = [...draft.emergency_contacts]
                    next[idx] = { ...next[idx], name: e.target.value }
                    setDraft({ ...draft, emergency_contacts: next })
                  }}
                />
                <input
                  type="text"
                  placeholder="Relationship"
                  value={c.relationship}
                  onChange={(e) => {
                    const next = [...draft.emergency_contacts]
                    next[idx] = { ...next[idx], relationship: e.target.value }
                    setDraft({ ...draft, emergency_contacts: next })
                  }}
                />
                <input
                  type="text"
                  placeholder="Phone"
                  value={c.phone}
                  onChange={(e) => {
                    const next = [...draft.emergency_contacts]
                    next[idx] = { ...next[idx], phone: e.target.value }
                    setDraft({ ...draft, emergency_contacts: next })
                  }}
                />
                <button
                  type="button"
                  className="btn-saved-place-cancel"
                  onClick={() =>
                    setDraft((prev) => ({
                      ...prev,
                      emergency_contacts: prev.emergency_contacts.filter((_, i) => i !== idx),
                    }))
                  }
                >
                  ×
                </button>
              </div>
            ))}
          </div>

          <label className="saved-place-field">
            <span>Allergies (one per line: Allergen | Reaction | Severity)</span>
            <textarea
              rows={2}
              value={draft.allergies_text}
              onChange={(e) => setDraft({ ...draft, allergies_text: e.target.value })}
              placeholder="Penicillin | Rash | Moderate"
            />
          </label>
          <label className="saved-place-field">
            <span>Comorbidities (comma-separated)</span>
            <input
              type="text"
              value={draft.comorbidities_text}
              onChange={(e) => setDraft({ ...draft, comorbidities_text: e.target.value })}
              placeholder="Hypertension, Diabetes"
            />
          </label>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px' }}>
            <label className="saved-place-field">
              <span>Preferred Language</span>
              <input
                type="text"
                value={draft.preferred_language}
                onChange={(e) => setDraft({ ...draft, preferred_language: e.target.value })}
              />
            </label>
            <label className="saved-place-field">
              <span>Mobility Aids</span>
              <input
                type="text"
                value={draft.mobility_aids}
                onChange={(e) => setDraft({ ...draft, mobility_aids: e.target.value })}
                placeholder="e.g. Walking cane, walker"
              />
            </label>
          </div>
          <label className="saved-place-field">
            <span>Communication Needs</span>
            <input
              type="text"
              value={draft.communication_needs}
              onChange={(e) => setDraft({ ...draft, communication_needs: e.target.value })}
              placeholder="e.g. Speak slowly, short sentences, hearing aid in left ear"
            />
          </label>
          <label className="saved-place-field">
            <span>Supervision Requirement</span>
            <input
              type="text"
              value={draft.supervision_requirement}
              onChange={(e) => setDraft({ ...draft, supervision_requirement: e.target.value })}
              placeholder="e.g. Accompanied outdoors; check-in every 2 hours"
            />
          </label>
          <label className="saved-place-field">
            <span>Baseline Cognition &amp; Mobility Notes</span>
            <textarea
              rows={2}
              value={draft.baseline_cognition_notes}
              onChange={(e) => setDraft({ ...draft, baseline_cognition_notes: e.target.value })}
              placeholder="Usual orientation, routines, and walking ability"
            />
          </label>
          <label className="saved-place-field">
            <span>Known Triggers (comma-separated)</span>
            <input
              type="text"
              value={draft.triggers_text}
              onChange={(e) => setDraft({ ...draft, triggers_text: e.target.value })}
              placeholder="Loud noises, evening dusk, unfamiliar crowds"
            />
          </label>
          <label className="saved-place-field">
            <span>Calming Strategies (comma-separated)</span>
            <input
              type="text"
              value={draft.calming_text}
              onChange={(e) => setDraft({ ...draft, calming_text: e.target.value })}
              placeholder="Play soft music, offer tea, speak calmly by name"
            />
          </label>
          <label className="saved-place-field">
            <span>Patient-Specific Safety Instructions</span>
            <textarea
              rows={2}
              value={draft.safety_instructions}
              onChange={(e) => setDraft({ ...draft, safety_instructions: e.target.value })}
              placeholder="Key precautions for responders and caregivers"
            />
          </label>
          <div style={{ display: 'flex', gap: '8px' }}>
            <button type="submit" className="btn btn-primary btn-sm" disabled={savingProfile}>
              {savingProfile ? 'Saving...' : 'Save Care Profile'}
            </button>
            <button type="button" className="btn-saved-place-cancel" onClick={() => setEditingProfile(false)}>
              Cancel
            </button>
          </div>
        </form>
      ) : (
        <div style={{ display: 'grid', gap: '10px', marginTop: '10px' }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '10px' }}>
            <div className="care-summary-box" style={{ padding: '10px', background: '#f8fafc', borderRadius: '8px', border: '1px solid #e2e8f0' }}>
              <strong>Emergency Contacts</strong>
              {contacts.length === 0 ? (
                <div className="daily-empty-sub">No emergency contacts recorded yet.</div>
              ) : (
                <ul style={{ margin: '6px 0 0', paddingLeft: '16px', fontSize: '13px' }}>
                  {contacts.map((c, idx) => (
                    <li key={idx}>
                      <strong>{c.name}</strong> ({c.relationship}) — {c.phone}
                    </li>
                  ))}
                </ul>
              )}
            </div>

            <div className="care-summary-box" style={{ padding: '10px', background: '#f8fafc', borderRadius: '8px', border: '1px solid #e2e8f0' }}>
              <strong>Allergies &amp; Precautions</strong>
              {allergies.length === 0 && !profile?.safety_instructions ? (
                <div className="daily-empty-sub">No allergies or precautions recorded yet.</div>
              ) : (
                <div style={{ fontSize: '13px', marginTop: '6px' }}>
                  {allergies.length > 0 && (
                    <div>
                      <strong>Allergies:</strong>{' '}
                      {allergies.map((a) => `${a.allergen}${a.reaction ? ` (${a.reaction})` : ''}`).join(', ')}
                    </div>
                  )}
                  {profile?.supervision_requirement && (
                    <div style={{ marginTop: '4px' }}>
                      <strong>Supervision:</strong> {profile.supervision_requirement}
                    </div>
                  )}
                  {profile?.safety_instructions && (
                    <div style={{ marginTop: '4px' }}>
                      <strong>Safety Notes:</strong> {profile.safety_instructions}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          {(profile?.communication_needs || profile?.mobility_aids || calming.length > 0 || triggers.length > 0) && (
            <div style={{ padding: '10px', background: '#f8fafc', borderRadius: '8px', border: '1px solid #e2e8f0', fontSize: '13px' }}>
              {profile?.communication_needs && (
                <div><strong>Communication:</strong> {profile.communication_needs}</div>
              )}
              {profile?.mobility_aids && (
                <div><strong>Mobility Aids:</strong> {profile.mobility_aids}</div>
              )}
              {triggers.length > 0 && (
                <div><strong>Known Triggers:</strong> {triggers.join(', ')}</div>
              )}
              {calming.length > 0 && (
                <div><strong>Calming Strategies:</strong> {calming.join(', ')}</div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Append-Only Clinical Diagnoses & Medical Instructions */}
      <div style={{ marginTop: '14px', borderTop: '1px solid #e2e8f0', paddingTop: '12px' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
          <strong>Clinical Context &amp; Medical Instructions</strong>
          {canManageSafety && !showClinicalForm && (
            <button
              type="button"
              className="saved-place-pick-btn"
              onClick={() => {
                setSupersedeTargetId(null)
                setShowClinicalForm(true)
              }}
            >
              + Add Clinical Entry
            </button>
          )}
        </div>

        {showClinicalForm && canManageSafety && (
          <form onSubmit={handleSaveClinical} className="saved-place-form" style={{ marginBottom: '10px' }}>
            <div style={{ fontSize: '12px', color: '#475569', marginBottom: '6px' }}>
              {supersedeTargetId
                ? 'Adding updated entry to supersede prior record (history is preserved).'
                : 'Records are append-only to preserve medical history and provenance.'}
            </div>
            <div className="saved-place-form-grid">
              <label className="saved-place-field">
                <span>Entry Type</span>
                <select
                  value={clinForm.record_type}
                  onChange={(e) => setClinForm({ ...clinForm, record_type: e.target.value })}
                >
                  <option value="DIAGNOSIS">Diagnosis</option>
                  <option value="DEMENTIA_STAGE">Dementia / Cognitive Stage</option>
                  <option value="MEDICAL_INSTRUCTION">Medical Instruction</option>
                  <option value="CLINICAL_NOTE">Clinical Note</option>
                </select>
              </label>
              <label className="saved-place-field">
                <span>Source / Verification</span>
                <select
                  value={clinForm.certainty_status}
                  onChange={(e) => setClinForm({ ...clinForm, certainty_status: e.target.value })}
                >
                  {userRole === 'clinician' && (
                    <option value="CLINICIAN_CONFIRMED">Clinician Confirmed</option>
                  )}
                  <option value="TRANSCRIBED_FROM_CLINICIAN_DOCUMENT">From Clinician Document</option>
                  <option value="CAREGIVER_REPORTED">Caregiver Reported</option>
                  <option value="SUSPECTED">Suspected</option>
                </select>
              </label>
            </div>
            <label className="saved-place-field">
              <span>Title *</span>
              <input
                type="text"
                required
                value={clinForm.title}
                onChange={(e) => setClinForm({ ...clinForm, title: e.target.value })}
                placeholder="e.g. Moderate Alzheimer's disease or Fall precautions"
              />
            </label>
            <div className="saved-place-form-grid">
              <label className="saved-place-field">
                <span>Stage (if clinically documented)</span>
                <input
                  type="text"
                  value={clinForm.clinical_stage}
                  onChange={(e) => setClinForm({ ...clinForm, clinical_stage: e.target.value })}
                  placeholder="Optional"
                />
              </label>
              <label className="saved-place-field">
                <span>Document / Clinician Reference</span>
                <input
                  type="text"
                  value={clinForm.source_label}
                  onChange={(e) => setClinForm({ ...clinForm, source_label: e.target.value })}
                  placeholder="e.g. Dr. Patel Discharge Summary"
                />
              </label>
            </div>
            <label className="saved-place-field">
              <span>Details</span>
              <textarea
                rows={2}
                value={clinForm.details}
                onChange={(e) => setClinForm({ ...clinForm, details: e.target.value })}
              />
            </label>
            <div style={{ display: 'flex', gap: '8px' }}>
              <button type="submit" className="btn btn-primary btn-sm" disabled={savingClinical}>
                {savingClinical ? 'Saving...' : 'Save Clinical Entry'}
              </button>
              <button
                type="button"
                className="btn-saved-place-cancel"
                onClick={() => {
                  setShowClinicalForm(false)
                  setSupersedeTargetId(null)
                }}
              >
                Cancel
              </button>
            </div>
          </form>
        )}

        {clinicalRecords.length === 0 ? (
          <div className="daily-empty-sub">No clinical diagnoses or instructions recorded yet.</div>
        ) : (
          <div style={{ display: 'grid', gap: '8px' }}>
            {clinicalRecords.map((rec) => {
              const badge = CERTAINTY_LABELS[rec.certainty_status] || {
                label: rec.certainty_status,
                tone: 'badge-reported',
              }
              return (
                <div
                  key={rec.record_id}
                  style={{
                    padding: '8px 10px',
                    borderRadius: '8px',
                    border: '1px solid #e2e8f0',
                    background: rec.superseded_at ? '#f8fafc' : '#ffffff',
                    opacity: rec.superseded_at ? 0.72 : 1,
                    fontSize: '13px',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: '6px' }}>
                    <div>
                      <strong>{rec.title}</strong>{' '}
                      <span style={{ fontSize: '11px', color: '#64748b' }}>
                        · {RECORD_TYPE_LABELS[rec.record_type] || rec.record_type}
                        {rec.clinical_stage ? ` · ${rec.clinical_stage}` : ''}
                      </span>
                    </div>
                    <span
                      style={{
                        fontSize: '11px',
                        fontWeight: 600,
                        padding: '2px 6px',
                        borderRadius: '4px',
                        background: rec.certainty_status === 'CLINICIAN_CONFIRMED' ? '#dcfce7' : '#fef3c7',
                        color: rec.certainty_status === 'CLINICIAN_CONFIRMED' ? '#166534' : '#92400e',
                      }}
                    >
                      {badge.label}
                    </span>
                  </div>
                  {rec.details && <div style={{ marginTop: '4px', color: '#334155' }}>{rec.details}</div>}
                  <div style={{ marginTop: '4px', fontSize: '11px', color: '#64748b', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span>
                      Recorded by {rec.author_id} ({rec.author_role})
                      {rec.source_label ? ` · Ref: ${rec.source_label}` : ''}
                      {rec.superseded_at ? ' · Superseded' : ''}
                    </span>
                    {canManageSafety && !rec.superseded_at && (
                      <button
                        type="button"
                        className="saved-place-action-btn"
                        onClick={() => {
                          setSupersedeTargetId(rec.record_id)
                          setClinForm({
                            record_type: rec.record_type,
                            title: rec.title,
                            clinical_stage: rec.clinical_stage || '',
                            certainty_status:
                              userRole === 'clinician'
                                ? 'CLINICIAN_CONFIRMED'
                                : 'TRANSCRIBED_FROM_CLINICIAN_DOCUMENT',
                            source_label: rec.source_label || '',
                            details: rec.details || '',
                          })
                          setShowClinicalForm(true)
                        }}
                      >
                        Update / Supersede
                      </button>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>
    </div>
  )
}
