import React, { useEffect, useRef, useState } from 'react'

export default function DischargeTasksPanel({
  userId,
  userRole,
  canManageSafety = false,
}) {
  const activeUserRef = useRef((userId || '').trim())
  const abortControllerRef = useRef(null)
  const requestGenRef = useRef(0)
  const [discharge, setDischarge] = useState(null)
  const [tasks, setTasks] = useState([])
  const [loading, setLoading] = useState(false)
  const [errorMsg, setErrorMsg] = useState(null)
  const [statusMsg, setStatusMsg] = useState(null)

  const [showDischargeForm, setShowDischargeForm] = useState(false)
  const [savingDischarge, setSavingDischarge] = useState(false)
  const [disForm, setDisForm] = useState({
    destination: '',
    discharge_summary: '',
    home_care_instructions: '',
    readiness_text: '',
  })

  const [newTaskTitle, setNewTaskTitle] = useState('')
  const [savingTask, setSavingTask] = useState(false)

  const loadData = async (targetUserId = userId) => {
    const trimmed = (targetUserId || '').trim()
    if (abortControllerRef.current) {
      abortControllerRef.current.abort()
    }
    const reqGen = ++requestGenRef.current
    if (!trimmed) {
      setDischarge(null)
      setTasks([])
      setLoading(false)
      return
    }
    const controller = new AbortController()
    abortControllerRef.current = controller
    setLoading(true)
    setErrorMsg(null)
    try {
      const [disRes, taskRes] = await Promise.all([
        fetch(`/api/care/discharge/${encodeURIComponent(trimmed)}`, { signal: controller.signal }),
        fetch(`/api/care/tasks/${encodeURIComponent(trimmed)}`, { signal: controller.signal }),
      ])
      if (activeUserRef.current !== trimmed || requestGenRef.current !== reqGen) return
      if (disRes.ok) {
        const disData = await disRes.json()
        if (activeUserRef.current !== trimmed || requestGenRef.current !== reqGen) return
        setDischarge(disData)
      }
      if (taskRes.ok) {
        const tData = await taskRes.json()
        if (activeUserRef.current !== trimmed || requestGenRef.current !== reqGen) return
        setTasks(Array.isArray(tData) ? tData : [])
      }
    } catch (err) {
      if (err?.name === 'AbortError') return
      if (activeUserRef.current === trimmed && requestGenRef.current === reqGen) {
        setErrorMsg(`Unable to load discharge & tasks: ${err.message}`)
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
    setDischarge(null)
    setTasks([])
    setShowDischargeForm(false)
    setStatusMsg(null)
    setErrorMsg(null)
    loadData(trimmed)
    return () => {
      if (abortControllerRef.current) {
        abortControllerRef.current.abort()
      }
    }
  }, [userId])

  const canAuthorPlans = canManageSafety || userRole === 'clinician'

  const handleSaveDischarge = async (e) => {
    e.preventDefault()
    const trimmed = (userId || '').trim()
    if (!trimmed) return
    setSavingDischarge(true)
    setErrorMsg(null)
    setStatusMsg(null)

    const items = disForm.readiness_text
      .split('\n')
      .map((l) => l.trim())
      .filter(Boolean)
      .map((line, idx) => {
        const [description, reqFlag, responsible] = line.split('|').map((s) => s.trim())
        return {
          item_id: `item_${idx + 1}`,
          description,
          required: reqFlag ? reqFlag.toLowerCase() !== 'optional' : true,
          responsible_person: responsible || null,
          status: 'PENDING',
        }
      })

    try {
      const res = await fetch(`/api/care/discharge/${encodeURIComponent(trimmed)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          destination: disForm.destination.trim() || null,
          discharge_summary: disForm.discharge_summary.trim() || null,
          home_care_instructions: disForm.home_care_instructions.trim() || null,
          readiness_items: items,
        }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`)
      }
      setDischarge(data)
      setShowDischargeForm(false)
      setStatusMsg('Discharge plan saved.')
    } catch (err) {
      setErrorMsg(`Unable to save discharge plan: ${err.message}`)
    } finally {
      setSavingDischarge(false)
    }
  }

  const handleToggleReadinessItem = async (itemId, nextStatus) => {
    const trimmed = (userId || '').trim()
    if (!trimmed || !discharge?.discharge_id) return
    setErrorMsg(null)
    try {
      const res = await fetch(
        `/api/care/discharge/${encodeURIComponent(trimmed)}/${encodeURIComponent(discharge.discharge_id)}/readiness/${encodeURIComponent(itemId)}/acknowledge?status_value=${encodeURIComponent(nextStatus)}`,
        { method: 'POST' }
      )
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`)
      }
      setDischarge(data)
    } catch (err) {
      setErrorMsg(`Unable to update readiness item: ${err.message}`)
    }
  }

  const handleCreateTask = async (e) => {
    e.preventDefault()
    const trimmed = (userId || '').trim()
    if (!trimmed || !newTaskTitle.trim()) return
    setSavingTask(true)
    setErrorMsg(null)
    try {
      const res = await fetch(`/api/care/tasks/${encodeURIComponent(trimmed)}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title: newTaskTitle.trim(), category: 'DAILY_CARE' }),
      })
      if (!res.ok) {
        const d = await res.json().catch(() => ({}))
        throw new Error(d.detail || `HTTP ${res.status}`)
      }
      setNewTaskTitle('')
      await loadData()
    } catch (err) {
      setErrorMsg(`Unable to create task: ${err.message}`)
    } finally {
      setSavingTask(false)
    }
  }

  const handleUpdateTaskStatus = async (taskId, nextStatus) => {
    const trimmed = (userId || '').trim()
    if (!trimmed || !taskId) return
    setErrorMsg(null)
    try {
      const res = await fetch(
        `/api/care/tasks/${encodeURIComponent(trimmed)}/${encodeURIComponent(taskId)}`,
        {
          method: 'PATCH',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ status: nextStatus }),
        }
      )
      if (!res.ok) {
        const d = await res.json().catch(() => ({}))
        throw new Error(d.detail || `HTTP ${res.status}`)
      }
      await loadData()
    } catch (err) {
      setErrorMsg(`Unable to update task: ${err.message}`)
    }
  }

  return (
    <div className="panel discharge-tasks-panel" role="region" aria-label="Discharge Readiness and Care Tasks">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">🏥 Discharge &amp; Care Tasks</h2>
          <p className="panel-subtitle" style={{ margin: 0, fontSize: '12px', color: '#64748b' }}>
            {discharge?.clinical_approval_disclaimer ||
              'Checklist completion tracks caregiver preparation only and does not constitute clinical discharge approval.'}
          </p>
        </div>
        {canAuthorPlans && !showDischargeForm && (
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => setShowDischargeForm(true)}
          >
            {discharge?.discharge_id ? 'Update Discharge Plan' : '+ Set Discharge Plan'}
          </button>
        )}
      </div>

      {statusMsg && <div className="saved-places-success-banner">{statusMsg}</div>}
      {errorMsg && <div className="alert-error-banner" role="alert">{errorMsg}</div>}

      {showDischargeForm && canAuthorPlans && (
        <form onSubmit={handleSaveDischarge} className="saved-place-form" style={{ marginTop: '10px' }}>
          <label className="saved-place-field">
            <span>Discharge Destination</span>
            <input
              type="text"
              value={disForm.destination}
              onChange={(e) => setDisForm({ ...disForm, destination: e.target.value })}
              placeholder="e.g. Daughter's Home"
            />
          </label>
          <label className="saved-place-field">
            <span>Discharge Summary</span>
            <textarea
              rows={2}
              value={disForm.discharge_summary}
              onChange={(e) => setDisForm({ ...disForm, discharge_summary: e.target.value })}
            />
          </label>
          <label className="saved-place-field">
            <span>Home-Care Instructions</span>
            <textarea
              rows={2}
              value={disForm.home_care_instructions}
              onChange={(e) => setDisForm({ ...disForm, home_care_instructions: e.target.value })}
            />
          </label>
          <label className="saved-place-field">
            <span>Readiness Items (one per line: Description | required or optional | Responsible)</span>
            <textarea
              rows={3}
              value={disForm.readiness_text}
              onChange={(e) => setDisForm({ ...disForm, readiness_text: e.target.value })}
              placeholder="Confirm evening supervision | required | Primary Caregiver"
            />
          </label>
          <div style={{ display: 'flex', gap: '8px' }}>
            <button type="submit" className="btn btn-primary btn-sm" disabled={savingDischarge}>
              {savingDischarge ? 'Saving...' : 'Save Discharge Plan'}
            </button>
            <button type="button" className="btn-saved-place-cancel" onClick={() => setShowDischargeForm(false)}>
              Cancel
            </button>
          </div>
        </form>
      )}

      {!loading && discharge?.discharge_id && (
        <div style={{ marginTop: '10px', padding: '10px', borderRadius: '8px', background: '#f8fafc', border: '1px solid #e2e8f0', fontSize: '13px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <strong>Readiness Status: {discharge.readiness_status}</strong>
            <span style={{ fontSize: '12px', color: '#475569' }}>
              {discharge.required_completed}/{discharge.required_total} required completed
            </span>
          </div>
          {discharge.destination && <div style={{ marginTop: '4px' }}>Destination: {discharge.destination}</div>}
          {discharge.home_care_instructions && <div style={{ marginTop: '4px' }}>{discharge.home_care_instructions}</div>}
          {(discharge.readiness_items || []).length > 0 && (
            <div style={{ display: 'grid', gap: '6px', marginTop: '8px' }}>
              {discharge.readiness_items.map((item) => (
                <div key={item.item_id} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px' }}>
                  <span>
                    {item.status === 'DONE' ? '✓' : '○'} {item.description}{' '}
                    <small style={{ color: '#64748b' }}>({item.required ? 'Required' : 'Optional'})</small>
                  </span>
                  {userRole !== 'patient' && (
                    <button
                      type="button"
                      className="saved-place-action-btn"
                      onClick={() =>
                        handleToggleReadinessItem(item.item_id, item.status === 'DONE' ? 'PENDING' : 'DONE')
                      }
                    >
                      {item.status === 'DONE' ? 'Reopen' : 'Mark Ready'}
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Care Tasks & Shift Handovers */}
      <div style={{ marginTop: '12px', borderTop: '1px solid #e2e8f0', paddingTop: '10px' }}>
        <strong style={{ fontSize: '13px' }}>Care Tasks &amp; Handovers</strong>
        {canManageSafety && (
          <form onSubmit={handleCreateTask} style={{ display: 'flex', gap: '6px', marginTop: '6px', marginBottom: '8px' }}>
            <input
              type="text"
              placeholder="Add care task (e.g. Evening hydration check)"
              value={newTaskTitle}
              onChange={(e) => setNewTaskTitle(e.target.value)}
              style={{ flex: 1 }}
            />
            <button type="submit" className="btn btn-secondary btn-sm" disabled={savingTask}>
              {savingTask ? 'Adding...' : '+ Add Task'}
            </button>
          </form>
        )}

        {tasks.length === 0 ? (
          <div className="daily-empty-sub">No care tasks recorded yet.</div>
        ) : (
          <div style={{ display: 'grid', gap: '6px' }}>
            {tasks.map((t) => (
              <div
                key={t.task_id}
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  padding: '6px 8px',
                  borderRadius: '6px',
                  border: '1px solid #e2e8f0',
                  fontSize: '13px',
                }}
              >
                <span>
                  <strong>{t.title}</strong> · <small style={{ color: '#64748b' }}>{t.status}</small>
                </span>
                {userRole !== 'patient' && t.status === 'OPEN' && (
                  <div style={{ display: 'flex', gap: '4px' }}>
                    <button
                      type="button"
                      className="saved-place-action-btn"
                      onClick={() => handleUpdateTaskStatus(t.task_id, 'DONE')}
                    >
                      Done
                    </button>
                    <button
                      type="button"
                      className="saved-place-action-btn"
                      onClick={() => handleUpdateTaskStatus(t.task_id, 'SKIPPED')}
                    >
                      Skip
                    </button>
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
