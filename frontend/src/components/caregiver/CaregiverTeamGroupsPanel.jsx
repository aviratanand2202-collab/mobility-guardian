import React, { useState, useEffect, useRef } from 'react'
import {
  CARE_GROUP_TYPES,
  CAREGIVER_ACCESS_DESCRIPTIONS,
  GROUP_MEMBER_ROLES,
  getCareGroupTypeMeta,
} from './groupRoleUtils.js'

export default function CaregiverTeamGroupsPanel({
  userId,
  userRole = 'caregiver',
  caregiverAccessLevel = 'primary_guardian',
  canManageSafety = false,
  patientConsent = null,
  activeCompanion = null,
  activeLiveGroupId = null,
  liveGroupSnapshot = null,
  onSelectLiveGroup = null,
}) {
  const [caregivers, setCaregivers] = useState([])
  const [caregiversError, setCaregiversError] = useState(null)
  const [assignEmail, setAssignEmail] = useState('')
  const [assigning, setAssigning] = useState(false)
  const [confirmRevokeId, setConfirmRevokeId] = useState(null)

  const [groups, setGroups] = useState([])
  const [groupsError, setGroupsError] = useState(null)
  const [groupFormOpen, setGroupFormOpen] = useState(false)
  const [groupName, setGroupName] = useState('')
  const [groupType, setGroupType] = useState('family')
  const [creatingGroup, setCreatingGroup] = useState(false)

  const [memberDrafts, setMemberDrafts] = useState({})
  const [actionMessage, setActionMessage] = useState(null)
  const [busyKey, setBusyKey] = useState(null)

  const caregiversUserRef = useRef((userId || '').trim())
  const groupsUserRef = useRef((userId || '').trim())
  const consentPending = patientConsent === null
  const isConsented = patientConsent == null ? true : patientConsent.isConsented !== false

  const fetchCaregivers = async (targetId = userId) => {
    const trimmed = (targetId || '').trim()
    caregiversUserRef.current = trimmed
    if (!trimmed) {
      setCaregivers([])
      return
    }
    try {
      const res = await fetch(`/api/auth/caregivers/${encodeURIComponent(trimmed)}`)
      if (caregiversUserRef.current !== trimmed) return
      if (res.ok) {
        const data = await res.json()
        if (caregiversUserRef.current !== trimmed) return
        setCaregivers(Array.isArray(data) ? data : [])
        setCaregiversError(null)
      } else if (res.status === 401 || res.status === 403 || res.status === 404) {
        setCaregivers([])
        setCaregiversError(null)
      }
    } catch (err) {
      if (caregiversUserRef.current === trimmed) {
        setCaregiversError(err.message || 'Unable to load caregiver assignments.')
      }
    }
  }

  const fetchGroups = async (targetId = userId) => {
    const trimmed = (targetId || '').trim()
    groupsUserRef.current = trimmed
    if (!trimmed || consentPending || !isConsented) {
      setGroups([])
      return
    }
    try {
      const res = await fetch(`/api/groups/patient/${encodeURIComponent(trimmed)}`)
      if (groupsUserRef.current !== trimmed) return
      if (res.ok) {
        const data = await res.json()
        if (groupsUserRef.current !== trimmed) return
        setGroups(Array.isArray(data) ? data : [])
        setGroupsError(null)
      } else {
        setGroups([])
        if (res.status !== 403 && res.status !== 404) {
          setGroupsError(`HTTP ${res.status}`)
        } else {
          setGroupsError(null)
        }
      }
    } catch (err) {
      if (groupsUserRef.current === trimmed) {
        setGroupsError(err.message || 'Unable to load care groups.')
      }
    }
  }

  useEffect(() => {
    setActionMessage(null)
    setConfirmRevokeId(null)
    setGroupFormOpen(false)
    caregiversUserRef.current = (userId || '').trim()
    groupsUserRef.current = (userId || '').trim()
    fetchCaregivers(userId)
    fetchGroups(userId)
  }, [userId, isConsented, consentPending])

  const handleAssignSecondary = async (e) => {
    e.preventDefault()
    if (!canManageSafety || assigning) return
    const trimmedPat = (userId || '').trim()
    const email = assignEmail.trim()
    if (!trimmedPat || !email) return

    setAssigning(true)
    setCaregiversError(null)
    setActionMessage(null)
    try {
      const res = await fetch('/api/auth/caregivers/assign', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          patient_id: trimmedPat,
          caregiver_email: email,
          access_level: 'secondary_caregiver',
        }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      setAssignEmail('')
      setActionMessage(`Assigned secondary caregiver (${data.caregiver_id}).`)
      await fetchCaregivers(trimmedPat)
    } catch (err) {
      setCaregiversError(`Assign failed: ${err.message}`)
    } finally {
      setAssigning(false)
    }
  }

  const handleRevokeSecondary = async (caregiverId) => {
    if (!canManageSafety || !caregiverId) return
    const trimmedPat = (userId || '').trim()
    setBusyKey(`revoke:${caregiverId}`)
    setCaregiversError(null)
    setActionMessage(null)
    try {
      const res = await fetch('/api/auth/caregivers/revoke', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          patient_id: trimmedPat,
          caregiver_id: caregiverId,
        }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      setConfirmRevokeId(null)
      setActionMessage(`Revoked secondary caregiver (${caregiverId}).`)
      await fetchCaregivers(trimmedPat)
    } catch (err) {
      setCaregiversError(`Revoke failed: ${err.message}`)
    } finally {
      setBusyKey(null)
    }
  }

  const handleCreateGroup = async (e) => {
    e.preventDefault()
    if (!canManageSafety || !isConsented || creatingGroup) return
    const trimmedPat = (userId || '').trim()
    const cleanName = groupName.trim()
    if (!trimmedPat || !cleanName) return

    setCreatingGroup(true)
    setGroupsError(null)
    setActionMessage(null)
    try {
      const res = await fetch('/api/groups', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: cleanName,
          group_type: groupType,
          primary_patient_id: trimmedPat,
          members: [],
        }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      setGroupName('')
      setGroupFormOpen(false)
      setActionMessage(`Created group "${data.name}".`)
      await fetchGroups(trimmedPat)
    } catch (err) {
      setGroupsError(`Create group failed: ${err.message}`)
    } finally {
      setCreatingGroup(false)
    }
  }

  const handleAddMember = async (groupId) => {
    if (!canManageSafety) return
    const trimmedPat = (userId || '').trim()
    const draft = memberDrafts[groupId] || {}
    const memberId = (draft.member_id || '').trim()
    const displayLabel = (draft.display_label || memberId).trim()
    const memberRole = draft.member_role || 'secondary_companion'
    const linkCompanion = Boolean(draft.link_active_companion && activeCompanion?.session_id)
    if (!memberId || !displayLabel) return

    setBusyKey(`add:${groupId}`)
    setGroupsError(null)
    setActionMessage(null)
    try {
      const res = await fetch(`/api/groups/${encodeURIComponent(groupId)}/members`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          member_id: memberId,
          display_label: displayLabel,
          member_role: memberRole,
          companion_session_id: linkCompanion ? activeCompanion.session_id : null,
        }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      setMemberDrafts((prev) => ({ ...prev, [groupId]: {} }))
      setActionMessage(`Added "${displayLabel}" to group.`)
      await fetchGroups(trimmedPat)
    } catch (err) {
      setGroupsError(`Add member failed: ${err.message}`)
    } finally {
      setBusyKey(null)
    }
  }

  const handleRemoveMember = async (groupId, memberId) => {
    if (!canManageSafety) return
    const trimmedPat = (userId || '').trim()
    setBusyKey(`rm:${groupId}:${memberId}`)
    setGroupsError(null)
    try {
      const res = await fetch(
        `/api/groups/${encodeURIComponent(groupId)}/members/${encodeURIComponent(memberId)}`,
        { method: 'DELETE' }
      )
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      await fetchGroups(trimmedPat)
    } catch (err) {
      setGroupsError(`Remove member failed: ${err.message}`)
    } finally {
      setBusyKey(null)
    }
  }

  const handleDeleteGroup = async (groupId) => {
    if (!canManageSafety) return
    const trimmedPat = (userId || '').trim()
    setBusyKey(`del:${groupId}`)
    setGroupsError(null)
    try {
      const res = await fetch(`/api/groups/${encodeURIComponent(groupId)}`, { method: 'DELETE' })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`)
      if (activeLiveGroupId === groupId && onSelectLiveGroup) {
        onSelectLiveGroup(null)
      }
      await fetchGroups(trimmedPat)
    } catch (err) {
      setGroupsError(`Delete group failed: ${err.message}`)
    } finally {
      setBusyKey(null)
    }
  }

  const roleSummary =
    userRole === 'patient'
      ? CAREGIVER_ACCESS_DESCRIPTIONS.patient
      : caregiverAccessLevel === 'secondary_caregiver'
      ? CAREGIVER_ACCESS_DESCRIPTIONS.secondary_caregiver
      : CAREGIVER_ACCESS_DESCRIPTIONS.primary_guardian

  return (
    <div className="panel team-groups-card" role="region" aria-label="Caregiver Team and Multi-Member Groups">
      <div className="panel-header">
        <h2 className="panel-title">👨‍👩‍👧‍👦 Caregiver Roles &amp; Groups</h2>
        <span className="badge-count">
          {userRole === 'patient'
            ? 'Patient View'
            : caregiverAccessLevel === 'secondary_caregiver'
            ? 'Secondary (Read-Only Config)'
            : 'Primary Guardian'}
        </span>
      </div>

      <div className="saved-places-readonly-note">{roleSummary}</div>
      {actionMessage && <div className="saved-places-success-banner">{actionMessage}</div>}

      {/* 1. Caregiver Role Assignments */}
      <div className="team-groups-section">
        <div className="team-section-header">
          <strong>Assigned Caregivers</strong>
          <span className="team-subcount">{caregivers.length} linked</span>
        </div>

        {caregiversError && <div className="alert-error-banner">{caregiversError}</div>}

        {caregivers.length === 0 ? (
          <div className="daily-empty-sub">No caregiver links visible for this session.</div>
        ) : (
          <div className="team-caregivers-list">
            {caregivers.map((cg) => {
              const isPrimary = cg.access_level === 'primary_guardian'
              const isConfirming = confirmRevokeId === cg.caregiver_id
              return (
                <div key={cg.caregiver_id} className="team-caregiver-row">
                  <div className="team-caregiver-info">
                    <span className={`team-role-pill ${isPrimary ? 'role-primary' : 'role-secondary'}`}>
                      {isPrimary ? 'Primary' : 'Secondary'}
                    </span>
                    <span className="team-caregiver-name">
                      {cg.display_name || cg.caregiver_id}
                      {cg.email ? ` (${cg.email})` : ''}
                    </span>
                  </div>
                  {canManageSafety && !isPrimary && (
                    <div className="saved-place-item-actions">
                      {isConfirming ? (
                        <>
                          <button
                            type="button"
                            className="saved-place-action-btn btn-danger-confirm"
                            disabled={busyKey === `revoke:${cg.caregiver_id}`}
                            onClick={() => handleRevokeSecondary(cg.caregiver_id)}
                          >
                            Confirm Revoke
                          </button>
                          <button
                            type="button"
                            className="saved-place-action-btn"
                            onClick={() => setConfirmRevokeId(null)}
                          >
                            Cancel
                          </button>
                        </>
                      ) : (
                        <button
                          type="button"
                          className="saved-place-action-btn btn-danger-subtle"
                          onClick={() => setConfirmRevokeId(cg.caregiver_id)}
                        >
                          Revoke
                        </button>
                      )}
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        )}

        {canManageSafety && (
          <form className="team-assign-form" onSubmit={handleAssignSecondary}>
            <input
              type="email"
              placeholder="Assign secondary caregiver by email"
              aria-label="Secondary Caregiver Email"
              value={assignEmail}
              onChange={(e) => setAssignEmail(e.target.value)}
              required
            />
            <button type="submit" className="btn-saved-place-add" disabled={assigning}>
              {assigning ? 'Assigning...' : '+ Assign Secondary'}
            </button>
          </form>
        )}
      </div>

      {/* 2. Multi-Member Persistent Groups */}
      <div className="team-groups-section">
        <div className="team-section-header">
          <strong>Care &amp; Trip Groups</strong>
          {canManageSafety && !groupFormOpen && (
            <button
              type="button"
              className="saved-place-pick-btn"
              disabled={!isConsented}
              onClick={() => setGroupFormOpen(true)}
            >
              + New Group
            </button>
          )}
        </div>

        {groupsError && <div className="alert-error-banner">{groupsError}</div>}

        {groupFormOpen && canManageSafety && (
          <form className="saved-place-form" onSubmit={handleCreateGroup}>
            <div className="saved-place-form-header">
              <strong>Create Persistent Group</strong>
              <button
                type="button"
                className="btn-saved-place-cancel"
                onClick={() => setGroupFormOpen(false)}
              >
                Cancel
              </button>
            </div>
            <div className="saved-place-form-grid">
              <label className="saved-place-field">
                <span>Group Name</span>
                <input
                  type="text"
                  maxLength={100}
                  placeholder="e.g. Weekend Family Outing"
                  value={groupName}
                  onChange={(e) => setGroupName(e.target.value)}
                  required
                />
              </label>
              <label className="saved-place-field">
                <span>Group Type</span>
                <select value={groupType} onChange={(e) => setGroupType(e.target.value)}>
                  {CARE_GROUP_TYPES.map((t) => (
                    <option key={t.value} value={t.value}>
                      {t.icon} {t.label}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <button type="submit" className="btn btn-primary btn-sm" disabled={creatingGroup}>
              {creatingGroup ? 'Creating...' : 'Create Group'}
            </button>
          </form>
        )}

        {!isConsented ? (
          <div className="daily-empty-sub">Groups paused until patient consent is recorded.</div>
        ) : groups.length === 0 ? (
          <div className="daily-empty-sub">No care groups configured for this patient.</div>
        ) : (
          <div className="team-groups-list">
            {groups.map((grp) => {
              const typeMeta = getCareGroupTypeMeta(grp.group_type)
              const isShowingLive = activeLiveGroupId === grp.group_id
              const draft = memberDrafts[grp.group_id] || {}
              return (
                <div key={grp.group_id} className="team-group-item">
                  <div className="saved-place-item-top">
                    <div className="saved-place-title-wrap">
                      <span className="daily-event-chip">
                        {typeMeta.icon} {typeMeta.label}
                      </span>
                      <strong>{grp.name}</strong>
                    </div>
                    <span className="team-subcount">{grp.members.length} members</span>
                  </div>

                  <div className="team-member-chips">
                    {grp.members.map((m) => (
                      <span key={m.member_id} className="saved-place-vertex-chip">
                        {m.display_label} ({m.member_role})
                        {canManageSafety && m.member_id !== grp.primary_patient_id && (
                          <button
                            type="button"
                            className="team-member-remove-btn"
                            title={`Remove ${m.display_label}`}
                            onClick={() => handleRemoveMember(grp.group_id, m.member_id)}
                          >
                            ×
                          </button>
                        )}
                      </span>
                    ))}
                  </div>

                  {isShowingLive && liveGroupSnapshot && (
                    <div className="team-live-cohesion-strip">
                      Live Cohesion: <strong>{liveGroupSnapshot.overall_cohesion_status}</strong>
                    </div>
                  )}

                  {canManageSafety && (
                    <div className="team-add-member-row">
                      <input
                        type="text"
                        placeholder="Member ID"
                        aria-label={`Member ID for ${grp.name}`}
                        value={draft.member_id || ''}
                        onChange={(e) =>
                          setMemberDrafts((prev) => ({
                            ...prev,
                            [grp.group_id]: { ...draft, member_id: e.target.value },
                          }))
                        }
                      />
                      <input
                        type="text"
                        placeholder="Display label"
                        aria-label={`Display label for ${grp.name}`}
                        value={draft.display_label || ''}
                        onChange={(e) =>
                          setMemberDrafts((prev) => ({
                            ...prev,
                            [grp.group_id]: { ...draft, display_label: e.target.value },
                          }))
                        }
                      />
                      <select
                        value={draft.member_role || 'secondary_companion'}
                        onChange={(e) =>
                          setMemberDrafts((prev) => ({
                            ...prev,
                            [grp.group_id]: { ...draft, member_role: e.target.value },
                          }))
                        }
                      >
                        {GROUP_MEMBER_ROLES.map((r) => (
                          <option key={r.value} value={r.value}>
                            {r.label}
                          </option>
                        ))}
                      </select>
                      {activeCompanion?.session_id && (
                        <label className="saved-place-checkbox">
                          <input
                            type="checkbox"
                            checked={Boolean(draft.link_active_companion)}
                            onChange={(e) =>
                              setMemberDrafts((prev) => ({
                                ...prev,
                                [grp.group_id]: {
                                  ...draft,
                                  link_active_companion: e.target.checked,
                                },
                              }))
                            }
                          />
                          <span>Link active companion GPS</span>
                        </label>
                      )}
                      <button
                        type="button"
                        className="saved-place-action-btn"
                        disabled={busyKey === `add:${grp.group_id}`}
                        onClick={() => handleAddMember(grp.group_id)}
                      >
                        + Add Member
                      </button>
                    </div>
                  )}

                  <div className="saved-place-item-actions">
                    {typeof onSelectLiveGroup === 'function' && (
                      <button
                        type="button"
                        className={`saved-place-pick-btn ${isShowingLive ? 'picking-active' : ''}`}
                        onClick={() => onSelectLiveGroup(isShowingLive ? null : grp)}
                      >
                        {isShowingLive ? 'Exit Live Group Map' : '🗺️ Show Live Group Map'}
                      </button>
                    )}
                    {canManageSafety && (
                      <button
                        type="button"
                        className="saved-place-action-btn btn-danger-subtle"
                        disabled={busyKey === `del:${grp.group_id}`}
                        onClick={() => handleDeleteGroup(grp.group_id)}
                      >
                        Delete Group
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
