import React, { useCallback, useEffect, useMemo, useState } from 'react'
import {
  FAMILY_RELATIONSHIPS,
  formatAccessRoleLabel,
  formatMonitoringStatus,
  formatPlainAlertCopy,
  formatPlainRiskSummary,
  formatProvenanceTag,
  formatRelationshipLabel,
  formatRelativeActivity,
  getRelationshipIcon,
} from './familyUtils'

export default function FamilyDashboard({
  currentUser,
  authRequired = false,
  selectedPatientId = '',
  pendingInviteToken = null,
  onClearPendingInviteToken,
  onOpenMember,
  onMembersChanged,
}) {
  const [overview, setOverview] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [nowMs, setNowMs] = useState(Date.now())
  const [statusBanner, setStatusBanner] = useState(null)

  // Modal / panel visibility
  const [activePanel, setActivePanel] = useState(null) // 'add' | 'invite' | 'redeem' | null

  // Add Managed Loved One state
  const [managedDisplayName, setManagedDisplayName] = useState('')
  const [managedRelationship, setManagedRelationship] = useState('mother')
  const [managedPatientId, setManagedPatientId] = useState('')
  const [managedEmail, setManagedEmail] = useState('')
  const [managedPassword, setManagedPassword] = useState('')
  const [managedSubmitting, setManagedSubmitting] = useState(false)

  // Send Family Invitation state
  const [inviteTargetMode, setInviteTargetMode] = useState('email') // 'email' | 'co_caregiver' | 'patient_id'
  const [inviteEmail, setInviteEmail] = useState('')
  const [invitePatientId, setInvitePatientId] = useState('')
  const [inviteSharedPatientId, setInviteSharedPatientId] = useState('')
  const [inviteDisplayName, setInviteDisplayName] = useState('')
  const [inviteRelationship, setInviteRelationship] = useState('family_member')
  const [inviteAccessLevel, setInviteAccessLevel] = useState('secondary_caregiver')
  const [inviteSubmitting, setInviteSubmitting] = useState(false)
  const [lastCreatedInvite, setLastCreatedInvite] = useState(null)

  // Redeem Invite Code state
  const [redeemTokenInput, setRedeemTokenInput] = useState(pendingInviteToken || '')
  const [redeemLookup, setRedeemLookup] = useState(null)
  const [redeemLookupLoading, setRedeemLookupLoading] = useState(false)
  const [redeemConsentChecked, setRedeemConsentChecked] = useState(false)
  const [redeemSubmitting, setRedeemSubmitting] = useState(false)

  // Member & alert action state
  const [confirmRemoveId, setConfirmRemoveId] = useState(null)
  const [removingId, setRemovingId] = useState(null)
  const [acknowledgingAlertKey, setAcknowledgingAlertKey] = useState(null)
  const [respondingInviteId, setRespondingInviteId] = useState(null)

  const loadOverview = useCallback(async ({ silent = false } = {}) => {
    if (!silent) setLoading(true)
    setError(null)
    try {
      const res = await fetch('/api/family/overview')
      if (!res.ok) {
        const body = await res.json().catch(() => ({}))
        throw new Error(body.detail || `Could not load family overview (${res.status})`)
      }
      const data = await res.json()
      setOverview(data)
    } catch (err) {
      setError(err.message || 'Could not reach the family care service.')
    } finally {
      if (!silent) setLoading(false)
    }
  }, [])

  useEffect(() => {
    loadOverview()
    const timer = setInterval(() => {
      setNowMs(Date.now())
      loadOverview({ silent: true })
    }, 15000)
    return () => clearInterval(timer)
  }, [loadOverview])

  useEffect(() => {
    const clock = setInterval(() => setNowMs(Date.now()), 10000)
    return () => clearInterval(clock)
  }, [])

  const lookupInviteToken = useCallback(async (rawToken) => {
    const clean = (rawToken || '').trim()
    if (!clean) return
    setRedeemLookupLoading(true)
    setRedeemLookup(null)
    try {
      const res = await fetch(`/api/family/invitations/token/${encodeURIComponent(clean)}`)
      const body = await res.json().catch(() => ({}))
      if (!res.ok) {
        setStatusBanner({
          tone: 'error',
          text: body.detail || 'That invite code is invalid, already used, or expired.',
        })
        return
      }
      setRedeemLookup(body)
    } catch {
      setStatusBanner({ tone: 'error', text: 'Failed to look up invitation code.' })
    } finally {
      setRedeemLookupLoading(false)
    }
  }, [])

  useEffect(() => {
    if (pendingInviteToken) {
      setActivePanel('redeem')
      setRedeemTokenInput(pendingInviteToken)
      lookupInviteToken(pendingInviteToken)
    }
  }, [pendingInviteToken, lookupInviteToken])

  const members = useMemo(() => overview?.members || [], [overview])
  const guardianMembers = useMemo(
    () => members.filter((m) => m.access_level === 'primary_guardian'),
    [members]
  )
  const consolidatedAlerts = useMemo(() => overview?.consolidated_alerts || [], [overview])
  const incomingInvites = useMemo(() => overview?.incoming_invitations || [], [overview])
  const outgoingInvites = useMemo(() => overview?.outgoing_invitations || [], [overview])
  const summary = overview?.summary || {
    total_members: 0,
    consented_members: 0,
    pending_consent_members: 0,
    live_members: 0,
    stale_or_offline_members: 0,
    active_alert_count: 0,
    pending_invitation_count: 0,
  }

  const refreshFamilyAndAuth = async () => {
    await loadOverview({ silent: true })
    if (typeof onMembersChanged === 'function') {
      await onMembersChanged()
    }
  }

  const handleCreateManagedMember = async (e) => {
    e.preventDefault()
    if (!managedDisplayName.trim()) {
      setStatusBanner({ tone: 'error', text: 'Please enter a name for your loved one.' })
      return
    }
    setManagedSubmitting(true)
    setStatusBanner(null)
    try {
      const payload = {
        display_name: managedDisplayName.trim(),
        relationship: managedRelationship.trim() || 'family_member',
        patient_id: managedPatientId.trim() || null,
        email: managedEmail.trim() || null,
        password: managedPassword || null,
      }
      const res = await fetch('/api/family/members/managed', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const body = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(body.detail || 'Could not add family member.')
      }
      setManagedDisplayName('')
      setManagedPatientId('')
      setManagedEmail('')
      setManagedPassword('')
      setActivePanel(null)
      setStatusBanner({
        tone: 'success',
        text: `${body.display_name} was added (${body.patient_id}). Next step: complete safety consent on their profile before monitoring starts.`,
      })
      await refreshFamilyAndAuth()
    } catch (err) {
      setStatusBanner({ tone: 'error', text: err.message || 'Failed to add family member.' })
    } finally {
      setManagedSubmitting(false)
    }
  }

  const handleSendInvitation = async (e) => {
    e.preventDefault()
    const resolvedSharedPid = inviteSharedPatientId || guardianMembers[0]?.patient_id || ''
    if ((inviteTargetMode === 'email' || inviteTargetMode === 'co_caregiver') && !inviteEmail.trim()) {
      setStatusBanner({ tone: 'error', text: 'Enter the account email to invite.' })
      return
    }
    if (inviteTargetMode === 'co_caregiver' && !resolvedSharedPid) {
      setStatusBanner({
        tone: 'error',
        text: 'Select which linked loved one you are inviting this caregiver to support.',
      })
      return
    }
    if (inviteTargetMode === 'patient_id' && !invitePatientId.trim()) {
      setStatusBanner({ tone: 'error', text: 'Enter an existing Person ID to send an invite.' })
      return
    }
    setInviteSubmitting(true)
    setStatusBanner(null)
    try {
      const selectedSharedMember = guardianMembers.find((m) => m.patient_id === resolvedSharedPid)
      const payload =
        inviteTargetMode === 'co_caregiver'
          ? {
              invitee_email: inviteEmail.trim(),
              target_patient_id: resolvedSharedPid,
              member_display_name:
                inviteDisplayName.trim() || selectedSharedMember?.display_name || resolvedSharedPid,
              relationship: selectedSharedMember?.relationship || inviteRelationship || 'family_member',
              requested_access_level: 'secondary_caregiver',
            }
          : {
              invitee_email: inviteTargetMode === 'email' ? inviteEmail.trim() : null,
              target_patient_id: inviteTargetMode === 'patient_id' ? invitePatientId.trim() : null,
              member_display_name: inviteDisplayName.trim() || null,
              relationship: inviteRelationship.trim() || 'family_member',
              requested_access_level: inviteAccessLevel,
            }
      const res = await fetch('/api/family/invitations', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const body = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(body.detail || 'Could not send invitation.')
      }
      setLastCreatedInvite(body)
      setInviteEmail('')
      setInvitePatientId('')
      setInviteDisplayName('')
      setStatusBanner({
        tone: 'success',
        text: 'Family invitation sent! Share the invite code or link below if needed.',
      })
      await loadOverview({ silent: true })
    } catch (err) {
      setStatusBanner({ tone: 'error', text: err.message || 'Failed to send invitation.' })
    } finally {
      setInviteSubmitting(false)
    }
  }

  const handleRespondInvitation = async ({ invitationId, inviteToken, action, grantConsent = false }) => {
    const busyKey = invitationId || inviteToken || 'token'
    setRespondingInviteId(busyKey)
    setStatusBanner(null)
    try {
      const res = await fetch('/api/family/invitations/respond', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          invitation_id: invitationId || null,
          invite_token: inviteToken || null,
          action,
          grant_end_user_consent: grantConsent,
        }),
      })
      const body = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(body.detail || 'Could not respond to invitation.')
      }
      setRedeemLookup(null)
      setRedeemTokenInput('')
      setRedeemConsentChecked(false)
      if (typeof onClearPendingInviteToken === 'function') {
        onClearPendingInviteToken()
      }
      if (action === 'accept' && activePanel === 'redeem') {
        setActivePanel(null)
      }
      setStatusBanner({
        tone: 'success',
        text:
          action === 'accept'
            ? `Invitation accepted — ${body.linked?.patient_id || 'family member'} is now connected.`
            : 'Invitation declined.',
      })
      await refreshFamilyAndAuth()
    } catch (err) {
      setStatusBanner({ tone: 'error', text: err.message || 'Failed to respond to invitation.' })
    } finally {
      setRespondingInviteId(null)
    }
  }

  const handleCancelInvitation = async (invitationId) => {
    setRespondingInviteId(invitationId)
    setStatusBanner(null)
    try {
      const res = await fetch(`/api/family/invitations/${encodeURIComponent(invitationId)}`, {
        method: 'DELETE',
      })
      const body = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(body.detail || 'Could not cancel invitation.')
      }
      setStatusBanner({ tone: 'success', text: 'Invitation cancelled.' })
      await loadOverview({ silent: true })
    } catch (err) {
      setStatusBanner({ tone: 'error', text: err.message || 'Failed to cancel invitation.' })
    } finally {
      setRespondingInviteId(null)
    }
  }

  const handleRemoveMember = async (patientId) => {
    setRemovingId(patientId)
    setStatusBanner(null)
    try {
      const res = await fetch(
        `/api/family/members/${encodeURIComponent(patientId)}?confirm_unlink=true`,
        { method: 'DELETE' }
      )
      const body = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(body.detail || 'Could not remove family member link.')
      }
      setConfirmRemoveId(null)
      setStatusBanner({
        tone: 'success',
        text: `Removed access to ${patientId}. Live stream access has been revoked.`,
      })
      await refreshFamilyAndAuth()
    } catch (err) {
      setStatusBanner({ tone: 'error', text: err.message || 'Failed to remove family member.' })
    } finally {
      setRemovingId(null)
    }
  }

  const handleAcknowledgeFamilyAlert = async (alert) => {
    const key = `${alert.user_id}:${alert.alert_id}`
    setAcknowledgingAlertKey(key)
    try {
      const res = await fetch(
        `/api/alerts/${encodeURIComponent(alert.alert_id)}/acknowledge`,
        { method: 'POST' }
      )
      const body = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(body.detail || 'Could not mark alert as checked.')
      }
      setStatusBanner({
        tone: 'success',
        text: `Marked alert for ${alert.member_display_name || alert.user_id} as checked.`,
      })
      await loadOverview({ silent: true })
    } catch (err) {
      setStatusBanner({ tone: 'error', text: err.message || 'Failed to acknowledge alert.' })
    } finally {
      setAcknowledgingAlertKey(null)
    }
  }

  const inviteShareUrl = useMemo(() => {
    if (!lastCreatedInvite?.invite_token || typeof window === 'undefined') return ''
    return `${window.location.origin}/?family_invite=${encodeURIComponent(lastCreatedInvite.invite_token)}`
  }, [lastCreatedInvite])

  return (
    <div className="family-dashboard" data-testid="family-dashboard">
      {/* Header Banner */}
      <header className="family-hero">
        <div className="family-hero-copy">
          <div className="family-eyebrow">FAMILY CARE CIRCLE</div>
          <h1 className="family-title">Your Family Safety Overview</h1>
          <p className="family-subtitle">
            {currentUser?.email
              ? `Signed in as ${currentUser.email}. Check on everyone you care for from one calm place.`
              : 'Development preview mode — manage multiple loved ones, privacy consent, and safety updates.'}
          </p>
        </div>
        <div className="family-hero-actions">
          <button
            type="button"
            className="caregiver-btn caregiver-btn-primary"
            onClick={() => {
              setLastCreatedInvite(null)
              setActivePanel(activePanel === 'add' ? null : 'add')
            }}
          >
            + Add Loved One
          </button>
          <button
            type="button"
            className="caregiver-btn caregiver-btn-secondary"
            onClick={() => {
              setLastCreatedInvite(null)
              setActivePanel(activePanel === 'invite' ? null : 'invite')
            }}
          >
            ✉️ Send Invite
          </button>
          <button
            type="button"
            className="caregiver-btn caregiver-btn-secondary"
            onClick={() => setActivePanel(activePanel === 'redeem' ? null : 'redeem')}
          >
            🎟️ Use Invite Code
          </button>
        </div>
      </header>

      {/* Summary Strip */}
      <section className="family-summary-grid" aria-label="Family monitoring summary">
        <div className="family-stat-card">
          <span className="family-stat-label">Linked Loved Ones</span>
          <span className="family-stat-value" data-testid="family-stat-total">{summary.total_members}</span>
          <span className="family-stat-hint">
            {summary.consented_members} with active consent
          </span>
        </div>
        <div className="family-stat-card">
          <span className="family-stat-label">Live Right Now</span>
          <span className="family-stat-value family-val-live" data-testid="family-stat-live">
            {summary.live_members}
          </span>
          <span className="family-stat-hint">
            {summary.stale_or_offline_members} offline or delayed
          </span>
        </div>
        <div className="family-stat-card">
          <span className="family-stat-label">Open Safety Alerts</span>
          <span
            className={`family-stat-value ${summary.active_alert_count > 0 ? 'family-val-alert' : ''}`}
            data-testid="family-stat-alerts"
          >
            {summary.active_alert_count}
          </span>
          <span className="family-stat-hint">
            Across consented family members
          </span>
        </div>
        <div className="family-stat-card">
          <span className="family-stat-label">Consent &amp; Invites</span>
          <span className="family-stat-value" data-testid="family-stat-pending">
            {summary.pending_consent_members + summary.pending_invitation_count}
          </span>
          <span className="family-stat-hint">
            {summary.pending_consent_members} need consent · {summary.pending_invitation_count} pending invites
          </span>
        </div>
      </section>

      {statusBanner && (
        <div
          role={statusBanner.tone === 'error' ? 'alert' : 'status'}
          className={`family-banner family-banner-${statusBanner.tone}`}
        >
          <span>{statusBanner.text}</span>
          <button
            type="button"
            className="family-banner-close"
            onClick={() => setStatusBanner(null)}
            aria-label="Dismiss notification"
          >
            ✕
          </button>
        </div>
      )}

      {error && (
        <div role="alert" className="family-banner family-banner-error">
          <span>{error}</span>
          <button
            type="button"
            className="caregiver-btn caregiver-btn-secondary"
            onClick={() => loadOverview()}
          >
            Retry
          </button>
        </div>
      )}

      {/* Onboarding / Invite Drawer Panels */}
      {activePanel === 'add' && (
        <section className="panel family-action-drawer" aria-label="Add a loved one">
          <div className="panel-header">
            <h2 className="panel-title">Add a Loved One to Your Care Circle</h2>
            <button
              type="button"
              className="family-link-btn"
              onClick={() => setActivePanel(null)}
            >
              Close
            </button>
          </div>
          <p className="family-drawer-note">
            Creates an isolated profile under your Primary Guardian care. Privacy consent is still required before location or alerts are shown.
          </p>
          <form onSubmit={handleCreateManagedMember} className="family-form-grid">
            <label className="family-field">
              <span>Full Name or Nickname *</span>
              <input
                type="text"
                required
                value={managedDisplayName}
                onChange={(e) => setManagedDisplayName(e.target.value)}
                placeholder="e.g. Grandma Clara"
              />
            </label>
            <label className="family-field">
              <span>Relationship *</span>
              <select
                value={managedRelationship}
                onChange={(e) => setManagedRelationship(e.target.value)}
              >
                {FAMILY_RELATIONSHIPS.map((rel) => (
                  <option key={rel.value} value={rel.value}>
                    {rel.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="family-field">
              <span>Custom Profile ID (optional)</span>
              <input
                type="text"
                value={managedPatientId}
                onChange={(e) => setManagedPatientId(e.target.value)}
                placeholder="Auto-generated if left blank"
              />
            </label>
            <label className="family-field">
              <span>Loved One Login Email (optional)</span>
              <input
                type="email"
                value={managedEmail}
                onChange={(e) => setManagedEmail(e.target.value)}
                placeholder="Only if they will sign in themselves"
              />
            </label>
            {managedEmail.trim() && (
              <label className="family-field family-field-full">
                <span>Temporary Sign-In Password (min 10 characters) *</span>
                <input
                  type="password"
                  minLength={10}
                  required
                  value={managedPassword}
                  onChange={(e) => setManagedPassword(e.target.value)}
                  placeholder="Share securely with your loved one"
                />
              </label>
            )}
            <div className="family-form-actions family-field-full">
              <button
                type="submit"
                className="caregiver-btn caregiver-btn-primary"
                disabled={managedSubmitting}
              >
                {managedSubmitting ? 'Adding Loved One...' : 'Create Loved One Profile'}
              </button>
            </div>
          </form>
        </section>
      )}

      {activePanel === 'invite' && (
        <section className="panel family-action-drawer" aria-label="Send family invitation">
          <div className="panel-header">
            <h2 className="panel-title">Invite a Family Member or Fellow Caregiver</h2>
            <button
              type="button"
              className="family-link-btn"
              onClick={() => setActivePanel(null)}
            >
              Close
            </button>
          </div>
          <p className="family-drawer-note">
            Invite an existing account to link with your care circle. The invited person must accept before access is granted.
          </p>
          <div className="family-segmented" role="tablist" aria-label="Invite target type">
            <button
              type="button"
              role="tab"
              aria-selected={inviteTargetMode === 'email'}
              className={`family-seg-btn ${inviteTargetMode === 'email' ? 'active' : ''}`}
              onClick={() => setInviteTargetMode('email')}
            >
              Invite Loved One (Email)
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={inviteTargetMode === 'co_caregiver'}
              className={`family-seg-btn ${inviteTargetMode === 'co_caregiver' ? 'active' : ''}`}
              onClick={() => {
                setInviteTargetMode('co_caregiver')
                if (!inviteSharedPatientId && guardianMembers[0]?.patient_id) {
                  setInviteSharedPatientId(guardianMembers[0].patient_id)
                }
              }}
            >
              Invite Co-Caregiver
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={inviteTargetMode === 'patient_id'}
              className={`family-seg-btn ${inviteTargetMode === 'patient_id' ? 'active' : ''}`}
              onClick={() => setInviteTargetMode('patient_id')}
            >
              Request Access by Profile ID
            </button>
          </div>
          <form onSubmit={handleSendInvitation} className="family-form-grid">
            {inviteTargetMode === 'email' ? (
              <label className="family-field">
                <span>Existing Account Email *</span>
                <input
                  type="email"
                  required
                  value={inviteEmail}
                  onChange={(e) => setInviteEmail(e.target.value)}
                  placeholder="e.g. clara@family.org"
                />
              </label>
            ) : inviteTargetMode === 'co_caregiver' ? (
              <>
                <label className="family-field">
                  <span>Co-Caregiver Account Email *</span>
                  <input
                    type="email"
                    required
                    value={inviteEmail}
                    onChange={(e) => setInviteEmail(e.target.value)}
                    placeholder="e.g. sibling@family.org"
                  />
                </label>
                <label className="family-field">
                  <span>Share Access to Loved One *</span>
                  <select
                    value={inviteSharedPatientId || guardianMembers[0]?.patient_id || ''}
                    onChange={(e) => setInviteSharedPatientId(e.target.value)}
                    required
                  >
                    {guardianMembers.length === 0 ? (
                      <option value="">No primary-guardian members linked yet</option>
                    ) : (
                      guardianMembers.map((m) => (
                        <option key={m.patient_id} value={m.patient_id}>
                          {m.display_name || m.patient_id} ({m.patient_id})
                        </option>
                      ))
                    )}
                  </select>
                </label>
              </>
            ) : (
              <label className="family-field">
                <span>Loved One Profile ID *</span>
                <input
                  type="text"
                  required
                  value={invitePatientId}
                  onChange={(e) => setInvitePatientId(e.target.value)}
                  placeholder="e.g. clara_home_01"
                />
              </label>
            )}
            {inviteTargetMode !== 'co_caregiver' && (
              <>
                <label className="family-field">
                  <span>Relationship *</span>
                  <select
                    value={inviteRelationship}
                    onChange={(e) => setInviteRelationship(e.target.value)}
                  >
                    {FAMILY_RELATIONSHIPS.map((rel) => (
                      <option key={rel.value} value={rel.value}>
                        {rel.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="family-field">
                  <span>Friendly Display Name (optional)</span>
                  <input
                    type="text"
                    value={inviteDisplayName}
                    onChange={(e) => setInviteDisplayName(e.target.value)}
                    placeholder="How they should appear in your overview"
                  />
                </label>
                <label className="family-field">
                  <span>Caregiver Access Level</span>
                  <select
                    value={inviteAccessLevel}
                    onChange={(e) => setInviteAccessLevel(e.target.value)}
                  >
                    <option value="secondary_caregiver">Secondary Caregiver (view &amp; acknowledge)</option>
                    <option value="primary_guardian">Primary Guardian (full safety &amp; consent controls)</option>
                  </select>
                </label>
              </>
            )}
            <div className="family-form-actions family-field-full">
              <button
                type="submit"
                className="caregiver-btn caregiver-btn-primary"
                disabled={inviteSubmitting}
              >
                {inviteSubmitting ? 'Sending Invitation...' : 'Send Family Invitation'}
              </button>
            </div>
          </form>

          {lastCreatedInvite?.invite_token && (
            <div className="family-invite-share-box" data-testid="created-invite-box">
              <strong>One-Time Invite Code Ready</strong>
              <p>Share this code or link with the recipient so they can accept or decline:</p>
              <div className="family-code-row">
                <code>{lastCreatedInvite.invite_token}</code>
                <button
                  type="button"
                  className="caregiver-btn caregiver-btn-secondary"
                  onClick={() => navigator.clipboard?.writeText(lastCreatedInvite.invite_token)}
                >
                  Copy Code
                </button>
              </div>
              {inviteShareUrl && (
                <div className="family-code-row">
                  <code className="family-code-url">{inviteShareUrl}</code>
                  <button
                    type="button"
                    className="caregiver-btn caregiver-btn-secondary"
                    onClick={() => navigator.clipboard?.writeText(inviteShareUrl)}
                  >
                    Copy Link
                  </button>
                </div>
              )}
            </div>
          )}
        </section>
      )}

      {activePanel === 'redeem' && (
        <section className="panel family-action-drawer" aria-label="Accept family invitation code">
          <div className="panel-header">
            <h2 className="panel-title">Review an Invite Code</h2>
            <button
              type="button"
              className="family-link-btn"
              onClick={() => {
                setActivePanel(null)
                if (typeof onClearPendingInviteToken === 'function') {
                  onClearPendingInviteToken()
                }
              }}
            >
              Close
            </button>
          </div>
          <div className="family-redeem-bar">
            <input
              type="text"
              value={redeemTokenInput}
              onChange={(e) => setRedeemTokenInput(e.target.value)}
              placeholder="Paste invite code (e.g. fam_...)"
              aria-label="Family invite code"
            />
            <button
              type="button"
              className="caregiver-btn caregiver-btn-secondary"
              onClick={() => lookupInviteToken(redeemTokenInput)}
              disabled={redeemLookupLoading || !redeemTokenInput.trim()}
            >
              {redeemLookupLoading ? 'Checking...' : 'Check Code'}
            </button>
          </div>

          {redeemLookup && (
            <div className="family-invite-preview">
              <div>
                <strong>{redeemLookup.inviter_display_name || redeemLookup.inviter_user_id}</strong>{' '}
                invited you as <strong>{formatAccessRoleLabel(redeemLookup.requested_access_level)}</strong>
                {redeemLookup.relationship ? ` (${formatRelationshipLabel(redeemLookup.relationship)})` : ''}.
              </div>
              <div className="family-stat-hint">
                Target profile: {redeemLookup.member_display_name || redeemLookup.target_patient_id} ({redeemLookup.target_patient_id})
              </div>
              {currentUser?.role === 'patient' && (
                <label className="family-checkbox-row">
                  <input
                    type="checkbox"
                    checked={redeemConsentChecked}
                    onChange={(e) => setRedeemConsentChecked(e.target.checked)}
                  />
                  <span>Also record my end-user monitoring consent on acceptance (§2.7)</span>
                </label>
              )}
              <div className="family-form-actions">
                <button
                  type="button"
                  className="caregiver-btn caregiver-btn-primary"
                  disabled={respondingInviteId != null}
                  onClick={() =>
                    handleRespondInvitation({
                      inviteToken: redeemTokenInput.trim(),
                      action: 'accept',
                      grantConsent: redeemConsentChecked,
                    })
                  }
                >
                  Accept Invitation
                </button>
                <button
                  type="button"
                  className="caregiver-btn caregiver-btn-secondary"
                  disabled={respondingInviteId != null}
                  onClick={() =>
                    handleRespondInvitation({
                      inviteToken: redeemTokenInput.trim(),
                      action: 'decline',
                    })
                  }
                >
                  Decline
                </button>
              </div>
            </div>
          )}
        </section>
      )}

      {/* Main Layout: Member Cards + Consolidated Alerts / Pending Invites */}
      {loading && !overview ? (
        <div className="panel family-loading-box">Loading your family care overview...</div>
      ) : (
        <div className="family-main-grid">
          {/* Left: Linked Family Members */}
          <section className="family-members-column" aria-label="Linked family members">
            <div className="family-section-heading">
              <h2>Loved Ones in Your Care ({members.length})</h2>
              <span className="family-section-note">
                Select any family member to open their individual dashboard, map, safe places, and alerts.
              </span>
            </div>

            {members.length === 0 ? (
              <div className="panel family-empty-state" data-testid="family-empty-state">
                <div className="family-empty-icon" aria-hidden="true">🏡</div>
                <h3>Start Your Family Care Circle</h3>
                <p>
                  No loved ones are linked to your account yet. Add a person you care for, send an invitation to an existing member, or enter an invite code you received.
                </p>
                <div className="family-empty-steps">
                  <div><strong>1. Link a member:</strong> Create a managed profile or send an invitation.</div>
                  <div><strong>2. Record §2.7 consent:</strong> Protected location and alerts stay locked until consent is granted.</div>
                  <div><strong>3. Monitor calmly:</strong> Open any member card to configure safe places and view live updates.</div>
                </div>
                <div className="family-form-actions">
                  <button
                    type="button"
                    className="caregiver-btn caregiver-btn-primary"
                    onClick={() => setActivePanel('add')}
                  >
                    + Add Your First Loved One
                  </button>
                  <button
                    type="button"
                    className="caregiver-btn caregiver-btn-secondary"
                    onClick={() => setActivePanel('invite')}
                  >
                    Send an Invite
                  </button>
                </div>
              </div>
            ) : (
              <div className="family-cards-grid">
                {members.map((member) => {
                  const monitoring = formatMonitoringStatus(member)
                  const riskSummary = formatPlainRiskSummary(member)
                  const provenance = formatProvenanceTag(member.data_provenance)
                  const isSelected = selectedPatientId === member.patient_id
                  const isConfirmingRemove = confirmRemoveId === member.patient_id

                  return (
                    <article
                      key={member.patient_id}
                      data-testid={`family-member-card-${member.patient_id}`}
                      className={`panel family-member-card tone-${monitoring.tone} ${isSelected ? 'is-selected' : ''}`}
                    >
                      <div className="family-member-top">
                        <div className="family-member-identity">
                          <span className="family-member-avatar" aria-hidden="true">
                            {getRelationshipIcon(member.relationship)}
                          </span>
                          <div>
                            <h3 className="family-member-name">
                              {member.display_name || member.patient_id}
                            </h3>
                            <div className="family-member-meta">
                              <span>{formatRelationshipLabel(member.relationship)}</span>
                              <span>·</span>
                              <span className="family-id-chip">{member.patient_id}</span>
                            </div>
                          </div>
                        </div>
                        <div className="family-member-badges">
                          <span className={`family-status-pill status-${monitoring.tone}`}>
                            <span className="pill-dot" />
                            {monitoring.label}
                          </span>
                          <span className="family-role-pill">
                            {formatAccessRoleLabel(member.access_level)}
                          </span>
                        </div>
                      </div>

                      {member.protected_data_withheld ? (
                        <div
                          className="family-consent-lock-box"
                          data-testid={`member-consent-withheld-${member.patient_id}`}
                        >
                          <strong>Privacy Protection Active</strong>
                          <p>{monitoring.detail}</p>
                          <div className="family-lock-actions">
                            {member.access_level === 'primary_guardian' &&
                            member.consent_status !== 'PENDING_END_USER' ? (
                              <button
                                type="button"
                                className="caregiver-btn caregiver-btn-primary"
                                onClick={() => onOpenMember(member.patient_id, { openConsent: true })}
                              >
                                Complete Privacy Consent →
                              </button>
                            ) : (
                              <button
                                type="button"
                                className="caregiver-btn caregiver-btn-secondary"
                                onClick={() => onOpenMember(member.patient_id)}
                              >
                                View Consent Status →
                              </button>
                            )}
                          </div>
                        </div>
                      ) : (
                        <>
                          <div className="family-member-metrics">
                            <div className="family-mini-stat">
                              <span className="family-mini-label">Wellbeing Check</span>
                              <strong className={`family-risk-text risk-${riskSummary.tone}`}>
                                {riskSummary.label}
                              </strong>
                            </div>
                            <div className="family-mini-stat">
                              <span className="family-mini-label">Last Activity</span>
                              <strong>{formatRelativeActivity(member.last_activity_at, nowMs)}</strong>
                            </div>
                            <div className="family-mini-stat">
                              <span className="family-mini-label">Open Alerts</span>
                              <strong className={member.active_alert_count > 0 ? 'family-val-alert' : ''}>
                                {member.active_alert_count > 0
                                  ? `${member.active_alert_count} active`
                                  : 'All clear'}
                              </strong>
                            </div>
                            <div className="family-mini-stat">
                              <span className="family-mini-label">Care &amp; Meds</span>
                              <strong>
                                {member.pending_tasks_count ?? 0} tasks · {member.active_medications_count ?? 0} meds
                                {member.discharge_readiness ? ` · ${member.discharge_readiness}` : ''}
                              </strong>
                            </div>
                            <div className="family-mini-stat">
                              <span className="family-mini-label">Safe Places &amp; Devices</span>
                              <strong>
                                {member.safe_zone_count} zones · {member.active_device_count} devices
                                {member.latest_wearable?.heart_rate_bpm != null
                                  ? ` · ❤️ ${member.latest_wearable.heart_rate_bpm} bpm`
                                  : ''}
                              </strong>
                            </div>
                          </div>

                          <div className="family-member-provenance-row">
                            <span className="family-stat-hint">{monitoring.detail}</span>
                            {provenance && (
                              <span className={`family-provenance-tag prov-${provenance.tone}`}>
                                {provenance.label}
                              </span>
                            )}
                          </div>
                        </>
                      )}

                      <div className="family-member-footer">
                        <button
                          type="button"
                          className="caregiver-btn caregiver-btn-primary"
                          onClick={() => onOpenMember(member.patient_id)}
                        >
                          Open Individual Dashboard →
                        </button>

                        {!isConfirmingRemove ? (
                          <button
                            type="button"
                            className="family-link-danger"
                            onClick={() => setConfirmRemoveId(member.patient_id)}
                          >
                            Remove Access
                          </button>
                        ) : (
                          <div className="family-confirm-unlink">
                            <span>Unlink {member.display_name}?</span>
                            <button
                              type="button"
                              className="caregiver-btn caregiver-btn-danger"
                              disabled={removingId === member.patient_id}
                              onClick={() => handleRemoveMember(member.patient_id)}
                            >
                              {removingId === member.patient_id ? 'Removing...' : 'Confirm'}
                            </button>
                            <button
                              type="button"
                              className="family-link-btn"
                              onClick={() => setConfirmRemoveId(null)}
                            >
                              Cancel
                            </button>
                          </div>
                        )}
                      </div>
                    </article>
                  )
                })}
              </div>
            )}
          </section>

          {/* Right: Consolidated Alerts & Pending Invitations */}
          <aside className="family-sidebar-column">
            <section className="panel family-alerts-panel" aria-label="Consolidated family alerts">
              <div className="panel-header">
                <h2 className="panel-title">Family Safety Alerts</h2>
                <span className="badge-count">{consolidatedAlerts.length} open</span>
              </div>
              {summary.pending_consent_members > 0 && (
                <p className="family-drawer-note">
                  Alerts for members awaiting consent are hidden here for privacy.
                </p>
              )}

              {consolidatedAlerts.length === 0 ? (
                <div className="family-alerts-empty" data-testid="family-alerts-empty">
                  <span>🌿</span>
                  <p>
                    {members.length === 0
                      ? 'Alerts from consented family members will appear here.'
                      : 'No open safety alerts across your consented family members right now.'}
                  </p>
                </div>
              ) : (
                <div className="family-alert-feed">
                  {consolidatedAlerts.map((alert) => {
                    const copy = formatPlainAlertCopy(alert)
                    const busyKey = `${alert.user_id}:${alert.alert_id}`
                    const isAcknowledged = alert.status === 'ACKNOWLEDGED'
                    const isEscalated = alert.status === 'ESCALATED'
                    return (
                      <div
                        key={busyKey}
                        data-testid={`family-alert-${alert.alert_id}`}
                        className={`family-alert-item tier-${alert.alert_tier || 2}`}
                      >
                        <div className="family-alert-top">
                          <span className="family-alert-member">
                            {getRelationshipIcon(alert.relationship)}{' '}
                            <strong>{alert.member_display_name || alert.user_id}</strong>
                            {alert.relationship ? ` · ${formatRelationshipLabel(alert.relationship)}` : ''}
                          </span>
                          <span className="family-alert-time">
                            {formatRelativeActivity(alert.timestamp, nowMs)}
                          </span>
                        </div>
                        <div className="family-alert-title">{copy.title}</div>
                        <p className="family-alert-desc">{copy.description}</p>
                        <div className="family-alert-actions">
                          <span className={`family-alert-state state-${(alert.status || '').toLowerCase()}`}>
                            {isEscalated
                              ? 'Escalated'
                              : isAcknowledged
                              ? 'Checked'
                              : copy.urgency}
                          </span>
                          <div className="family-alert-buttons">
                            {alert.status === 'PENDING' ? (
                              <button
                                type="button"
                                className="family-mini-btn"
                                disabled={acknowledgingAlertKey === busyKey}
                                onClick={() => handleAcknowledgeFamilyAlert(alert)}
                              >
                                {acknowledgingAlertKey === busyKey ? 'Saving...' : 'Mark Checked'}
                              </button>
                            ) : null}
                            <button
                              type="button"
                              className="family-mini-btn primary"
                              onClick={() => onOpenMember(alert.user_id)}
                            >
                              Open Member
                            </button>
                          </div>
                        </div>
                      </div>
                    )
                  })}
                </div>
              )}
            </section>

            {/* Pending Invitations Panel */}
            <section className="panel family-invites-panel" aria-label="Pending family invitations">
              <div className="panel-header">
                <h2 className="panel-title">Pending Invitations</h2>
                <span className="badge-count">
                  {incomingInvites.length + outgoingInvites.length}
                </span>
              </div>

              {incomingInvites.length === 0 && outgoingInvites.length === 0 ? (
                <p className="family-drawer-note" style={{ marginBottom: 0 }}>
                  {authRequired
                    ? 'No pending invitations right now. Use Send Invite to connect another family account.'
                    : 'No pending invitations in development preview.'}
                </p>
              ) : (
                <div className="family-invite-lists">
                  {incomingInvites.map((inv) => (
                    <div
                      key={inv.invitation_id}
                      className="family-invite-card incoming"
                      data-testid={`incoming-invite-${inv.invitation_id}`}
                    >
                      <div className="family-invite-head">
                        <strong>Incoming Invitation</strong>
                        <span>{formatRelationshipLabel(inv.relationship)}</span>
                      </div>
                      <p>
                        <strong>{inv.inviter_display_name || inv.inviter_user_id}</strong> invited you to link with{' '}
                        <strong>{inv.member_display_name || inv.target_patient_id}</strong> as{' '}
                        {formatAccessRoleLabel(inv.requested_access_level)}.
                      </p>
                      <div className="family-alert-buttons">
                        <button
                          type="button"
                          className="caregiver-btn caregiver-btn-primary"
                          disabled={respondingInviteId === inv.invitation_id}
                          onClick={() =>
                            handleRespondInvitation({
                              invitationId: inv.invitation_id,
                              action: 'accept',
                            })
                          }
                        >
                          Accept
                        </button>
                        <button
                          type="button"
                          className="caregiver-btn caregiver-btn-secondary"
                          disabled={respondingInviteId === inv.invitation_id}
                          onClick={() =>
                            handleRespondInvitation({
                              invitationId: inv.invitation_id,
                              action: 'decline',
                            })
                          }
                        >
                          Decline
                        </button>
                      </div>
                    </div>
                  ))}

                  {outgoingInvites.map((inv) => (
                    <div
                      key={inv.invitation_id}
                      className="family-invite-card outgoing"
                      data-testid={`outgoing-invite-${inv.invitation_id}`}
                    >
                      <div className="family-invite-head">
                        <strong>Sent Invitation · Pending</strong>
                        <span>{formatRelationshipLabel(inv.relationship)}</span>
                      </div>
                      <p>
                        To:{' '}
                        <strong>
                          {inv.invitee_email || inv.member_display_name || inv.target_patient_id}
                        </strong>{' '}
                        ({formatAccessRoleLabel(inv.requested_access_level)})
                      </p>
                      <div className="family-alert-actions">
                        <span className="family-stat-hint">
                          Sent {formatRelativeActivity(inv.created_at, nowMs)}
                        </span>
                        <button
                          type="button"
                          className="family-link-danger"
                          disabled={respondingInviteId === inv.invitation_id}
                          onClick={() => handleCancelInvitation(inv.invitation_id)}
                        >
                          Cancel Invite
                        </button>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </aside>
        </div>
      )}
    </div>
  )
}
