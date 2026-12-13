import React, { useCallback, useEffect, useState } from 'react'
import { formatAccessRoleLabel, formatRelationshipLabel } from './familyUtils'

export default function PatientFamilyInvitesPanel({
  patientConsent = null,
  pendingInviteToken = null,
  onClearPendingInviteToken,
}) {
  const [incoming, setIncoming] = useState([])
  const [loading, setLoading] = useState(true)
  const [grantConsentMap, setGrantConsentMap] = useState({})
  const [tokenInput, setTokenInput] = useState(pendingInviteToken || '')
  const [busyKey, setBusyKey] = useState(null)
  const [feedback, setFeedback] = useState(null)

  const canCompleteEndUserConsent = Boolean(
    patientConsent?.record?.guardian_consent?.granted &&
      patientConsent?.record?.end_user_consent_applicable &&
      !patientConsent?.record?.end_user_consent?.granted
  )

  const fetchOverview = useCallback(async () => {
    setLoading(true)
    try {
      const res = await fetch('/api/family/overview')
      if (!res.ok) return
      const data = await res.json()
      const pendingOnly = Array.isArray(data.incoming_invitations)
        ? data.incoming_invitations.filter((inv) => inv.status === 'PENDING')
        : []
      setIncoming(pendingOnly)
    } catch {
      // ignore transient network errors
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    fetchOverview()
  }, [fetchOverview])

  useEffect(() => {
    if (pendingInviteToken) {
      setTokenInput(pendingInviteToken)
    }
  }, [pendingInviteToken])

  const respondToInvite = async ({ invitationId, inviteToken, action, grantConsent = false }) => {
    const key = invitationId || inviteToken
    setBusyKey(key)
    setFeedback(null)
    try {
      const res = await fetch('/api/family/invitations/respond', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          invitation_id: invitationId || null,
          invite_token: inviteToken || null,
          action,
          grant_end_user_consent: Boolean(grantConsent),
        }),
      })
      const body = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(body.detail || 'Could not process invitation response.')
      }
      setTokenInput('')
      if (typeof onClearPendingInviteToken === 'function') {
        onClearPendingInviteToken()
      }
      setFeedback({
        tone: 'success',
        text:
          action === 'accept'
            ? 'Caregiver invitation accepted. Your Primary Guardian can complete §2.7 safety consent to enable sharing.'
            : 'Caregiver invitation declined.',
      })
      await fetchOverview()
    } catch (err) {
      setFeedback({ tone: 'error', text: err.message || 'Could not update invitation.' })
    } finally {
      setBusyKey(null)
    }
  }

  return (
    <div className="panel caregiver-insights-card" data-testid="patient-family-invites-panel">
      <div className="panel-header">
        <h2 className="panel-title">Family Access &amp; Invitations</h2>
        <span className="badge-count">{incoming.length} pending</span>
      </div>

      {feedback && (
        <div className={`family-banner family-banner-${feedback.tone}`} style={{ marginBottom: '12px' }}>
          <span>{feedback.text}</span>
        </div>
      )}

      {loading ? (
        <p className="family-drawer-note">Checking family invitations...</p>
      ) : incoming.length === 0 ? (
        <p className="family-drawer-note">No pending family invitations waiting for your review.</p>
      ) : (
        <div className="family-invite-lists" style={{ marginBottom: '14px' }}>
          {incoming.map((inv) => {
            const consentChecked = Boolean(grantConsentMap[inv.invitation_id])
            return (
              <div key={inv.invitation_id} className="family-invite-card incoming">
                <div className="family-invite-head">
                  <strong>Caregiver Request</strong>
                  <span>{formatRelationshipLabel(inv.relationship)}</span>
                </div>
                <p>
                  <strong>{inv.inviter_display_name || inv.inviter_user_id}</strong> requested access as{' '}
                  <strong>{formatAccessRoleLabel(inv.requested_access_level)}</strong>.
                </p>
                {canCompleteEndUserConsent ? (
                  <label className="family-checkbox-row">
                    <input
                      type="checkbox"
                      checked={consentChecked}
                      onChange={(e) =>
                        setGrantConsentMap((prev) => ({
                          ...prev,
                          [inv.invitation_id]: e.target.checked,
                        }))
                      }
                    />
                    <span>Also record my end-user safety monitoring consent (§2.7)</span>
                  </label>
                ) : (
                  <p className="family-stat-hint" style={{ marginBottom: '8px' }}>
                    Privacy consent (§2.7) stays required until your Primary Guardian completes setup.
                  </p>
                )}
                <div className="family-alert-buttons">
                  <button
                    type="button"
                    className="caregiver-btn caregiver-btn-primary"
                    disabled={busyKey === inv.invitation_id}
                    onClick={() =>
                      respondToInvite({
                        invitationId: inv.invitation_id,
                        action: 'accept',
                        grantConsent: canCompleteEndUserConsent && consentChecked,
                      })
                    }
                  >
                    Accept
                  </button>
                  <button
                    type="button"
                    className="caregiver-btn caregiver-btn-secondary"
                    disabled={busyKey === inv.invitation_id}
                    onClick={() =>
                      respondToInvite({
                        invitationId: inv.invitation_id,
                        action: 'decline',
                      })
                    }
                  >
                    Decline
                  </button>
                </div>
              </div>
            )
          })}
        </div>
      )}

      <div className="family-redeem-bar">
        <input
          type="text"
          value={tokenInput}
          onChange={(e) => setTokenInput(e.target.value)}
          placeholder="Have an invite code? Paste it here..."
          aria-label="Family invite code"
        />
        <button
          type="button"
          className="caregiver-btn caregiver-btn-primary"
          disabled={!tokenInput.trim() || busyKey === tokenInput.trim()}
          onClick={() =>
            respondToInvite({
              inviteToken: tokenInput.trim(),
              action: 'accept',
              grantConsent: canCompleteEndUserConsent,
            })
          }
        >
          Accept Code
        </button>
      </div>
    </div>
  )
}
