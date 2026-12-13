import React, { useEffect, useState } from 'react'

export default function DeviceManagementPanel({
  userId,
  devices = [],
  loading = false,
  canManageSafety = false,
  onRefreshDevices,
}) {
  const [deviceName, setDeviceName] = useState('')
  const [provisioning, setProvisioning] = useState(false)
  const [issuedToken, setIssuedToken] = useState(null)
  const [copied, setCopied] = useState(false)
  const [revokingId, setRevokingId] = useState(null)
  const [errorMsg, setErrorMsg] = useState(null)

  // Clear one-time raw device token immediately on patient switch
  useEffect(() => {
    setIssuedToken(null)
    setCopied(false)
    setErrorMsg(null)
  }, [userId])

  const handleProvision = async (e) => {
    e.preventDefault()
    const trimmed = (userId || '').trim()
    if (!trimmed) return
    setProvisioning(true)
    setErrorMsg(null)
    setIssuedToken(null)
    try {
      const res = await fetch('/api/auth/devices', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          patient_id: trimmed,
          device_name: deviceName.trim() || 'Primary Sensor',
        }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`)
      }
      setIssuedToken({
        device_id: data.device_id,
        device_name: data.device_name,
        device_token: data.device_token,
      })
      setDeviceName('')
      if (typeof onRefreshDevices === 'function') {
        await onRefreshDevices(trimmed)
      }
    } catch (err) {
      setErrorMsg(`Unable to register device: ${err.message}`)
    } finally {
      setProvisioning(false)
    }
  }

  const handleRevoke = async (deviceId) => {
    const trimmed = (userId || '').trim()
    if (!deviceId || revokingId) return
    setRevokingId(deviceId)
    setErrorMsg(null)
    try {
      const res = await fetch(`/api/auth/devices/${encodeURIComponent(deviceId)}/revoke`, {
        method: 'POST',
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`)
      }
      if (issuedToken?.device_id === deviceId) {
        setIssuedToken(null)
      }
      if (typeof onRefreshDevices === 'function' && trimmed) {
        await onRefreshDevices(trimmed)
      }
    } catch (err) {
      setErrorMsg(`Unable to revoke device: ${err.message}`)
    } finally {
      setRevokingId(null)
    }
  }

  const handleCopyToken = () => {
    if (!issuedToken?.device_token) return
    navigator.clipboard?.writeText(issuedToken.device_token).then(() => {
      setCopied(true)
      setTimeout(() => setCopied(false), 2500)
    })
  }

  return (
    <div className="panel device-management-panel" role="region" aria-label="Registered Patient Devices">
      <div className="panel-header">
        <h2 className="panel-title">📱 Patient Tracking Devices</h2>
        <span className="badge-count">{devices.filter((d) => d.status === 'ACTIVE').length} active</span>
      </div>

      {errorMsg && <div className="alert-error-banner" role="alert">{errorMsg}</div>}

      {issuedToken && (
        <div
          className="device-token-once-banner"
          role="status"
          style={{
            padding: '10px',
            borderRadius: '8px',
            background: '#fefce8',
            border: '1px solid #fde047',
            marginBottom: '10px',
            fontSize: '13px',
          }}
        >
          <strong>One-Time Device Token for {issuedToken.device_name}</strong>
          <p style={{ margin: '4px 0', color: '#713f12' }}>
            Copy this token now. For security, it cannot be viewed again after you close this notice.
          </p>
          <div style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
            <input
              type="text"
              readOnly
              value={issuedToken.device_token}
              aria-label="One-time device token"
              style={{ flex: 1, fontFamily: 'monospace', fontSize: '12px', padding: '4px 6px' }}
            />
            <button type="button" className="btn btn-secondary btn-sm" onClick={handleCopyToken}>
              {copied ? 'Copied' : 'Copy Token'}
            </button>
            <button type="button" className="btn-saved-place-cancel" onClick={() => setIssuedToken(null)}>
              Done
            </button>
          </div>
        </div>
      )}

      {canManageSafety && (
        <form onSubmit={handleProvision} style={{ display: 'flex', gap: '6px', marginBottom: '10px' }}>
          <input
            type="text"
            placeholder="Device name (e.g. Mom's Watch)"
            aria-label="New patient device name"
            maxLength={80}
            value={deviceName}
            onChange={(e) => setDeviceName(e.target.value)}
            style={{ flex: 1 }}
          />
          <button type="submit" className="btn btn-primary btn-sm" disabled={provisioning || !(userId || '').trim()}>
            {provisioning ? 'Registering...' : '+ Register Device'}
          </button>
        </form>
      )}

      {loading ? (
        <div className="daily-empty-sub">Loading registered devices...</div>
      ) : devices.length === 0 ? (
        <div className="daily-empty-sub">No tracking devices registered for this patient yet.</div>
      ) : (
        <div style={{ display: 'grid', gap: '6px' }}>
          {devices.map((dev) => {
            const isActive = dev.status === 'ACTIVE'
            return (
              <div
                key={dev.device_id}
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  padding: '8px 10px',
                  borderRadius: '6px',
                  border: '1px solid #e2e8f0',
                  background: isActive ? '#ffffff' : '#f8fafc',
                  fontSize: '13px',
                }}
              >
                <div>
                  <strong>{dev.device_name}</strong>{' '}
                  <span
                    style={{
                      fontSize: '11px',
                      fontWeight: 600,
                      color: isActive ? '#15803d' : '#64748b',
                    }}
                  >
                    · {dev.status}
                  </span>
                  <div style={{ fontSize: '11px', color: '#64748b' }}>
                    Last seen: {dev.last_seen_at ? new Date(dev.last_seen_at).toLocaleString() : 'Never'}
                  </div>
                </div>
                {canManageSafety && isActive && (
                  <button
                    type="button"
                    className="saved-place-action-btn btn-danger-subtle"
                    disabled={revokingId === dev.device_id}
                    onClick={() => handleRevoke(dev.device_id)}
                  >
                    {revokingId === dev.device_id ? 'Revoking...' : 'Revoke'}
                  </button>
                )}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
