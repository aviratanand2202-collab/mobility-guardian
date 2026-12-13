import React, { useEffect, useRef, useState } from 'react'

export default function PatientLocationSenderPanel({ userId, patientConsent }) {
  const [deviceToken, setDeviceToken] = useState('')
  const [sharing, setSharing] = useState(false)
  const [lastSentAt, setLastSentAt] = useState(null)
  const [lastAccuracyM, setLastAccuracyM] = useState(null)
  const [errorMsg, setErrorMsg] = useState(null)
  const watchIdRef = useRef(null)
  const tokenRef = useRef('')

  const stopSharing = () => {
    if (watchIdRef.current != null && typeof navigator !== 'undefined' && navigator.geolocation) {
      navigator.geolocation.clearWatch(watchIdRef.current)
      watchIdRef.current = null
    }
    setSharing(false)
  }

  useEffect(() => {
    return () => {
      stopSharing()
      tokenRef.current = ''
    }
  }, [userId])

  const isConsented = patientConsent == null ? true : patientConsent.isConsented !== false

  const handleStartSharing = (e) => {
    e.preventDefault()
    const trimmedUser = (userId || '').trim()
    const trimmedTok = deviceToken.trim()
    setErrorMsg(null)
    if (!trimmedUser || !trimmedTok.startsWith('mgd_')) {
      setErrorMsg('Enter a valid patient device token (starting with mgd_).')
      return
    }
    if (!isConsented) {
      setErrorMsg('Monitoring consent is required before sending location telemetry.')
      return
    }
    if (typeof navigator === 'undefined' || !navigator.geolocation) {
      setErrorMsg('Geolocation is not supported by this browser.')
      return
    }

    stopSharing()
    tokenRef.current = trimmedTok
    setSharing(true)

    watchIdRef.current = navigator.geolocation.watchPosition(
      async (pos) => {
        const acc = Number.isFinite(pos.coords.accuracy) ? pos.coords.accuracy : 20.0
        const spd = Number.isFinite(pos.coords.speed) && pos.coords.speed >= 0 ? pos.coords.speed : 0.0
        const hdg =
          Number.isFinite(pos.coords.heading) && pos.coords.heading >= 0 && pos.coords.heading <= 360
            ? pos.coords.heading
            : 0.0
        try {
          const res = await fetch('/api/telemetry/ingest', {
            method: 'POST',
            headers: {
              'Content-Type': 'application/json',
              Authorization: `Bearer ${tokenRef.current}`,
            },
            body: JSON.stringify({
              user_id: trimmedUser,
              timestamp: new Date().toISOString(),
              location: {
                lat: pos.coords.latitude,
                lng: pos.coords.longitude,
                altitude_m: Number.isFinite(pos.coords.altitude) ? pos.coords.altitude : null,
              },
              sensor_metrics: {
                horizontal_accuracy_m: acc,
                speed_mps: spd,
                heading_deg: hdg,
                activity_type: 'UNKNOWN',
                battery_pct: 100,
              },
              signal_status: { state: 'VALID' },
            }),
          })
          if (!res.ok) {
            const errData = await res.json().catch(() => ({}))
            stopSharing()
            setErrorMsg(errData.detail || `Telemetry rejected (HTTP ${res.status}).`)
            return
          }
          setLastSentAt(new Date().toLocaleTimeString())
          setLastAccuracyM(Math.round(acc))
        } catch (err) {
          setErrorMsg(`Network error sending location: ${err.message}`)
        }
      },
      (err) => {
        stopSharing()
        if (err.code === 1) {
          setErrorMsg('Location permission denied. Enable browser location to share updates.')
        } else {
          setErrorMsg(`Browser GPS error: ${err.message}`)
        }
      },
      { enableHighAccuracy: true, maximumAge: 10000, timeout: 15000 }
    )
  }

  return (
    <div className="panel patient-location-sender-panel" role="region" aria-label="Foreground Patient Location Sender">
      <div className="panel-header">
        <div>
          <h2 className="panel-title">📍 Share My Device Location (Foreground)</h2>
          <p className="panel-subtitle" style={{ margin: 0, fontSize: '12px', color: '#64748b' }}>
            Browser GPS only sends updates while this page remains open in the foreground. Operating systems suspend browser location when the screen locks or tab is backgrounded.
          </p>
        </div>
        <span className="badge-count">{sharing ? 'Sharing Active' : 'Idle'}</span>
      </div>

      {errorMsg && <div className="alert-error-banner" role="alert">{errorMsg}</div>}

      {!sharing ? (
        <form onSubmit={handleStartSharing} style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', marginTop: '8px' }}>
          <input
            type="password"
            placeholder="Paste one-time device token (mgd_...)"
            aria-label="Patient device token"
            value={deviceToken}
            onChange={(e) => setDeviceToken(e.target.value)}
            style={{ flex: 1, minWidth: '220px' }}
          />
          <button type="submit" className="btn btn-primary btn-sm" disabled={!isConsented}>
            Start Foreground Sharing
          </button>
        </form>
      ) : (
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '8px', fontSize: '13px' }}>
          <span>
            {lastSentAt
              ? `Last sent at ${lastSentAt}${lastAccuracyM != null ? ` (±${lastAccuracyM}m)` : ''}`
              : 'Waiting for first browser GPS fix...'}
          </span>
          <button type="button" className="btn btn-secondary btn-sm" onClick={stopSharing}>
            Stop Sharing
          </button>
        </div>
      )}
    </div>
  )
}
