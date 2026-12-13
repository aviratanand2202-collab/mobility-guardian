import React, { useState, useEffect, useRef } from 'react'
import CaregiverDashboard from './components/caregiver/CaregiverDashboard'
import ClinicianDashboard from './components/caregiver/ClinicianDashboard'
import FamilyDashboard from './components/family/FamilyDashboard'
import TechnicalDashboard from './components/technical/TechnicalDashboard'
import CompanionInvitePortal from './components/companion/CompanionInvitePortal'
import ModelComparisonDashboard from './components/modelComparison/ModelComparisonDashboard'
import LoginView from './components/auth/LoginView'
import {
  getAccessToken,
  installAuthFetchWrapper,
  refreshAuthSession,
  setAccessToken,
} from './api/authFetch'
import { createWsReconnectController } from './api/wsReconnect'
import { readQueryParamFromWindow, stripQueryParamFromWindow } from './api/inviteUrl'

export default function App() {
  const [authRequired, setAuthRequired] = useState(true)
  const [authChecked, setAuthChecked] = useState(false)
  const [backendError, setBackendError] = useState(null)
  const [devSimulationEnabled, setDevSimulationEnabled] = useState(false)
  const [publicRegistrationEnabled, setPublicRegistrationEnabled] = useState(false)
  const [currentUser, setCurrentUser] = useState(null)
  const authRequiredRef = useRef(true)
  const currentUserRef = useRef(null)

  const [activeView, setActiveView] = useState('caregiver')
  const [userId, setUserId] = useState('test_user_000')
  const [isConnected, setIsConnected] = useState(false)
  const [companionInviteToken, setCompanionInviteToken] = useState(() =>
    readQueryParamFromWindow(typeof window !== 'undefined' ? window : null, 'companion_invite')
  )
  const [familyInviteToken, setFamilyInviteToken] = useState(() => {
    if (typeof window !== 'undefined' && window.location?.search) {
      return new URLSearchParams(window.location.search).get('family_invite') || null
    }
    return null
  })

  useEffect(() => {
    if (companionInviteToken && typeof window !== 'undefined') {
      stripQueryParamFromWindow(window, 'companion_invite')
    }
  }, [companionInviteToken])
  const [openConsentOnLoadFor, setOpenConsentOnLoadFor] = useState(null)

  // Socket status states: 'disconnected' | 'connecting' | 'open' | 'closed' | 'error'
  const [riskWsStatus, setRiskWsStatus] = useState('disconnected')
  const [alertWsStatus, setAlertWsStatus] = useState('disconnected')

  // Stream message arrays (newest first, max 20)
  const [riskMessages, setRiskMessages] = useState([])
  const [alertMessages, setAlertMessages] = useState([])

  // Spatial location state (decoupled from riskMessages feed)
  const [currentLocation, setCurrentLocation] = useState(null)
  const [locationHistory, setLocationHistory] = useState([])
  const [trailMetadata, setTrailMetadata] = useState([])

  // Historical data (fetched once on connect)
  const [historyEntries, setHistoryEntries] = useState([])
  const [historyLoading, setHistoryLoading] = useState(false)
  const [historyError, setHistoryError] = useState(null)
  const [patientStatus, setPatientStatus] = useState(null)
  const [latestWearable, setLatestWearable] = useState(null)
  const [safeZones, setSafeZones] = useState([])

  // Track active fetch ID to discard stale responses from previously selected patients
  const activeFetchIdRef = useRef(0)

  // Alert hydration state (fetched on connect / user switch)
  const [alertsLoading, setAlertsLoading] = useState(false)
  const [alertsError, setAlertsError] = useState(null)

  // Active user ref and abort controller to prevent race conditions on user switch
  const activeUserRef = useRef(userId)
  const loadedUserRef = useRef((userId || '').trim())
  const alertFetchAbortControllerRef = useRef(null)
  const latestWearableRef = useRef(null)
  const latestRiskTsRef = useRef(null)
  const connectEpochRef = useRef(0)

  // Refs to hold WebSocket instances and coordinated reconnect controller
  const riskSocketRef = useRef(null)
  const alertSocketRef = useRef(null)
  const wsControllerRef = useRef(null)
  const getWsController = () => {
    if (!wsControllerRef.current) {
      wsControllerRef.current = createWsReconnectController()
    }
    return wsControllerRef.current
  }

  // Clear all sensitive patient state on logout or session expiry
  const clearAllPatientState = () => {
    latestRiskTsRef.current = null
    latestWearableRef.current = null
    setCurrentLocation(null)
    setLocationHistory([])
    setTrailMetadata([])
    setHistoryEntries([])
    setRiskMessages([])
    setAlertMessages([])
    setAlertsError(null)
    setHistoryError(null)
    setPatientStatus(null)
    setLatestWearable(null)
    setSafeZones([])
  }

  const handleAuthSuccess = (authPayload) => {
    setAccessToken(authPayload.access_token)
    const usr = authPayload.user || null
    currentUserRef.current = usr
    setCurrentUser(usr)
    if (usr?.role === 'technical') {
      setActiveView('comparison')
    } else if (usr?.role === 'patient') {
      setActiveView('caregiver')
      setUserId(usr.user_id)
    } else if (usr?.role === 'clinician') {
      setActiveView('clinician')
      if (Array.isArray(usr.assigned_patients) && usr.assigned_patients.length > 0) {
        setUserId(usr.assigned_patients[0].patient_id)
      } else {
        setUserId('')
      }
    } else if (usr?.role === 'caregiver') {
      setActiveView('family')
      if (Array.isArray(usr.assigned_patients) && usr.assigned_patients.length > 0) {
        setUserId(usr.assigned_patients[0].patient_id)
      } else {
        setUserId('')
      }
    }
  }

  const refreshCurrentUserProfile = async () => {
    try {
      const res = await fetch('/api/auth/me')
      if (!res.ok) return
      const data = await res.json()
      currentUserRef.current = data
      setCurrentUser(data)
    } catch {
      // Ignore transient refresh failure
    }
  }

  const handleLogout = async () => {
    try {
      await fetch('/api/auth/logout', { method: 'POST', credentials: 'include' })
    } catch {
      // Ignore network error during local teardown
    }
    setAccessToken(null)
    currentUserRef.current = null
    setCurrentUser(null)
    if (authRequiredRef.current) {
      setUserId('')
    }
    disconnectSockets()
    clearAllPatientState()
  }

  // Bootstrap runtime capabilities, auth wrapper, and silent refresh session once on mount
  useEffect(() => {
    installAuthFetchWrapper(() => {
      setAccessToken(null)
      currentUserRef.current = null
      setCurrentUser(null)
      if (authRequiredRef.current) {
        setUserId('')
      }
      disconnectSockets()
      clearAllPatientState()
    })

    let cancelled = false
    let retryTimer = null

    const bootstrapAuth = async () => {
      let reqAuth = true
      let devSim = false
      let pubReg = false
      let capErr = null
      try {
        const capRes = await fetch('/api/auth/capabilities')
        if (capRes.ok) {
          const capData = await capRes.json()
          reqAuth = Boolean(capData.auth_required)
          devSim = Boolean(capData.dev_simulation_enabled)
          pubReg = Boolean(capData.public_registration_enabled)
        } else {
          capErr = `Backend capabilities endpoint returned HTTP ${capRes.status}. Verify the FastAPI server is running on port 8000.`
        }
      } catch {
        reqAuth = true
        devSim = false
        pubReg = false
        capErr = 'Unable to reach backend API (/api/auth/capabilities). Verify the FastAPI server is running on port 8000.'
      }
      if (cancelled) return
      setBackendError(capErr)
      authRequiredRef.current = reqAuth
      setAuthRequired(reqAuth)
      setDevSimulationEnabled(devSim)
      setPublicRegistrationEnabled(pubReg)

      if (reqAuth && !capErr) {
        const refreshed = await refreshAuthSession()
        if (!cancelled && refreshed?.user) {
          handleAuthSuccess(refreshed)
        }
      }
      if (!cancelled) {
        setAuthChecked(true)
        if (capErr) {
          retryTimer = setTimeout(() => {
            if (!cancelled) bootstrapAuth()
          }, 2000)
        }
      }
    }
    bootstrapAuth()
    return () => {
      cancelled = true
      if (retryTimer) clearTimeout(retryTimer)
    }
  }, [])

  // Clean up sockets and pending reconnect timers on unmount (and re-arm on StrictMode remount)
  useEffect(() => {
    wsControllerRef.current = createWsReconnectController()
    return () => {
      getWsController().cancel({ manual: true, unmount: true })
      disconnectSockets()
    }
  }, [])

  const closeActiveSocketsOnly = () => {
    if (alertFetchAbortControllerRef.current) {
      alertFetchAbortControllerRef.current.abort()
      alertFetchAbortControllerRef.current = null
    }
    if (riskSocketRef.current) {
      riskSocketRef.current.onopen = null
      riskSocketRef.current.onmessage = null
      riskSocketRef.current.onerror = null
      riskSocketRef.current.onclose = null
      riskSocketRef.current.close()
      riskSocketRef.current = null
    }
    if (alertSocketRef.current) {
      alertSocketRef.current.onopen = null
      alertSocketRef.current.onmessage = null
      alertSocketRef.current.onerror = null
      alertSocketRef.current.onclose = null
      alertSocketRef.current.close()
      alertSocketRef.current = null
    }
  }

  const disconnectSockets = () => {
    console.info('[Dashboard] disconnectSockets() executing: closing sockets and setting isConnected=false')
    connectEpochRef.current += 1
    getWsController().cancel({ manual: true })
    closeActiveSocketsOnly()
    setRiskWsStatus('disconnected')
    setAlertWsStatus('disconnected')
    setIsConnected(false)
    setRiskMessages([])
    setAlertsLoading(false)
    setAlertsError(null)
    console.info('[Dashboard] disconnectSockets() complete.')
  }

  const openStreamSession = (targetUserId, { isReconnect = false } = {}) => {
    if (!targetUserId || !targetUserId.trim()) return
    if (
      authRequiredRef.current &&
      (currentUserRef.current?.role === 'technical' || currentUserRef.current?.role === 'clinician')
    ) {
      return
    }

    const trimmedUser = targetUserId.trim()
    activeUserRef.current = trimmedUser

    closeActiveSocketsOnly()
    const myEpoch = ++connectEpochRef.current
    const { epoch: sessionEpoch } = getWsController().beginSession(trimmedUser, { isReconnect })
    setIsConnected(true)
    setRiskWsStatus('connecting')
    setAlertWsStatus('connecting')

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const host = window.location.host || 'localhost:5173'
    const riskUrl = `${protocol}//${host}/ws/risk/${encodeURIComponent(trimmedUser)}`
    const alertsUrl = `${protocol}//${host}/ws/alerts/${encodeURIComponent(trimmedUser)}`

    const scheduleTransientReconnect = (stream, closeEv) => {
      getWsController().handleClose(sessionEpoch, stream, closeEv, {
        authRequired: authRequiredRef.current,
        hasSession: Boolean(currentUserRef.current),
        onRevoked1008: (closeEv) => {
          closeActiveSocketsOnly()
          setRiskWsStatus('closed')
          setAlertWsStatus('closed')
          setIsConnected(false)
          if (closeEv?.code === 1008 && activeUserRef.current === trimmedUser) {
            latestWearableRef.current = null
            setAlertMessages([])
            setSafeZones([])
            setLatestWearable(null)
            if ((closeEv?.reason || '').toLowerCase().includes('consent')) {
              setPatientStatus((prev) => (prev ? { ...prev, isConsented: false } : { exists: true, isConsented: false }))
            }
          }
        },
        onScheduleReconnect: (patientId) => {
          if (activeUserRef.current !== patientId) return
          openStreamSession(patientId, { isReconnect: true })
        },
        onExhausted: () => {
          closeActiveSocketsOnly()
          setIsConnected(false)
        },
      })
    }

    ;(async () => {
      let riskTicket = null
      let alertTicket = null
      let authRevokedOnTicket = false
      if (authRequiredRef.current) {
        try {
          const [rTkRes, aTkRes] = await Promise.all([
            fetch('/api/auth/ws-ticket', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ patient_id: trimmedUser, stream: 'risk' }),
            }),
            fetch('/api/auth/ws-ticket', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ patient_id: trimmedUser, stream: 'alerts' }),
            }),
          ])
          if (rTkRes.status === 401 || rTkRes.status === 403 || aTkRes.status === 401 || aTkRes.status === 403) {
            authRevokedOnTicket = true
          }
          if (rTkRes.ok) riskTicket = (await rTkRes.json())?.ticket || null
          if (aTkRes.ok) alertTicket = (await aTkRes.json())?.ticket || null
        } catch (err) {
          console.warn('Failed to acquire WS handshake tickets:', err)
        }
        if (
          connectEpochRef.current !== myEpoch ||
          getWsController().getState().epoch !== sessionEpoch ||
          activeUserRef.current !== trimmedUser
        ) {
          return
        }
        if (!riskTicket || !alertTicket) {
          setRiskWsStatus('error')
          setAlertWsStatus('error')
          if (authRevokedOnTicket) {
            getWsController().cancel({ manual: true })
            setIsConnected(false)
          } else {
            getWsController().scheduleRetryFromTransientError(sessionEpoch, {
              authRequired: authRequiredRef.current,
              hasSession: Boolean(currentUserRef.current),
              onScheduleReconnect: (patientId) => {
                if (activeUserRef.current !== patientId) return
                openStreamSession(patientId, { isReconnect: true })
              },
              onExhausted: () => setIsConnected(false),
            })
          }
          return
        }
      }
      if (
        connectEpochRef.current !== myEpoch ||
        getWsController().getState().epoch !== sessionEpoch ||
        activeUserRef.current !== trimmedUser
      ) {
        return
      }

      const finalRiskUrl = riskTicket ? `${riskUrl}?ticket=${encodeURIComponent(riskTicket)}` : riskUrl
      const finalAlertsUrl = alertTicket ? `${alertsUrl}?ticket=${encodeURIComponent(alertTicket)}` : alertsUrl

      const refreshAfterReconnect = (patientId) => {
        fetchHistory(patientId)
        fetchAlerts(patientId)
        refreshSafeZones(patientId)
      }

      // 1. Risk WebSocket
      const riskWs = new WebSocket(finalRiskUrl)
      riskSocketRef.current = riskWs

      riskWs.onopen = () => {
        const keep = getWsController().markOpen(sessionEpoch, 'risk', {
          onReconnectOpened: refreshAfterReconnect,
        })
        if (!keep) {
          riskWs.close()
          return
        }
        setRiskWsStatus('open')
      }
      riskWs.onmessage = (event) => {
        try {
          if (activeUserRef.current !== trimmedUser) return
          const payload = JSON.parse(event.data)
          if (payload.user_id && payload.user_id !== trimmedUser) return

          const payloadMs = payload.timestamp ? Date.parse(payload.timestamp) : NaN
          const prevHeadMs = latestRiskTsRef.current
          // Reject out-of-order live WS telemetry older than the newest accepted reading
          if (Number.isFinite(payloadMs) && prevHeadMs != null && payloadMs < prevHeadMs) {
            return
          }
          const isDupTimestamp = Number.isFinite(payloadMs) && prevHeadMs != null && payloadMs === prevHeadMs
          if (Number.isFinite(payloadMs)) {
            latestRiskTsRef.current = payloadMs
          }

          setRiskMessages((prev) => {
            if (isDupTimestamp && prev.length > 0) {
              return [payload, ...prev.slice(1)]
            }
            return [payload, ...prev].slice(0, 20)
          })

          // Update wearable biometrics only if newer or equal to existing wearable reading
          if (payload.wearable_metrics) {
            const wMs = payload.wearable_metrics.timestamp ? Date.parse(payload.wearable_metrics.timestamp) : payloadMs
            const prevW = latestWearableRef.current
            const prevWMs = prevW?.timestamp ? Date.parse(prevW.timestamp) : null
            if (prevWMs == null || !Number.isFinite(wMs) || wMs >= prevWMs) {
              const nextWearable = payload.wearable_metrics
              latestWearableRef.current = nextWearable
              setLatestWearable(nextWearable)
            }
          }

          // Update spatial tracking state if location is present in RiskScoreOutput
          if (payload.location && payload.location.lat != null && payload.location.lng != null) {
            const loc = { lat: payload.location.lat, lng: payload.location.lng }
            setCurrentLocation(loc)
            setLocationHistory((prev) => {
              if (isDupTimestamp && prev.length > 0) {
                return [...prev.slice(0, -1), [loc.lat, loc.lng]]
              }
              if (prev.length > 0) {
                const last = prev[prev.length - 1]
                const dLat = Math.abs(last[0] - loc.lat)
                const dLng = Math.abs(last[1] - loc.lng)
                if (dLat > 0.45 || dLng > 0.45) {
                  return [[loc.lat, loc.lng]]
                }
              }
              return [...prev, [loc.lat, loc.lng]].slice(-30)
            })
            setTrailMetadata((prev) => {
              const nextMeta = {
                timestamp: payload.timestamp || null,
                riskTier: payload.risk_tier || null,
                riskScore: payload.risk_score != null ? payload.risk_score : null,
                speed: payload.sensor_metrics?.speed_mps != null ? payload.sensor_metrics.speed_mps : null,
                accuracy: payload.sensor_metrics?.horizontal_accuracy_m != null ? payload.sensor_metrics.horizontal_accuracy_m : null,
                signalState: payload.signal_state || null,
                pdrTier: payload.pdr_tier || null,
                geofenceStatus: payload.geofence_status || null,
              }
              if (isDupTimestamp && prev.length > 0) {
                return [...prev.slice(0, -1), nextMeta]
              }
              if (prev.length > 0) {
                const lastTs = prev[prev.length - 1]?.timestamp
                if (lastTs && payload.timestamp) {
                  const diffMin = Math.abs(new Date(payload.timestamp) - new Date(lastTs)) / 60000
                  if (diffMin > 30) {
                    return [nextMeta]
                  }
                }
              }
              return [...prev, nextMeta].slice(-30)
            })
          }
        } catch (err) {
          console.error('Failed to parse risk websocket message', err)
        }
      }
      riskWs.onerror = () => {
        if (getWsController().getState().epoch === sessionEpoch) {
          setRiskWsStatus('error')
        }
      }
      riskWs.onclose = (closeEv) => {
        if (riskSocketRef.current === riskWs) {
          riskSocketRef.current = null
        }
        setRiskWsStatus('closed')
        scheduleTransientReconnect('risk', closeEv)
      }

      // 2. Alerts WebSocket
      const alertWs = new WebSocket(finalAlertsUrl)
      alertSocketRef.current = alertWs

      alertWs.onopen = () => {
        const keep = getWsController().markOpen(sessionEpoch, 'alerts', {
          onReconnectOpened: refreshAfterReconnect,
        })
        if (!keep) {
          alertWs.close()
          return
        }
        setAlertWsStatus('open')
      }
      alertWs.onmessage = (event) => {
        try {
          if (activeUserRef.current !== trimmedUser) return
          const payload = JSON.parse(event.data)
          if (payload.user_id && payload.user_id !== trimmedUser) return
          setAlertMessages((prev) => {
            // Check if alert already exists in list (e.g. repeated pending in same cell)
            const existingIdx = prev.findIndex((a) => a.alert_id === payload.alert_id)
            if (existingIdx !== -1) {
              const updated = [...prev]
              updated[existingIdx] = { ...updated[existingIdx], ...payload }
              return updated
            }
            return [payload, ...prev].slice(0, 20)
          })
          if (payload.zone_id && typeof payload.zone_id === 'string' && payload.zone_id.startsWith('zone_')) {
            refreshSafeZones(trimmedUser)
          }
        } catch (err) {
          console.error('Failed to parse alert websocket message', err)
        }
      }
      alertWs.onerror = () => {
        if (getWsController().getState().epoch === sessionEpoch) {
          setAlertWsStatus('error')
        }
      }
      alertWs.onclose = (closeEv) => {
        if (alertSocketRef.current === alertWs) {
          alertSocketRef.current = null
        }
        setAlertWsStatus('closed')
        scheduleTransientReconnect('alerts', closeEv)
      }
    })()
  }

  const connectSockets = (targetUserId) => {
    if (!targetUserId || !targetUserId.trim()) return

    const trimmedUser = targetUserId.trim()
    setRiskMessages([])
    openStreamSession(trimmedUser, { isReconnect: false })

    // 3. Fetch recent history via REST (through Vite proxy /api)
    fetchHistory(trimmedUser)
    fetchAlerts(trimmedUser)
  }

  // Synchronize persisted location history whenever selected userId changes
  useEffect(() => {
    const trimmed = (userId || '').trim()
    activeUserRef.current = trimmed
    if (getWsController().getState().activePatientId && getWsController().getState().activePatientId !== trimmed) {
      disconnectSockets()
    }
    if (!trimmed) {
      loadedUserRef.current = ''
      latestRiskTsRef.current = null
      latestWearableRef.current = null
      setCurrentLocation(null)
      setLocationHistory([])
      setTrailMetadata([])
      setHistoryEntries([])
      setHistoryError(null)
      setRiskMessages([])
      setAlertMessages([])
      setAlertsError(null)
      setPatientStatus(null)
      setLatestWearable(null)
      setSafeZones([])
      return
    }
    if (loadedUserRef.current !== trimmed) {
      setAlertMessages([])
      setAlertsError(null)
      setHistoryError(null)
    }
    fetchHistory(userId.trim())
  }, [userId])

  // Once auth capabilities and refresh session resolve, load initial patient history if permitted
  useEffect(() => {
    if (!authChecked) return
    const trimmed = (userId || '').trim()
    if (!trimmed) return
    if (
      authRequiredRef.current &&
      (!getAccessToken() ||
        currentUserRef.current?.role === 'technical' ||
        currentUserRef.current?.role === 'clinician')
    )
      return
    fetchHistory(trimmed)
  }, [authChecked, authRequired, currentUser?.user_id, currentUser?.role])

  const fetchHistory = async (targetUserId) => {
    if (!targetUserId || !targetUserId.trim()) {
      setHistoryEntries([])
      setCurrentLocation(null)
      setLocationHistory([])
      setTrailMetadata([])
      setPatientStatus(null)
      setLatestWearable(null)
      setSafeZones([])
      return
    }

    const trimmedId = targetUserId.trim()
    if (
      authRequiredRef.current &&
      (!getAccessToken() ||
        currentUserRef.current?.role === 'technical' ||
        currentUserRef.current?.role === 'clinician')
    ) {
      return
    }
    const isSameUserRefresh = loadedUserRef.current === trimmedId
    loadedUserRef.current = trimmedId
    activeUserRef.current = trimmedId
    const fetchId = ++activeFetchIdRef.current

    // On patient change, immediately clear previous patient's displayed location points,
    // markers, waypoints, risk history, wearable, and alerts before loading the new patient
    if (!isSameUserRefresh) {
      latestRiskTsRef.current = null
      latestWearableRef.current = null
      setCurrentLocation(null)
      setLocationHistory([])
      setTrailMetadata([])
      setHistoryEntries([])
      setRiskMessages([])
      setAlertMessages([])
      setAlertsError(null)
      setPatientStatus(null)
      setLatestWearable(null)
      setSafeZones([])
    }

    setHistoryLoading(true)
    setHistoryError(null)
    try {
      const res = await fetch(`/api/risk-history/${encodeURIComponent(trimmedId)}?limit=100`)
      if (!res.ok) {
        if (res.status === 403 && fetchId === activeFetchIdRef.current) {
          try {
            const cRes = await fetch(`/api/consent/${encodeURIComponent(trimmedId)}`)
            if (cRes.ok) {
              const cData = await cRes.json()
              const cGranted = Boolean(cData?.guardian_consent?.granted) && (
                cData?.end_user_consent_applicable
                  ? Boolean(cData?.end_user_consent?.granted)
                  : true
              )
              if (!cGranted && fetchId === activeFetchIdRef.current) {
                setPatientStatus({ exists: true, isConsented: false })
                latestRiskTsRef.current = null
                latestWearableRef.current = null
                setCurrentLocation(null)
                setLocationHistory([])
                setTrailMetadata([])
                setHistoryEntries([])
                setLatestWearable(null)
                setSafeZones([])
                setAlertMessages([])
                setAlertsError(null)
                setHistoryError(null)
                return
              }
            }
          } catch {
            // Fall through to standard HTTP error handling
          }
        }
        throw new Error(`HTTP ${res.status}: ${res.statusText}`)
      }
      const data = await res.json()

      // Prevent stale asynchronous responses from previous selection overwriting current one
      if (fetchId !== activeFetchIdRef.current) return

      // Concurrently query patient consent/registry to distinguish registered vs unknown patient
      let exists = false
      let isConsented = false
      try {
        const consentRes = await fetch(`/api/consent/${encodeURIComponent(trimmedId)}`)
        if (consentRes.ok) {
          const consentData = await consentRes.json()
          if (consentData.status !== 'not_found') {
            exists = true
            isConsented = Boolean(consentData.guardian_consent?.granted) && (
              consentData.end_user_consent_applicable
                ? Boolean(consentData.end_user_consent?.granted)
                : true
            )
          }
        }
      } catch (err) {
        console.warn('Consent check warning:', err)
      }

      if (fetchId !== activeFetchIdRef.current) return

      if (data.length > 0) {
        exists = true
      }

      setPatientStatus({ exists, isConsented })
      setHistoryEntries(data)

      // Seed location history and trail metadata from historical location data
      const allCoords = []
      const allMeta = []
      // data is newest first, reverse so oldest first for chronological trail
      const chronological = [...data].reverse()
      for (const entry of chronological) {
        if (entry.location && entry.location.lat != null && entry.location.lng != null) {
          allCoords.push([entry.location.lat, entry.location.lng])
          allMeta.push({
            timestamp: entry.timestamp || null,
            riskTier: entry.risk_tier || null,
            riskScore: entry.risk_score != null ? entry.risk_score : null,
            speed: entry.sensor_metrics?.speed_mps != null ? entry.sensor_metrics.speed_mps : null,
            accuracy: entry.sensor_metrics?.horizontal_accuracy_m != null ? entry.sensor_metrics.horizontal_accuracy_m : null,
            signalState: entry.signal_state || null,
            pdrTier: entry.pdr_tier || null,
            geofenceStatus: entry.geofence_status || null,
          })
        }
      }

      // Isolate the latest contiguous session segment (prevents connecting distant historical locations)
      const seededCoords = []
      const seededMeta = []
      if (allCoords.length > 0) {
        const lastIdx = allCoords.length - 1
        let sessionStartIdx = lastIdx
        for (let i = lastIdx - 1; i >= 0; i--) {
          const pt = allCoords[i]
          const nextPt = allCoords[i + 1]
          const dLat = Math.abs(nextPt[0] - pt[0])
          const dLng = Math.abs(nextPt[1] - pt[1])
          const t1 = new Date(allMeta[i]?.timestamp || 0)
          const t2 = new Date(allMeta[i + 1]?.timestamp || 0)
          const timeDiffMin = Math.abs(t2 - t1) / 60000
          if (dLat > 0.45 || dLng > 0.45 || timeDiffMin > 30) {
            sessionStartIdx = i + 1
            break
          }
          sessionStartIdx = i
        }
        for (let i = sessionStartIdx; i <= lastIdx; i++) {
          seededCoords.push(allCoords[i])
          seededMeta.push(allMeta[i])
        }
      }
      if (seededCoords.length > 0) {
        const last = seededCoords[seededCoords.length - 1]
        const latestHistMeta = seededMeta[seededMeta.length - 1]
        const histMs = latestHistMeta?.timestamp ? Date.parse(latestHistMeta.timestamp) : NaN
        const liveWsMs = latestRiskTsRef.current
        // Do not let an older REST snapshot overwrite a newer live WS location/trail
        if (liveWsMs == null || (Number.isFinite(histMs) && histMs >= liveWsMs)) {
          setCurrentLocation({ lat: last[0], lng: last[1] })
          setLocationHistory(seededCoords.slice(-30))
          setTrailMetadata(seededMeta.slice(-30))
        }
      } else if (latestRiskTsRef.current == null) {
        setCurrentLocation(null)
        setLocationHistory([])
        setTrailMetadata([])
      }

      // Query latest wearable biometrics for patient
      try {
        const wearRes = await fetch(`/api/wearable/${encodeURIComponent(trimmedId)}/latest`)
        if (wearRes.ok) {
          const wearData = await wearRes.json()
          if (fetchId === activeFetchIdRef.current) {
            if (wearData.status === 'SUCCESS' && wearData.reading) {
              const restWearable = {
                ...wearData.reading,
                evidence: wearData.evidence,
                age_seconds: wearData.age_seconds,
                is_stale: wearData.is_stale,
                freshness_timeout_sec: wearData.freshness_timeout_sec,
              }
              const restWMs = restWearable.timestamp ? Date.parse(restWearable.timestamp) : NaN
              const curW = latestWearableRef.current
              const curWMs = curW?.timestamp ? Date.parse(curW.timestamp) : null
              if (curWMs == null || !Number.isFinite(restWMs) || restWMs >= curWMs) {
                latestWearableRef.current = restWearable
                setLatestWearable(restWearable)
              }
            } else {
              latestWearableRef.current = null
              setLatestWearable(null)
            }
          }
        } else if ((wearRes.status === 401 || wearRes.status === 403) && fetchId === activeFetchIdRef.current) {
          latestWearableRef.current = null
          setLatestWearable(null)
        }
      } catch (wearErr) {
        console.warn('Wearable fetch non-blocking warning:', wearErr)
      }

      // Query patient safe zones from database
      try {
        const szRes = await fetch(`/api/safe-zones/${encodeURIComponent(trimmedId)}`)
        if (szRes.ok) {
          const szData = await szRes.json()
          if (fetchId === activeFetchIdRef.current) {
            setSafeZones(Array.isArray(szData) ? szData : [])
          }
        } else {
          if (fetchId === activeFetchIdRef.current) {
            setSafeZones([])
          }
        }
      } catch (szErr) {
        console.warn('Safe zones fetch non-blocking warning:', szErr)
        if (fetchId === activeFetchIdRef.current) {
          setSafeZones([])
        }
      }

      // Synchronize alerts via merged AbortController-guarded fetchAlerts without racing/clobbering WS
      fetchAlerts(trimmedId)
    } catch (err) {
      if (fetchId !== activeFetchIdRef.current) return
      console.error('Error fetching risk history:', err)
      setHistoryError(err.message)
      setCurrentLocation(null)
      setLocationHistory([])
      setTrailMetadata([])
      setHistoryEntries([])
      setPatientStatus({ exists: false, isConsented: false })
      setLatestWearable(null)
      setSafeZones([])
    } finally {
      if (fetchId === activeFetchIdRef.current) {
        setHistoryLoading(false)
      }
    }
  }

  // Polling helper to keep active alerts synchronized with backend SQLite database
  const fetchAlerts = async (targetId) => {
    const id = (targetId || userId || '').trim()
    if (!id) return
    if (
      authRequiredRef.current &&
      (!getAccessToken() ||
        currentUserRef.current?.role === 'technical' ||
        currentUserRef.current?.role === 'clinician')
    ) {
      return
    }

    // Abort previous in-flight alert fetch
    if (alertFetchAbortControllerRef.current) {
      alertFetchAbortControllerRef.current.abort()
    }
    const abortController = new AbortController()
    alertFetchAbortControllerRef.current = abortController

    setAlertsLoading(true)
    setAlertsError(null)

    try {
      const res = await fetch(`/api/alerts/user/${encodeURIComponent(id)}?limit=50`, {
        signal: abortController.signal,
      })
      if (!res.ok) {
        if (res.status === 403 && activeUserRef.current === id) {
          setAlertMessages([])
          setSafeZones([])
          setPatientStatus((prev) => (prev ? { ...prev, isConsented: false } : { exists: true, isConsented: false }))
          try {
            const errBody = await res.clone().json()
            if (typeof errBody?.detail === 'string' && errBody.detail.toLowerCase().includes('consent')) {
              setAlertsError(null)
              return
            }
          } catch {
            // Non-JSON 403 retains explicit error banner below
          }
        }
        throw new Error(`HTTP ${res.status}: ${res.statusText}`)
      }
      const data = await res.json()

      // Guard against delayed responses from prior user selections
      if (activeUserRef.current !== id) {
        return
      }

      if (Array.isArray(data)) {
        setAlertMessages((prev) => {
          // Merge persisted alerts with any real-time WebSocket alerts already received
          const alertMap = new Map()
          // 1. Seed with persisted alerts from backend
          for (const alert of data) {
            alertMap.set(alert.alert_id, alert)
          }
          // 2. Overlay any newer live/optimistic WebSocket alerts already captured in state
          //    for this exact user without letting stale PENDING or prior-user entries leak through
          for (const existing of prev) {
            if (existing.user_id && existing.user_id !== id) {
              continue
            }
            const persisted = alertMap.get(existing.alert_id)
            if (persisted) {
              const existingMs = existing.timestamp ? new Date(existing.timestamp).getTime() : 0
              const persistedMs = persisted.timestamp ? new Date(persisted.timestamp).getTime() : 0
              const existingNewer = Number.isFinite(existingMs) && Number.isFinite(persistedMs) && existingMs > persistedMs
              if (existing.isOptimistic || (existingNewer && persisted.status === 'PENDING')) {
                alertMap.set(existing.alert_id, { ...persisted, ...existing })
              } else {
                alertMap.set(existing.alert_id, {
                  ...(existing.sensitivity_multiplier != null ? { sensitivity_multiplier: existing.sensitivity_multiplier } : {}),
                  ...(existing.dismissal_count != null ? { dismissal_count: existing.dismissal_count } : {}),
                  ...(persisted.status === 'ESCALATED' && Array.isArray(existing.escalated_to) ? { escalated_to: existing.escalated_to } : {}),
                  ...persisted,
                })
              }
            } else {
              alertMap.set(existing.alert_id, existing)
            }
          }
          // 3. Return sorted descending by timestamp (newest first), max 20
          return Array.from(alertMap.values())
            .sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp))
            .slice(0, 20)
        })
      }
    } catch (err) {
      if (err.name === 'AbortError') {
        return
      }
      console.warn('Alert polling warning:', err)
      if (activeUserRef.current === id) {
        setAlertsError(err.message)
      }
    } finally {
      if (activeUserRef.current === id) {
        setAlertsLoading(false)
      }
    }
  }

  // Periodic polling for active alerts, safe zones, and companion state
  useEffect(() => {
    if (!userId || !userId.trim()) return
    if (authRequired && !currentUser) return
    if (authRequired && (currentUser?.role === 'technical' || currentUser?.role === 'clinician')) return
    if (activeView === 'family' || activeView === 'comparison' || activeView === 'clinician') return
    fetchAlerts(userId)
    const interval = setInterval(() => {
      fetchAlerts(userId)
      refreshSafeZones(userId)
    }, 2500)
    return () => clearInterval(interval)
  }, [userId, authRequired, currentUser, activeView])

  const refreshSafeZones = async (targetId) => {
    const id = (targetId || userId || '').trim()
    if (!id) return
    if (
      authRequiredRef.current &&
      (!getAccessToken() ||
        currentUserRef.current?.role === 'technical' ||
        currentUserRef.current?.role === 'clinician')
    ) {
      return
    }
    try {
      const res = await fetch(`/api/safe-zones/${encodeURIComponent(id)}`)
      if (activeUserRef.current !== id) return
      if (res.ok) {
        const data = await res.json()
        if (activeUserRef.current === id) {
          setSafeZones(Array.isArray(data) ? data : [])
        }
      } else if (res.status === 403 || res.status === 404) {
        setSafeZones([])
      }
    } catch (err) {
      console.warn('Refresh safe zones warning:', err)
    }
  }

  const handleAlertUpdate = (alertId, updateFields) => {
    setAlertMessages((prev) =>
      prev.map((a) => (a.alert_id === alertId ? { ...a, ...updateFields } : a))
    )
  }

  const handleConnectClick = (e, explicitId) => {
    if (e && typeof e.preventDefault === 'function') {
      e.preventDefault()
      e.stopPropagation()
    }
    const targetId = (typeof explicitId === 'string' && explicitId.trim())
      ? explicitId.trim()
      : (typeof e === 'string' && e.trim())
      ? e.trim()
      : (userId || '').trim()

    if (!targetId) {
      console.warn('[Dashboard] Connect aborted: patient ID is empty.')
      return
    }

    console.info('[Dashboard] handleConnectClick() fired for patient:', targetId)
    if (targetId !== userId) {
      setUserId(targetId)
    }

    if (isConnected) {
      if (targetId === userId) {
        console.warn('[Dashboard] handleConnectClick() suppressed: already connected.')
        return
      }
      disconnectSockets()
    }

    connectSockets(targetId)
  }

  const handleDisconnectClick = (e) => {
    if (e) {
      e.preventDefault()
      e.stopPropagation()
    }
    console.info('[Dashboard] handleDisconnectClick() fired: calling disconnectSockets()')
    disconnectSockets()
  }

  const handleReconnectClick = (e) => {
    if (e) {
      e.preventDefault()
      e.stopPropagation()
    }
    connectSockets(userId)
  }

  const latestRisk = riskMessages.length > 0 ? riskMessages[0] : null
  const latestHistory = historyEntries.length > 0 ? historyEntries[historyEntries.length - 1] : null
  const activeRisk = (() => {
    if (latestRisk && latestHistory) {
      const wsMs = latestRisk.timestamp ? Date.parse(latestRisk.timestamp) : NaN
      const histMs = latestHistory.timestamp ? Date.parse(latestHistory.timestamp) : NaN
      if (Number.isFinite(histMs) && Number.isFinite(wsMs) && histMs > wsMs) {
        return latestHistory
      }
      return latestRisk
    }
    return latestRisk || latestHistory
  })()

  // Synchronize document.body theme class with active view (Serene Hearth vs Technical)
  useEffect(() => {
    if (activeView === 'caregiver' || activeView === 'family') {
      document.body.classList.remove('caregiver-dark-theme')
      document.body.classList.remove('technical-theme')
      document.body.classList.add('caregiver-serene-theme')
    } else {
      document.body.classList.remove('caregiver-serene-theme')
      document.body.classList.remove('caregiver-dark-theme')
      document.body.classList.add('technical-theme')
    }
    return () => {
      document.body.classList.remove('caregiver-serene-theme')
      document.body.classList.remove('caregiver-dark-theme')
      document.body.classList.remove('technical-theme')
    }
  }, [activeView])

  // Test event listener for state-driven UI verification (gated to dev/test environments)
  useEffect(() => {
    const isTestable =
      Boolean(import.meta.env.DEV) ||
      import.meta.env.MODE === 'test' ||
      (typeof window !== 'undefined' && window.__ENABLE_TEST_HARNESS__ === true)

    if (!isTestable) return

    const handler = (e) => {
      if (e.detail?.riskMessages !== undefined) setRiskMessages(e.detail.riskMessages)
      if (e.detail?.alertMessages !== undefined) setAlertMessages(e.detail.alertMessages)
      if (e.detail?.alertWsStatus !== undefined) setAlertWsStatus(e.detail.alertWsStatus)
      if (e.detail?.riskWsStatus !== undefined) setRiskWsStatus(e.detail.riskWsStatus)
      if (e.detail?.isConnected !== undefined) setIsConnected(e.detail.isConnected)
      if (e.detail?.currentLocation !== undefined) setCurrentLocation(e.detail.currentLocation)
      if (e.detail?.locationHistory !== undefined) setLocationHistory(e.detail.locationHistory)
      if (e.detail?.trailMetadata !== undefined) setTrailMetadata(e.detail.trailMetadata)
    }
    window.addEventListener('__testInjectState', handler)
    return () => window.removeEventListener('__testInjectState', handler)
  }, [])

  const serverRole = authRequired ? currentUser?.role : null
  const caregiverAccessLevel =
    serverRole === 'caregiver'
      ? currentUser?.assigned_patients?.find((p) => p.patient_id === (userId || '').trim())?.access_level || 'secondary_caregiver'
      : 'primary_guardian'
  const canShowCaregiver = !authRequired || serverRole === 'caregiver' || serverRole === 'patient'
  const canShowClinician = authRequired && serverRole === 'clinician'
  const canShowTechnical = !authRequired || serverRole === 'technical'
  const canShowComparison = !authRequired || serverRole === 'technical' || serverRole === 'caregiver'

  if (!companionInviteToken && authRequired && !authChecked) {
    return (
      <div className="container" style={{ padding: '48px', textAlign: 'center', color: '#475569' }}>
        Verifying session...
      </div>
    )
  }

  if (!companionInviteToken && authRequired && !currentUser) {
    return (
      <div className="container">
        {backendError && (
          <div
            role="alert"
            style={{
              maxWidth: '520px',
              margin: '24px auto 0 auto',
              padding: '12px 16px',
              borderRadius: '10px',
              background: '#fef2f2',
              color: '#991b1b',
              border: '1px solid #fecaca',
              fontSize: '13px',
            }}
          >
            <strong>Backend Service Unavailable:</strong> {backendError}
          </div>
        )}
        <LoginView
          onAuthenticated={handleAuthSuccess}
          publicRegistrationEnabled={publicRegistrationEnabled}
        />
      </div>
    )
  }

  const canShowFamily = canShowCaregiver && serverRole !== 'patient'

  const clearFamilyInviteToken = () => {
    setFamilyInviteToken(null)
    if (typeof window !== 'undefined' && window.location?.search) {
      const params = new URLSearchParams(window.location.search)
      if (params.has('family_invite')) {
        params.delete('family_invite')
        const nextSearch = params.toString()
        window.history?.replaceState?.(
          {},
          '',
          `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ''}`
        )
      }
    }
  }

  const handleOpenMemberFromFamily = (targetPatientId, options = {}) => {
    const cleanTarget = (targetPatientId || '').trim()
    if (!cleanTarget) return
    if (cleanTarget !== (userId || '').trim()) {
      if (isConnected) {
        disconnectSockets()
      }
      setUserId(cleanTarget)
    }
    setOpenConsentOnLoadFor(options?.openConsent ? cleanTarget : null)
    setActiveView('caregiver')
  }

  const effectiveView =
    activeView === 'comparison' && canShowComparison
      ? 'comparison'
      : activeView === 'technical' && canShowTechnical
      ? 'technical'
      : activeView === 'clinician' && canShowClinician
      ? 'clinician'
      : activeView === 'family' && canShowFamily
      ? 'family'
      : canShowClinician
      ? 'clinician'
      : canShowCaregiver
      ? 'caregiver'
      : canShowTechnical
      ? 'technical'
      : 'comparison'

  return (
    <div
      className={`container ${
        effectiveView === 'caregiver' || effectiveView === 'family'
          ? 'caregiver-mode-active'
          : 'technical-mode-active'
      }`}
    >
      {/* Companion Invitation Portal (Active when invite token is captured) */}
      {companionInviteToken && (
        <CompanionInvitePortal
          inviteToken={companionInviteToken}
          onClose={() => {
            setCompanionInviteToken(null)
            if (typeof window !== 'undefined') {
              stripQueryParamFromWindow(window, 'companion_invite')
            }
          }}
        />
      )}

      {/* Top View Mode Switcher & Authenticated Session Strip */}
      <div className="view-mode-bar" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '10px' }}>
        <div className="view-mode-toggle">
          {canShowFamily && (
            <button
              type="button"
              className={`view-toggle-btn ${effectiveView === 'family' ? 'active' : ''}`}
              onClick={() => setActiveView('family')}
            >
              👨‍👩‍👧‍👦 Family Hub
            </button>
          )}
          {canShowCaregiver && (
            <button
              type="button"
              className={`view-toggle-btn ${effectiveView === 'caregiver' ? 'active' : ''}`}
              onClick={() => setActiveView('caregiver')}
            >
              🛡️ {serverRole === 'patient' ? 'My Safety View' : 'Caregiver View'}
            </button>
          )}
          {canShowClinician && (
            <button
              type="button"
              className={`view-toggle-btn ${effectiveView === 'clinician' ? 'active' : ''}`}
              onClick={() => setActiveView('clinician')}
            >
              🩺 Clinician View
            </button>
          )}
          {canShowTechnical && (
            <button
              type="button"
              className={`view-toggle-btn ${effectiveView === 'technical' ? 'active' : ''}`}
              onClick={() => setActiveView('technical')}
            >
              🛠️ Technical Inspector
            </button>
          )}
          {canShowComparison && (
            <button
              type="button"
              className={`view-toggle-btn ${effectiveView === 'comparison' ? 'active' : ''}`}
              onClick={() => setActiveView('comparison')}
            >
              📊 Model Comparison
            </button>
          )}
        </div>
        {currentUser && (
          <div style={{ display: 'flex', alignItems: 'center', gap: '10px', fontSize: '12px', color: '#475569' }}>
            <span>
              Signed in: <strong>{currentUser.email}</strong> ({currentUser.role})
            </span>
            <button
              type="button"
              onClick={handleLogout}
              style={{ padding: '4px 10px', borderRadius: '6px', border: '1px solid #cbd5e1', background: '#fff', cursor: 'pointer', fontSize: '12px' }}
            >
              Sign Out
            </button>
          </div>
        )}
      </div>

      {/* Render active interface: authorized by server role */}
      {effectiveView === 'comparison' ? (
        <ModelComparisonDashboard />
      ) : effectiveView === 'clinician' ? (
        <ClinicianDashboard
          userId={userId}
          setUserId={setUserId}
          assignedPatients={currentUser?.assigned_patients || []}
        />
      ) : effectiveView === 'family' ? (
        <FamilyDashboard
          currentUser={currentUser}
          authRequired={authRequired}
          selectedPatientId={userId}
          pendingInviteToken={familyInviteToken}
          onClearPendingInviteToken={clearFamilyInviteToken}
          onOpenMember={handleOpenMemberFromFamily}
          onMembersChanged={refreshCurrentUserProfile}
        />
      ) : effectiveView === 'caregiver' ? (
        <CaregiverDashboard
          userId={userId}
          setUserId={setUserId}
          isConnected={isConnected}
          handleConnectClick={handleConnectClick}
          handleDisconnectClick={handleDisconnectClick}
          handleReconnectClick={handleReconnectClick}
          riskWsStatus={riskWsStatus}
          alertWsStatus={alertWsStatus}
          currentLocation={currentLocation}
          locationHistory={locationHistory}
          trailMetadata={trailMetadata}
          activeRisk={activeRisk}
          latestRisk={latestRisk}
          historyEntries={historyEntries}
          alertMessages={alertMessages}
          handleAlertUpdate={handleAlertUpdate}
          historyLoading={historyLoading}
          historyError={historyError}
          fetchHistory={fetchHistory}
          patientStatus={patientStatus}
          latestWearable={latestWearable}
          safeZones={safeZones}
          refreshSafeZones={refreshSafeZones}
          alertsLoading={alertsLoading}
          alertsError={alertsError}
          fetchAlerts={fetchAlerts}
          devSimulationEnabled={devSimulationEnabled}
          caregiverAccessLevel={caregiverAccessLevel}
          assignedPatients={currentUser?.assigned_patients || []}
          userRole={serverRole || 'caregiver'}
          onSwitchToTechnical={canShowTechnical ? () => setActiveView('technical') : null}
          onBackToFamily={canShowFamily ? () => setActiveView('family') : null}
          autoOpenConsentFor={openConsentOnLoadFor}
          onClearAutoOpenConsent={() => setOpenConsentOnLoadFor(null)}
          pendingFamilyInviteToken={familyInviteToken}
          onClearPendingFamilyInviteToken={clearFamilyInviteToken}
          onConsentUpdated={() => fetchHistory(userId)}
        />
      ) : (
        <TechnicalDashboard
          userId={userId}
          setUserId={setUserId}
          isConnected={isConnected}
          handleConnectClick={handleConnectClick}
          handleDisconnectClick={handleDisconnectClick}
          handleReconnectClick={handleReconnectClick}
          riskWsStatus={riskWsStatus}
          alertWsStatus={alertWsStatus}
          currentLocation={currentLocation}
          locationHistory={locationHistory}
          trailMetadata={trailMetadata}
          activeRisk={activeRisk}
          latestRisk={latestRisk}
          historyEntries={historyEntries}
          alertMessages={alertMessages}
          handleAlertUpdate={handleAlertUpdate}
          historyLoading={historyLoading}
          historyError={historyError}
          fetchHistory={fetchHistory}
          patientStatus={patientStatus}
          latestWearable={latestWearable}
          safeZones={safeZones}
          refreshSafeZones={refreshSafeZones}
          alertsLoading={alertsLoading}
          alertsError={alertsError}
          fetchAlerts={fetchAlerts}
          devSimulationEnabled={devSimulationEnabled}
          authRequired={authRequired}
          currentUser={currentUser}
        />
      )}
    </div>
  )
}
