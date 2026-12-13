import React, { useState, useEffect } from 'react'
import MapPanel from '../MapPanel'
import TrustedCompanionPanel from '../companion/TrustedCompanionPanel'
import PatientConsentModal from './PatientConsentModal'
import SavedPlacesPanel from './SavedPlacesPanel'
import DailySummaryPanel from './DailySummaryPanel'
import CaregiverTeamGroupsPanel from './CaregiverTeamGroupsPanel'
import PatientCareProfilePanel from './PatientCareProfilePanel'
import DeviceManagementPanel from './DeviceManagementPanel'
import MedicationCarePanel from './MedicationCarePanel'
import DischargeTasksPanel from './DischargeTasksPanel'
import DailyCareLogPanel from './DailyCareLogPanel'
import PatientLocationSenderPanel from './PatientLocationSenderPanel'
import PatientFamilyInvitesPanel from '../family/PatientFamilyInvitesPanel'
import { getRelationshipIcon } from '../family/familyUtils'
import { getSafeZoneCategoryMeta } from './safeZoneCategories'
import { resolveHeartbeatDisplay } from './wearableDisplayUtils'
import {
  WEARABLE_FRESHNESS_TIMEOUT_SEC,
  resolveLocationReliability,
} from '../mlEvaluationStatus'

function getRelativeTime(timestamp, currentTime) {
  if (!timestamp) return '-'
  try {
    const diffMs = currentTime - new Date(timestamp).getTime()
    const diffSec = Math.max(0, Math.floor(diffMs / 1000))
    if (diffSec < 60) return `${diffSec}s ago`
    const diffMin = Math.floor(diffSec / 60)
    if (diffMin < 60) return `${diffMin}m ago`
    const diffHours = Math.floor(diffMin / 60)
    return `${diffHours}h ago`
  } catch {
    return timestamp
  }
}

export default function CaregiverDashboard({
  userId,
  setUserId,
  isConnected,
  handleConnectClick,
  handleDisconnectClick,
  handleReconnectClick,
  riskWsStatus,
  alertWsStatus,
  currentLocation,
  locationHistory,
  trailMetadata = [],
  activeRisk,
  latestRisk,
  historyEntries = [],
  alertMessages,
  handleAlertUpdate,
  alertsLoading = false,
  alertsError = null,
  fetchAlerts,
  patientStatus = null,
  latestWearable = null,
  safeZones = [],
  refreshSafeZones = null,
  devSimulationEnabled = false,
  caregiverAccessLevel = 'primary_guardian',
  assignedPatients = [],
  userRole = 'caregiver',
  onSwitchToTechnical,
  onBackToFamily = null,
  autoOpenConsentFor = null,
  onClearAutoOpenConsent = null,
  pendingFamilyInviteToken = null,
  onClearPendingFamilyInviteToken = null,
  onConsentUpdated = null,
}) {
  const canManageConsent = userRole === 'caregiver' && caregiverAccessLevel === 'primary_guardian'
  const canManageSafety = userRole === 'legacy_dev' || canManageConsent
  const canDismissAlerts = userRole !== 'patient'
  const canEscalateAlerts = userRole === 'legacy_dev' || canManageConsent
  const canTriggerSos = userRole === 'patient' || userRole === 'caregiver' || userRole === 'legacy_dev'
  const [inputUserId, setInputUserId] = useState(userId)
  const [now, setNow] = useState(Date.now())

  useEffect(() => {
    setInputUserId(userId)
  }, [userId])
  const [mapActionTrigger, setMapActionTrigger] = useState(null)
  const [zonePickerMode, setZonePickerMode] = useState(null)
  const [zoneDraft, setZoneDraft] = useState(null)
  const [isEditingSafeZone, setIsEditingSafeZone] = useState(false)
  const [pickedLocation, setPickedLocation] = useState(null)
  const [dismissingIds, setDismissingIds] = useState(new Set())
  const [acknowledgingIds, setAcknowledgingIds] = useState(new Set())
  const [escalatingIds, setEscalatingIds] = useState(new Set())
  const [dismissErrors, setDismissErrors] = useState({})
  const [recalibrationPrompt, setRecalibrationPrompt] = useState(null)
  const [alertFilter, setAlertFilter] = useState('all')
  const [sosSubmitting, setSosSubmitting] = useState(false)
  const [sosFeedback, setSosFeedback] = useState(null)
  const [expandedFeatureIndices, setExpandedFeatureIndices] = useState(new Set())
  const [expandedAlertIds, setExpandedAlertIds] = useState(new Set())
  const [activeCompanion, setActiveCompanion] = useState(null)
  const [activeLiveGroup, setActiveLiveGroup] = useState(null)
  const [liveGroupSnapshot, setLiveGroupSnapshot] = useState(null)
  const liveGroupReqRef = React.useRef('')
  const [patientConsent, setPatientConsent] = useState(null)
  const [consentLoading, setConsentLoading] = useState(false)
  const [showConsentModal, setShowConsentModal] = useState(false)
  const [familySwitcherMembers, setFamilySwitcherMembers] = useState([])
  const [patientDevices, setPatientDevices] = useState([])
  const [devicesLoading, setDevicesLoading] = useState(false)
  const [devicesFetchError, setDevicesFetchError] = useState(false)
  const [careProfile, setCareProfile] = useState(null)
  const [resolvingIds, setResolvingIds] = useState(new Set())
  const [revokingConsent, setRevokingConsent] = useState(false)
  const consentRequestUserRef = React.useRef((userId || '').trim())
  const deviceRequestUserRef = React.useRef((userId || '').trim())

  // Fetch patient consent record per §2.7
  const fetchPatientConsent = async (targetId) => {
    const trimmed = (targetId || '').trim()
    consentRequestUserRef.current = trimmed
    if (!trimmed) {
      setPatientConsent(null)
      return
    }
    setConsentLoading(true)
    try {
      const res = await fetch(`/api/consent/${encodeURIComponent(targetId.trim())}`)
      if (consentRequestUserRef.current !== trimmed) return
      if (res.ok) {
        const data = await res.json()
        if (consentRequestUserRef.current !== trimmed) return
        if (data.status === 'not_found') {
          setPatientConsent({ isConsented: false, record: null })
        } else if (data.guardian_consent?.granted) {
          const isFull = data.end_user_consent_applicable
            ? Boolean(data.end_user_consent?.granted)
            : true
          setPatientConsent({ isConsented: isFull, record: data })
        } else {
          setPatientConsent({ isConsented: false, record: data })
        }
      } else {
        setPatientConsent({ isConsented: false, record: null })
      }
    } catch (err) {
      if (consentRequestUserRef.current !== trimmed) return
      console.warn('Failed to fetch patient consent:', err)
      setPatientConsent({ isConsented: false, record: null })
    } finally {
      if (consentRequestUserRef.current === trimmed) {
        setConsentLoading(false)
      }
    }
  }

  // Fetch registered telemetry devices & server-side last_seen_at freshness
  const fetchPatientDevices = async (targetId) => {
    const trimmed = (targetId || '').trim()
    deviceRequestUserRef.current = trimmed
    if (!trimmed) {
      setPatientDevices([])
      setDevicesFetchError(false)
      return
    }
    setDevicesLoading(true)
    setDevicesFetchError(false)
    try {
      const res = await fetch(`/api/auth/devices/${encodeURIComponent(trimmed)}`)
      if (deviceRequestUserRef.current !== trimmed) return
      if (res.ok) {
        const data = await res.json()
        if (deviceRequestUserRef.current !== trimmed) return
        setPatientDevices(Array.isArray(data) ? data : [])
        setDevicesFetchError(false)
      } else {
        setPatientDevices([])
        setDevicesFetchError(true)
      }
    } catch {
      if (deviceRequestUserRef.current !== trimmed) return
      setPatientDevices([])
      setDevicesFetchError(true)
    } finally {
      if (deviceRequestUserRef.current === trimmed) {
        setDevicesLoading(false)
      }
    }
  }

  useEffect(() => {
    if (
      autoOpenConsentFor &&
      autoOpenConsentFor === (userId || '').trim() &&
      canManageConsent
    ) {
      setShowConsentModal(true)
      if (typeof onClearAutoOpenConsent === 'function') {
        onClearAutoOpenConsent()
      }
    }
  }, [autoOpenConsentFor, userId, canManageConsent, onClearAutoOpenConsent])

  useEffect(() => {
    if (userRole === 'patient') {
      setFamilySwitcherMembers([])
      return undefined
    }
    let cancelled = false
    fetch('/api/family/overview')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!cancelled && Array.isArray(data?.members)) {
          setFamilySwitcherMembers(data.members)
        }
      })
      .catch(() => {})
    return () => {
      cancelled = true
    }
  }, [userId, assignedPatients.length, userRole])

  useEffect(() => {
    setPatientConsent(null)
    setPatientDevices([])
    setDevicesFetchError(false)
    setSosFeedback(null)
    setActiveLiveGroup(null)
    setLiveGroupSnapshot(null)
    liveGroupReqRef.current = ''
    fetchPatientConsent(userId)
    fetchPatientDevices(userId)
  }, [userId])

  useEffect(() => {
    const groupId = activeLiveGroup?.group_id || ''
    const isConsentMissing = patientConsent != null && patientConsent.isConsented === false
    if (!groupId || isConsentMissing) {
      liveGroupReqRef.current = ''
      setLiveGroupSnapshot(null)
      if (isConsentMissing && activeLiveGroup) {
        setActiveLiveGroup(null)
      }
      return undefined
    }
    const reqKey = `${(userId || '').trim()}:${groupId}`
    liveGroupReqRef.current = reqKey
    let cancelled = false

    const pollLiveGroup = async () => {
      try {
        const res = await fetch(`/api/groups/${encodeURIComponent(groupId)}/live`)
        if (cancelled || liveGroupReqRef.current !== reqKey) return
        if (res.ok) {
          const data = await res.json()
          if (!cancelled && liveGroupReqRef.current === reqKey) {
            setLiveGroupSnapshot(data)
          }
        } else if (res.status === 401 || res.status === 403 || res.status === 404) {
          setActiveLiveGroup(null)
          setLiveGroupSnapshot(null)
        }
      } catch {
        // Keep last valid snapshot if transient network error during poll
      }
    }

    pollLiveGroup()
    const timer = setInterval(pollLiveGroup, 3000)
    return () => {
      cancelled = true
      clearInterval(timer)
    }
  }, [activeLiveGroup, userId, patientConsent])

  useEffect(() => {
    if (!isConnected || !(userId || '').trim()) return undefined
    const timer = setInterval(() => {
      fetchPatientDevices(userId)
    }, 30000)
    return () => clearInterval(timer)
  }, [isConnected, userId])

  useEffect(() => {
    if (patientStatus?.isConsented === false) {
      setPatientConsent((prev) => ({
        isConsented: false,
        record: prev?.record || null,
      }))
    }
  }, [patientStatus?.isConsented])

  const handleConsentRecorded = (record) => {
    const isFull = Boolean(record?.guardian_consent?.granted) && (
      record?.end_user_consent_applicable ? Boolean(record?.end_user_consent?.granted) : true
    )
    setPatientConsent({ isConsented: isFull, record })
    fetchPatientConsent(userId)
    if (typeof onConsentUpdated === 'function') {
      onConsentUpdated(record)
    }
  }

  const toggleFeatureExpand = (idx) => {
    setExpandedFeatureIndices((prev) => {
      const next = new Set(prev)
      if (next.has(idx)) {
        next.delete(idx)
      } else {
        next.add(idx)
      }
      return next
    })
  }

  const toggleAlertExpand = (alertId) => {
    setExpandedAlertIds((prev) => {
      const next = new Set(prev)
      if (next.has(alertId)) {
        next.delete(alertId)
      } else {
        next.add(alertId)
      }
      return next
    })
  }

  // Keep relative times fresh
  useEffect(() => {
    const interval = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(interval)
  }, [])

  // Dynamic user label (never hard-code Eleanor or Arthur)
  const personLabel = userId && userId.trim() ? `User (${userId.trim()})` : 'Monitored Person'

  // 1. Connection-State Semantics per Refinement 2
  const isRiskOnline = isConnected && riskWsStatus === 'open'
  const isRiskConnecting = isConnected && riskWsStatus === 'connecting'
  const isRiskOffline = !isConnected || riskWsStatus === 'closed' || riskWsStatus === 'error' || riskWsStatus === 'disconnected'

  const isAlertOnline = isConnected && alertWsStatus === 'open'
  const isAlertConnecting = isConnected && alertWsStatus === 'connecting'
  const isAlertOffline = !isConnected || alertWsStatus === 'closed' || alertWsStatus === 'error' || alertWsStatus === 'disconnected'

  // An alert-socket issue must NOT mark location monitoring as stopped if risk telemetry is flowing!
  const isAlertIssue = isRiskOnline && (alertWsStatus === 'closed' || alertWsStatus === 'error')

  // Data availability check
  const hasLiveTelemetry = isRiskOnline && latestRisk != null
  const hasHistoricalOnly = isRiskOnline && latestRisk == null && historyEntries && historyEntries.length > 0
  const isAwaitingTelemetry = isRiskOnline && latestRisk == null && (!historyEntries || historyEntries.length === 0)

  // Telemetry freshness & accuracy
  const effectiveRisk = latestRisk || activeRisk
  const telemetryTimestamp = effectiveRisk?.timestamp
  const telemetryTimeMs = telemetryTimestamp ? new Date(telemetryTimestamp).getTime() : null
  const telemetryAgeSec =
    telemetryTimeMs && !isNaN(telemetryTimeMs)
      ? Math.max(0, Math.floor((now - telemetryTimeMs) / 1000))
      : null
  const isTelemetryStale = telemetryAgeSec != null && telemetryAgeSec > 45
  const isLiveTelemetryFresh = isRiskOnline && latestRisk != null && !isTelemetryStale

  // Patient Heartbeat Biometrics derivation & Provenance Tracking
  const isConsentWithheld = patientConsent?.isConsented === false || patientStatus?.isConsented === false
  const activeWearable = isConsentWithheld ? null : (latestWearable || effectiveRisk?.wearable_metrics || null)
  const wearableTsMs = activeWearable?.timestamp ? Date.parse(activeWearable.timestamp) : NaN
  const rawAge = Number.isFinite(wearableTsMs)
    ? Math.max(0, Math.floor((now - wearableTsMs) / 1000))
    : (activeWearable?.age_seconds != null ? activeWearable.age_seconds : null)
  const freshnessTimeoutSec =
    Number(activeWearable?.freshness_timeout_sec) > 0
      ? Number(activeWearable.freshness_timeout_sec)
      : WEARABLE_FRESHNESS_TIMEOUT_SEC
  const isHrStale =
    !Number.isFinite(wearableTsMs) ||
    Boolean(activeWearable?.is_stale) ||
    (rawAge != null && rawAge > freshnessTimeoutSec)
  const hrEvidence = activeWearable?.evidence || effectiveRisk?.ml_evaluation?.heart_rate_evidence || null
  const hbDisplay = resolveHeartbeatDisplay({
    activeWearable,
    heartRateEvidence: hrEvidence,
    isRiskOnline,
    isRiskConnecting,
    isAwaitingTelemetry,
    isConsentWithheld,
    nowMs: now,
  })
  const heartRateBpm = hbDisplay.bpm
  const wearState = hbDisplay.wearState
  const sensorStatus = hbDisplay.sensorStatus
  const isSimulated = sensorStatus === 'SIMULATED_TEST_STREAM'
  const isHardware = hbDisplay.isHardware
  const provenanceLabel = hbDisplay.provenanceLabel
  // Preserve '(Simulated)' / '(Live)' provenance and isHrStale contracts via resolveHeartbeatDisplay
  const hrValueDisplay = isHrStale && hbDisplay.mode === 'live' ? `${heartRateBpm} BPM (Stale)` : hbDisplay.valueDisplay
  const hrHintDisplay = hbDisplay.hintDisplay
  const telemetryAge = telemetryTimestamp ? getRelativeTime(telemetryTimestamp, now) : null

  const hasValidLocation = Boolean(
    (currentLocation && currentLocation.lat != null && currentLocation.lng != null) ||
    (locationHistory && locationHistory.length > 0)
  )

  const {
    gpsAccuracy,
    isSignalDegraded,
    isAccuracyDegraded,
    isLocationUnreliable,
    geofenceStatus,
  } = resolveLocationReliability(effectiveRisk)
  const isGeofenceBreachActive = Boolean(
    geofenceStatus === 'BREACH_ACTIVE' ||
      alertMessages.some(
        (a) =>
          (a.status === 'PENDING' || a.status === 'ACKNOWLEDGED' || a.status === 'ESCALATED') &&
          a.zone_id &&
          a.zone_id.startsWith('zone_')
      )
  )
  const batteryPct = effectiveRisk?.sensor_metrics?.battery_pct
  const isBatteryAvailable = isRiskOnline && batteryPct != null

  const isLowBattery =
    effectiveRisk?.battery_override_active ||
    effectiveRisk?.polling_instruction?.mode === 'PULSE' ||
    effectiveRisk?.polling_instruction?.mode === 'LAST_GASP' ||
    (batteryPct != null && batteryPct < 15)

  let batteryStatusText = 'Battery: Unavailable'
  let batteryPillClass = 'pill-inactive'
  if (isBatteryAvailable) {
    if (isLowBattery) {
      batteryStatusText = `⚠️ Battery Low (${batteryPct}%)`
      batteryPillClass = 'pill-warning'
    } else if (isTelemetryStale) {
      batteryStatusText = `🔋 Battery ${batteryPct}% (Stale)`
      batteryPillClass = 'pill-warning'
    } else if (hasHistoricalOnly) {
      batteryStatusText = `🔋 Battery ${batteryPct}% (Cached)`
      batteryPillClass = 'pill-subtle'
    } else {
      batteryStatusText = `🔋 Battery ${batteryPct}%`
      batteryPillClass = 'pill-normal'
    }
  } else if (!isRiskOnline) {
    batteryStatusText = 'Battery: Stream Offline'
    batteryPillClass = 'pill-inactive'
  }

  // Truthful status mapping (evidence-based only, no unconditional proof of safety)
  let statusTitle = 'Stationary / Low Activity'
  let statusDescription = 'Low motion observed in recent observation window. Note: stationary state does not verify overall safety.'
  let statusBadgeClass = 'caregiver-badge-quiescent'
  let statusCardClass = 'caregiver-hero-quiescent'
  let statusIcon = '🛡️'
  let qualitativeNotice = null
  let actionTitle = 'STABLE / STANDBY'
  let actionContent = 'Routine check or standby. Device reports low activity.'
  let isActionUrgent = false

  const riskTier = effectiveRisk?.risk_tier || 'QUIESCENT'
  const isQuiescent = riskTier === 'QUIESCENT'
  const isNormalTransit = riskTier === 'NORMAL_TRANSIT'
  const isSuspicious = riskTier === 'SUSPICIOUS'
  const isCritical = riskTier === 'CRITICAL'

  if (patientConsent && patientConsent.isConsented === false) {
    statusTitle = 'Monitoring Disabled · Consent Required'
    statusDescription = 'Patient consent is not currently granted. Real-time tracking is paused and patient safety cannot be verified.'
    statusBadgeClass = 'caregiver-badge-offline'
    statusCardClass = 'caregiver-hero-offline'
    statusIcon = '⚪'
    actionTitle = 'CONSENT REQUIRED'
    actionContent = 'Consent must be granted before monitoring and safety alerts can resume.'
    isActionUrgent = true
  } else if (isRiskOffline) {
    statusTitle = 'Monitoring Disconnected'
    statusDescription = 'Live telemetry stream is disconnected. Real-time safety status cannot be verified.'
    statusBadgeClass = 'caregiver-badge-offline'
    statusCardClass = 'caregiver-hero-offline'
    statusIcon = '⚪'
    actionTitle = 'RECONNECT REQUIRED'
    actionContent = 'Stream is disconnected. Reconnect stream or check device connectivity.'
    isActionUrgent = true
  } else if (isRiskConnecting) {
    statusTitle = 'Connecting to Stream'
    statusDescription = 'Establishing real-time connection with monitoring service...'
    statusBadgeClass = 'caregiver-badge-connecting'
    statusCardClass = 'caregiver-hero-connecting'
    statusIcon = '🔄'
    actionTitle = 'CONNECTING'
    actionContent = 'Connecting... Live telemetry will appear momentarily.'
    isActionUrgent = false
  } else if (isAwaitingTelemetry) {
    statusTitle = 'Awaiting Initial Telemetry'
    statusDescription = 'Connected to monitoring service. Waiting for first device location and sensor fix.'
    statusBadgeClass = 'caregiver-badge-waiting'
    statusCardClass = 'caregiver-hero-waiting'
    statusIcon = '📡'
    actionTitle = 'AWAITING FIX'
    actionContent = 'Ensure monitored device is powered on and transmitting.'
    isActionUrgent = false
  } else if (hasHistoricalOnly) {
    const lastRecordedTime = effectiveRisk?.timestamp ? getRelativeTime(effectiveRisk.timestamp, now) : 'previously'
    if (isGeofenceBreachActive) {
      statusTitle = 'Safe Zone Departure Active (Historical Fix)'
      statusDescription = `A safe-zone departure was active when last recorded (${lastRecordedTime}). Awaiting live telemetry fix.`
      statusBadgeClass = 'caregiver-badge-critical'
      statusCardClass = 'caregiver-hero-critical'
      statusIcon = '🚨'
      qualitativeNotice = 'Active safe-zone departure; awaiting live telemetry confirmation.'
      actionTitle = 'IMMEDIATE CHECK'
      actionContent = `Verify status of ${personLabel}. Last recorded state showed safe-zone departure.`
      isActionUrgent = true
    } else if (isQuiescent) {
      statusTitle = 'Last Known: Stationary (Awaiting Live Fix)'
      statusDescription = `Stationary or low activity when last reported (${lastRecordedTime}). Live telemetry has not updated yet, so current safety cannot be verified.`
      statusBadgeClass = 'caregiver-badge-waiting'
      statusCardClass = 'caregiver-hero-waiting'
      statusIcon = '📡'
      actionTitle = 'AWAITING LIVE FIX · HISTORICAL ONLY'
      actionContent = 'Last reported status was stationary. Standing by for live telemetry.'
    } else if (isNormalTransit) {
      statusTitle = 'Last Known: Normal Pace (Awaiting Live Fix)'
      statusDescription = `Moving at a steady pace when last reported (${lastRecordedTime}). Live telemetry has not updated yet, so current safety cannot be verified.`
      statusBadgeClass = 'caregiver-badge-waiting'
      statusCardClass = 'caregiver-hero-waiting'
      statusIcon = '📡'
      actionTitle = 'AWAITING LIVE FIX · HISTORICAL ONLY'
      actionContent = 'Movement was steady when last reported. Standing by for live telemetry.'
    } else if (isSuspicious) {
      statusTitle = 'Last Known: Unusual Movement'
      statusDescription = `Unusual movement was flagged when last reported (${lastRecordedTime}). Awaiting live telemetry fix.`
      statusBadgeClass = 'caregiver-badge-suspicious'
      statusCardClass = 'caregiver-hero-suspicious'
      statusIcon = '⚠️'
      qualitativeNotice = 'Unusual movement pattern detected; monitoring closely.'
      actionTitle = 'VERIFY STATUS'
      actionContent = `Verify status of ${personLabel}. Last report was unusual.`
      isActionUrgent = true
    } else if (isCritical) {
      statusTitle = 'Last Known: Attention Recommended'
      statusDescription = `High-risk movement was flagged when last reported (${lastRecordedTime}). Awaiting live telemetry fix.`
      statusBadgeClass = 'caregiver-badge-critical'
      statusCardClass = 'caregiver-hero-critical'
      statusIcon = '🚨'
      qualitativeNotice = 'High-risk movement pattern detected. A prompt check is recommended.'
      actionTitle = 'VERIFY STATUS'
      actionContent = `Prompt verification recommended. Check on ${personLabel} directly.`
      isActionUrgent = true
    }
  } else if (isTelemetryStale) {
    const staleRelativeTime = telemetryTimestamp ? getRelativeTime(telemetryTimestamp, now) : 'previously'
    if (isGeofenceBreachActive) {
      statusTitle = 'Safe Zone Departure Active (Telemetry Silent)'
      statusDescription = `Safe-zone boundary breach was active before telemetry went silent (${staleRelativeTime}). Check on ${personLabel} immediately.`
      statusBadgeClass = 'caregiver-badge-critical'
      statusCardClass = 'caregiver-hero-critical'
      statusIcon = '🚨'
      qualitativeNotice = 'Active safe-zone departure with stale live telemetry.'
      actionTitle = 'IMMEDIATE CHECK'
      actionContent = `Check on ${personLabel} directly. Safe-zone departure active and telemetry is silent (${staleRelativeTime}).`
      isActionUrgent = true
    } else if (isQuiescent) {
      statusTitle = 'Last Known: Stationary (Telemetry Silent)'
      statusDescription = `Location & safety cannot be confirmed — live telemetry has been silent since ${staleRelativeTime} (last reported stationary).`
      statusBadgeClass = 'caregiver-badge-suspicious'
      statusCardClass = 'caregiver-hero-suspicious'
      statusIcon = '📡'
      actionTitle = 'LOCATION UNVERIFIED · TELEMETRY SILENT'
      actionContent = `No live telemetry received (${staleRelativeTime}). Check device connectivity or call to confirm safety.`
      isActionUrgent = false
    } else if (isNormalTransit) {
      statusTitle = 'Last Known: Normal Pace (Telemetry Silent)'
      statusDescription = `Location & safety cannot be confirmed — live telemetry has been silent since ${staleRelativeTime} (last reported moving normally).`
      statusBadgeClass = 'caregiver-badge-suspicious'
      statusCardClass = 'caregiver-hero-suspicious'
      statusIcon = '📡'
      actionTitle = 'LOCATION UNVERIFIED · TELEMETRY SILENT'
      actionContent = `No live telemetry received (${staleRelativeTime}). Check device connectivity or call to confirm safety.`
      isActionUrgent = false
    } else if (isSuspicious) {
      statusTitle = 'Last Known: Unusual Movement'
      statusDescription = `Unusual movement was flagged when last reported (${staleRelativeTime}). Telemetry is stale; verify status.`
      statusBadgeClass = 'caregiver-badge-suspicious'
      statusCardClass = 'caregiver-hero-suspicious'
      statusIcon = '⚠️'
      qualitativeNotice = 'Unusual movement pattern detected; monitoring closely.'
      actionTitle = 'VERIFY STATUS'
      actionContent = `Verify status of ${personLabel}. Last report was unusual and telemetry is delayed.`
      isActionUrgent = true
    } else if (isCritical) {
      statusTitle = 'Last Known: Attention Recommended'
      statusDescription = `High-risk movement was flagged when last reported (${staleRelativeTime}). Telemetry is stale; prompt check recommended.`
      statusBadgeClass = 'caregiver-badge-critical'
      statusCardClass = 'caregiver-hero-critical'
      statusIcon = '🚨'
      qualitativeNotice = 'High-risk movement pattern detected. A prompt check is recommended.'
      actionTitle = 'VERIFY STATUS'
      actionContent = `Prompt verification recommended. Check on ${personLabel} directly.`
      isActionUrgent = true
    }
  } else {
    // Live telemetry actively streaming
    if (isLocationUnreliable) {
      if (isCritical) {
        statusTitle = 'Attention Recommended · Location Unverified'
        statusDescription = 'High-risk movement flagged, and GPS coordinates are degraded or inaccurate (>25m). Check directly without relying on geofence verification.'
        statusBadgeClass = 'caregiver-badge-critical'
        statusCardClass = 'caregiver-hero-critical'
        statusIcon = '🚨'
        qualitativeNotice = 'GPS degraded/inaccurate; safe-zone verification paused.'
        actionTitle = 'IMMEDIATE CHECK'
        actionContent = `Prompt verification recommended. GPS is unreliable; check on ${personLabel} directly.`
        isActionUrgent = true
      } else if (isSuspicious) {
        statusTitle = isSignalDegraded ? 'Unusual Activity · GPS Degraded (PDR)' : 'Unusual Activity · Location Unverified'
        statusDescription = isSignalDegraded
          ? 'Unusual movement or untracked displacement reported under degraded GPS signal. Safe-zone verification is paused.'
          : 'Unusual movement reported while GPS accuracy exceeds 25m. Location cannot be reliably verified.'
        statusBadgeClass = 'caregiver-badge-suspicious'
        statusCardClass = 'caregiver-hero-suspicious'
        statusIcon = '⚠️'
        qualitativeNotice = 'GPS degraded/inaccurate; safe-zone verification paused.'
        actionTitle = 'VERIFY LOCATION'
        actionContent = `Check on ${personLabel} directly. GPS coordinates cannot currently verify safe-zone boundaries.`
        isActionUrgent = true
      } else {
        statusTitle = isSignalDegraded
          ? 'GPS Signal Degraded (Indoor / PDR Fallback)'
          : 'Location Unverified (Low GPS Accuracy)'
        statusDescription = isSignalDegraded
          ? 'Device is operating in GPS-degraded PDR fallback mode. Safe-zone boundary verification is paused; low motion does not confirm location safety.'
          : `GPS horizontal error (±${gpsAccuracy?.toFixed(1) || '>25'}m) exceeds the 25m boundary threshold. Safe-zone verification is paused.`
        statusBadgeClass = 'caregiver-badge-suspicious'
        statusCardClass = 'caregiver-hero-suspicious'
        statusIcon = '📡'
        qualitativeNotice = 'Location unverified: safe-zone status cannot be confirmed until reliable GPS resumes.'
        actionTitle = 'LOCATION UNVERIFIED'
        actionContent = `Safe-zone boundary checks for ${personLabel} are paused due to unreliable GPS. Standing by for clear fix.`
        isActionUrgent = false
      }
    } else if (isGeofenceBreachActive) {
      statusTitle = 'Safe Zone Departure Active'
      statusDescription = `Monitored person is outside designated safe zone boundaries.${isCritical || isSuspicious ? ' Elevated movement pattern also flagged.' : ''}`
      statusBadgeClass = 'caregiver-badge-critical'
      statusCardClass = 'caregiver-hero-critical'
      statusIcon = '🚨'
      qualitativeNotice = 'Safe-zone departure confirmed. Check on the monitored person directly.'
      actionTitle = 'IMMEDIATE CHECK'
      actionContent = `Prompt verification recommended. Check on ${personLabel} outside safe zone.`
      isActionUrgent = true
    } else if (isQuiescent) {
      statusTitle = 'Stationary / Low Activity'
      statusDescription = 'Low motion observed in recent window. Note: stationary state does not verify overall safety.'
      statusBadgeClass = 'caregiver-badge-quiescent'
      statusCardClass = 'caregiver-hero-quiescent'
      statusIcon = '🛡️'
      actionTitle = 'STABLE / STANDBY'
      actionContent = 'Routine check or standby. Device reports low activity.'
    } else if (isNormalTransit) {
      statusTitle = 'Normal Movement Pace'
      statusDescription = 'Moving at a steady, consistent pace in the latest observation window.'
      statusBadgeClass = 'caregiver-badge-normal'
      statusCardClass = 'caregiver-hero-normal'
      statusIcon = '🚶'
      actionTitle = 'STABLE / TRANSIT'
      actionContent = 'Routine monitoring active. Steady pace observed.'
    } else if (isSuspicious) {
      statusTitle = 'Unusual Movement Pattern'
      statusDescription = 'Irregular motion, pacing, or elevated velocity variance detected. Keep aware.'
      statusBadgeClass = 'caregiver-badge-suspicious'
      statusCardClass = 'caregiver-hero-suspicious'
      statusIcon = '⚠️'
      qualitativeNotice = 'Unusual movement pattern detected; monitoring closely.'
      actionTitle = 'ATTENTION RECOMMENDED'
      actionContent = `Check on ${personLabel} directly or confirm their location.`
      isActionUrgent = true
    } else if (isCritical) {
      statusTitle = 'Attention Recommended'
      statusDescription = 'Rapid progression or high-risk movement pattern detected. Immediate check suggested.'
      statusBadgeClass = 'caregiver-badge-critical'
      statusCardClass = 'caregiver-hero-critical'
      statusIcon = '🚨'
      qualitativeNotice = 'High-risk movement pattern detected. A prompt check is recommended.'
      actionTitle = 'IMMEDIATE CHECK'
      actionContent = `Prompt verification recommended. Check on ${personLabel} immediately.`
      isActionUrgent = true
    }
  }

  // Separate active (PENDING / ACKNOWLEDGED / ESCALATED) and historical alerts
  const pendingAlerts = alertMessages.filter((a) => a.status === 'PENDING')
  const pendingCount = pendingAlerts.length
  const activeAlerts = alertMessages.filter(
    (a) => a.status === 'PENDING' || a.status === 'ACKNOWLEDGED' || a.status === 'ESCALATED'
  )
  const activeAlertCount = activeAlerts.length
  const dismissedCount = alertMessages.filter((a) => a.status === 'DISMISSED_SAFE').length
  const historyAlertCount = alertMessages.filter(
    (a) => a.status === 'DISMISSED_SAFE' || a.status === 'AUTO_RESOLVED' || a.status === 'RESOLVED'
  ).length

  // Truthful Alert Empty-State Presentation per Safety Correction
  let emptyAlertTitle = 'No Active Alerts Recorded'
  let emptyAlertDesc = 'No geofence breach or safety alert events have been triggered.'
  let emptyAlertPillText = 'No active alerts'
  let emptyAlertZoneText = 'Continuous monitoring'
  let emptyAlertCardClass = 'empty-alert-nominal'
  let emptyAlertDiscClass = 'disc-nominal'
  let emptyAlertIcon = '🛡️'

  if (alertsLoading && alertMessages.length === 0) {
    emptyAlertTitle = 'Syncing Safety Alerts...'
    emptyAlertDesc = 'Checking server for active or past safety alerts...'
    emptyAlertPillText = 'Syncing'
    emptyAlertZoneText = 'Querying records'
    emptyAlertCardClass = 'empty-alert-awaiting'
    emptyAlertDiscClass = 'disc-awaiting'
    emptyAlertIcon = '🔄'
  } else if (alertsError && alertMessages.length === 0) {
    emptyAlertTitle = 'Alert Records Unavailable'
    emptyAlertDesc = `Unable to verify existing safety alerts: ${alertsError}. Live alerts will still stream if triggered.`
    emptyAlertPillText = 'Sync Error'
    emptyAlertZoneText = 'Safeguards unverified'
    emptyAlertCardClass = 'empty-alert-critical'
    emptyAlertDiscClass = 'disc-critical'
    emptyAlertIcon = '⚠️'
  } else if (isAlertOffline) {
    emptyAlertTitle = isRiskOffline ? 'Alerts Unavailable While Disconnected' : 'Alert Monitoring Unavailable'
    emptyAlertDesc = isRiskOffline
      ? 'Reconnect monitoring to retrieve saved alerts. Real-time safety status cannot be verified while disconnected.'
      : 'The alert stream is disconnected while movement telemetry is flowing. Critical safety notifications are currently unavailable.'
    emptyAlertPillText = 'Stream Offline'
    emptyAlertZoneText = 'Alerts inactive'
    emptyAlertCardClass = 'empty-alert-offline'
    emptyAlertDiscClass = 'disc-offline'
    emptyAlertIcon = '⚪'
  } else if (isAlertConnecting) {
    emptyAlertTitle = 'Connecting to Alert Service'
    emptyAlertDesc = 'Establishing real-time connection with alert monitoring stream...'
    emptyAlertPillText = 'Connecting'
    emptyAlertZoneText = 'Handshake in progress'
    emptyAlertCardClass = 'empty-alert-awaiting'
    emptyAlertDiscClass = 'disc-awaiting'
    emptyAlertIcon = '🔄'
  } else if (isCritical) {
    emptyAlertTitle = 'No Alert Triggered — High Movement Risk'
    emptyAlertDesc = hasLiveTelemetry
      ? 'Movement algorithms flag high-risk motion (Tier 3), but an alert notification has not met the multi-window threshold or boundary breach trigger yet. Check on the monitored person directly.'
      : 'Last recorded movement was flagged as high risk (Tier 3), but no formal alert event is on file. Awaiting live telemetry fix.'
    emptyAlertPillText = 'High Risk Movement'
    emptyAlertZoneText = 'Check person directly'
    emptyAlertCardClass = 'empty-alert-critical'
    emptyAlertDiscClass = 'disc-critical'
    emptyAlertIcon = '🚨'
  } else if (isSuspicious) {
    emptyAlertTitle = 'No Alert Triggered — Unusual Movement'
    emptyAlertDesc = hasLiveTelemetry
      ? 'Movement algorithms flag unusual motion (Tier 2), but an alert notification has not met the multi-window trigger threshold yet. Continue monitoring closely.'
      : 'Last recorded movement was flagged as unusual (Tier 2), but no formal alert event is on file. Awaiting live telemetry fix.'
    emptyAlertPillText = 'Elevated Risk'
    emptyAlertZoneText = 'Monitoring closely'
    emptyAlertCardClass = 'empty-alert-suspicious'
    emptyAlertDiscClass = 'disc-suspicious'
    emptyAlertIcon = '⚠️'
  } else if (!hasLiveTelemetry || isTelemetryStale) {
    // Stale, awaiting initial telemetry, or historical only
    emptyAlertTitle = 'No Active Alerts Recorded'
    emptyAlertDesc = hasHistoricalOnly
      ? 'No alert events currently recorded. Note: live telemetry is not actively streaming, so current safety cannot be inferred from the lack of alerts.'
      : isTelemetryStale
      ? `No alert events currently recorded. Note: telemetry is delayed (${telemetryAge || 'stale'}), so current safety cannot be inferred from the lack of alerts.`
      : 'Connected to monitoring service. Awaiting device telemetry to evaluate real-time motion and zone boundaries.'
    emptyAlertPillText = hasHistoricalOnly ? 'Historical Fix Only' : isTelemetryStale ? 'Telemetry Stale' : 'Awaiting Telemetry'
    emptyAlertZoneText = 'Safety unverified'
    emptyAlertCardClass = 'empty-alert-awaiting'
    emptyAlertDiscClass = 'disc-awaiting'
    emptyAlertIcon = '📡'
  } else {
    // Live telemetry streaming, QUIESCENT or NORMAL_TRANSIT
    emptyAlertTitle = 'No Active Alerts Recorded'
    emptyAlertDesc = 'No boundary breaches or multi-window movement alerts have been triggered in the current window. Note: absence of alerts does not independently verify overall safety.'
    emptyAlertPillText = 'No active alerts'
    emptyAlertZoneText = 'Continuous monitoring'
    emptyAlertCardClass = 'empty-alert-nominal'
    emptyAlertDiscClass = 'disc-nominal'
    emptyAlertIcon = '🛡️'
  }

  // Registered device health summary (derived from server /api/auth/devices records, never fabricated)
  const activeDevices = patientDevices.filter((d) => d.status === 'ACTIVE')
  const revokedDevices = patientDevices.filter((d) => d.status !== 'ACTIVE')
  const primaryDevice = activeDevices[0] || null
  const primaryDeviceSeenMs = primaryDevice?.last_seen_at ? new Date(primaryDevice.last_seen_at).getTime() : NaN
  const primaryDeviceSeenAgeSec = Number.isFinite(primaryDeviceSeenMs)
    ? Math.max(0, Math.floor((now - primaryDeviceSeenMs) / 1000))
    : null
  const isPrimaryDeviceSeenFresh = primaryDeviceSeenAgeSec != null && primaryDeviceSeenAgeSec <= 45

  // Explainability top features in plain language (no raw SHAP decimals)
  const topFeatures = activeRisk?.explainability?.top_features || []

  const isActionBusy = (alertId) =>
    acknowledgingIds.has(alertId) ||
    escalatingIds.has(alertId) ||
    dismissingIds.has(alertId) ||
    resolvingIds.has(alertId)

  const handleResolve = async (alert) => {
    const alertId = alert.alert_id
    if (!alertId || isActionBusy(alertId)) return
    setResolvingIds((prev) => new Set(prev).add(alertId))
    try {
      const res = await fetch(`/api/alerts/${encodeURIComponent(alertId)}/resolve`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ resolution_notes: 'Resolved by caregiver in Caregiver View' }),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`)
      }
      if (handleAlertUpdate && data.alert) {
        handleAlertUpdate(alertId, { ...data.alert, isOptimistic: false })
      }
    } catch (err) {
      setDismissErrors((prev) => ({
        ...prev,
        [alertId]: `Unable to resolve alert: ${err.message}`,
      }))
    } finally {
      setResolvingIds((prev) => {
        const next = new Set(prev)
        next.delete(alertId)
        return next
      })
    }
  }

  const handleRevokeTelemetryConsent = async () => {
    const trimmed = (userId || '').trim()
    if (!trimmed || revokingConsent) return
    setRevokingConsent(true)
    try {
      const res = await fetch('/api/consent/revoke', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ user_id: trimmed, scope: 'telemetry' }),
      })
      if (res.ok) {
        setPatientConsent((prev) => ({
          ...(prev || {}),
          isConsented: false,
        }))
      }
    } finally {
      setRevokingConsent(false)
    }
  }

  // Acknowledge / Escalate / SOS / Dismissal flows
  const handleAcknowledge = async (alert) => {
    const alertId = alert.alert_id
    if (!alertId || isActionBusy(alertId)) return

    setDismissErrors((prev) => {
      const next = { ...prev }
      delete next[alertId]
      return next
    })

    const previousStatus = alert.status
    setAcknowledgingIds((prev) => new Set(prev).add(alertId))
    handleAlertUpdate(alertId, { status: 'ACKNOWLEDGED', isOptimistic: true })

    try {
      const res = await fetch(`/api/alerts/${alertId}/acknowledge`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        if (res.status === 409 && fetchAlerts) {
          fetchAlerts(userId)
        }
        throw new Error(data.detail || `HTTP ${res.status}: ${res.statusText}`)
      }
      handleAlertUpdate(alertId, {
        status: data.alert?.status || 'ACKNOWLEDGED',
        acknowledged_at: data.acknowledged_at ?? data.alert?.acknowledged_at ?? new Date().toISOString(),
        acknowledged_by: data.acknowledged_by ?? data.alert?.acknowledged_by ?? null,
        isOptimistic: false,
      })
    } catch (err) {
      handleAlertUpdate(alertId, { status: previousStatus, isOptimistic: false })
      setDismissErrors((prev) => ({
        ...prev,
        [alertId]: `Unable to acknowledge alert: ${err.message}`,
      }))
    } finally {
      setAcknowledgingIds((prev) => {
        const next = new Set(prev)
        next.delete(alertId)
        return next
      })
    }
  }

  const handleEscalate = async (alert) => {
    const alertId = alert.alert_id
    if (!alertId || isActionBusy(alertId)) return

    setDismissErrors((prev) => {
      const next = { ...prev }
      delete next[alertId]
      return next
    })

    const previousStatus = alert.status
    const previousTier = alert.alert_tier
    setEscalatingIds((prev) => new Set(prev).add(alertId))
    handleAlertUpdate(alertId, { status: 'ESCALATED', alert_tier: 3, isOptimistic: true })

    try {
      const res = await fetch(`/api/alerts/${alertId}/escalate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        if (res.status === 409 && fetchAlerts) {
          fetchAlerts(userId)
        }
        throw new Error(data.detail || `HTTP ${res.status}: ${res.statusText}`)
      }
      handleAlertUpdate(alertId, {
        status: data.alert?.status || 'ESCALATED',
        alert_tier: data.alert?.alert_tier || 3,
        escalated_at: data.escalated_at ?? data.alert?.escalated_at ?? new Date().toISOString(),
        escalated_by: data.escalated_by ?? data.alert?.escalated_by ?? null,
        escalated_to: Array.isArray(data.escalated_to) ? data.escalated_to : [],
        isOptimistic: false,
      })
    } catch (err) {
      handleAlertUpdate(alertId, {
        status: previousStatus,
        alert_tier: previousTier,
        isOptimistic: false,
      })
      setDismissErrors((prev) => ({
        ...prev,
        [alertId]: `Unable to escalate alert: ${err.message}`,
      }))
    } finally {
      setEscalatingIds((prev) => {
        const next = new Set(prev)
        next.delete(alertId)
        return next
      })
    }
  }

  const handleTriggerSos = async () => {
    const trimmed = (userId || '').trim()
    if (!trimmed || sosSubmitting) return
    setSosSubmitting(true)
    setSosFeedback(null)
    try {
      const body = { user_id: trimmed }
      if (currentLocation?.lat != null && currentLocation?.lng != null) {
        body.lat = currentLocation.lat
        body.lng = currentLocation.lng
      }
      const res = await fetch('/api/alerts/sos', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`)
      }
      setSosFeedback({
        type: 'success',
        message: data.created ? 'Tier-3 SOS alert triggered.' : 'Active SOS alert updated.',
      })
      if (fetchAlerts) {
        fetchAlerts(trimmed)
      }
    } catch (err) {
      setSosFeedback({
        type: 'error',
        message: `SOS request failed: ${err.message}`,
      })
    } finally {
      setSosSubmitting(false)
    }
  }

  // Dismissal flow (uses exact same backend API & optimistic update)
  const handleDismiss = async (alert) => {
    const alertId = alert.alert_id
    if (!alertId || isActionBusy(alertId)) return

    setDismissErrors((prev) => {
      const next = { ...prev }
      delete next[alertId]
      return next
    })

    const previousStatus = alert.status
    const previousMultiplier = alert.sensitivity_multiplier

    setDismissingIds((prev) => new Set(prev).add(alertId))

    // Optimistic UI update
    handleAlertUpdate(alertId, {
      status: 'DISMISSED_SAFE',
      isOptimistic: true,
    })

    try {
      const res = await fetch(`/api/alerts/${alertId}/dismiss`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      })

      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        if (res.status === 409 && fetchAlerts) {
          fetchAlerts(userId)
        }
        throw new Error(data.detail || `HTTP ${res.status}: ${res.statusText}`)
      }

      // Case A: 4th dismissal requiring formal recalibration
      if (data.status === 'recalibration_required') {
        handleAlertUpdate(alertId, {
          status: previousStatus,
          isOptimistic: false,
        })
        setRecalibrationPrompt({
          alertId,
          gridCellId: alert.grid_cell_id,
          message:
            data.message ||
            'Routine change detected. Add this route to the Safe Mobility Profile permanently?',
        })
        return
      }

      // Case B: Normal dismissal
      handleAlertUpdate(alertId, {
        status: 'DISMISSED_SAFE',
        sensitivity_multiplier: data.cell_sensitivity_multiplier,
        dismissal_count: data.dismissal_count_in_window,
        isOptimistic: false,
      })
    } catch (err) {
      console.error(`Failed to dismiss alert ${alertId}:`, err)
      handleAlertUpdate(alertId, {
        status: previousStatus,
        sensitivity_multiplier: previousMultiplier,
        isOptimistic: false,
      })
      setDismissErrors((prev) => ({
        ...prev,
        [alertId]: `Unable to confirm and dismiss alert: ${err.message}`,
      }))
    } finally {
      setDismissingIds((prev) => {
        const next = new Set(prev)
        next.delete(alertId)
        return next
      })
    }
  }

  const handleRecalibrationAnswer = (choice) => {
    if (choice === 'Yes' || choice === 'Update Baseline') {
      console.info(
        `[Safe Mobility Profile] Caregiver requested baseline sensitivity update for cell ${recalibrationPrompt?.gridCellId}. Note: baseline adjustments modify alert frequency and do not certify route safety.`
      )
    } else {
      console.info(
        `[Safe Mobility Profile] Caregiver retained standard sensitivity safeguards for cell ${recalibrationPrompt?.gridCellId}.`
      )
    }
    setRecalibrationPrompt(null)
  }

  return (
    <div className="caregiver-dashboard-container">
      {/* 1. Serene Hearth Header with Integrated Person Identifier & Controls */}
      <header className="caregiver-header">
        <div className="caregiver-header-main">
          <div className="caregiver-identity-lockup">
            <div className="caregiver-avatar">
              <span className="avatar-icon">🛡️</span>
            </div>
            <div className="caregiver-identity-info">
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                <div className="caregiver-eyebrow">CAREGIVER SAFETY INTEL</div>
                {onBackToFamily && userRole !== 'patient' && (
                  <button
                    type="button"
                    className="family-back-btn"
                    onClick={onBackToFamily}
                  >
                    ← Family Hub
                  </button>
                )}
              </div>
              <div className="caregiver-title-row">
                <h1 className="caregiver-title">Mobility Guardian</h1>
                <div className="caregiver-person-badge">
                  <span className={`beacon-dot ${isRiskOnline ? 'beacon-live' : 'beacon-offline'}`} />
                  <span>Monitored: <strong>{personLabel}</strong></span>
                  <span className="badge-divider">·</span>
                  <span className="beacon-status-text">{isRiskOnline ? 'Beacon Linked' : 'Stream Disconnected'}</span>
                </div>
              </div>
            </div>
          </div>

          {/* Integrated Monitoring Controls Form */}
          <form
            onSubmit={(e) => {
              if (e) {
                e.preventDefault()
                e.stopPropagation()
              }
              const trimmed = (inputUserId || '').trim()
              if (!trimmed) return
              if (!isConnected) {
                if (trimmed !== userId) {
                  setUserId(trimmed)
                }
                handleConnectClick(e, trimmed)
              } else {
                handleDisconnectClick()
              }
            }}
            className="caregiver-controls-inline"
          >
            <div className="control-group-compact">
              <label htmlFor="caregiver-user-id" className="control-label-compact">Person ID</label>
              <input
                id="caregiver-user-id"
                type="text"
                className="control-input-compact"
                value={inputUserId}
                disabled={userRole === 'patient'}
                title={
                  userRole === 'patient'
                    ? 'Patients can only monitor their own profile'
                    : assignedPatients.length > 0
                    ? `Assigned patients: ${assignedPatients.map((p) => p.patient_id).join(', ')}`
                    : undefined
                }
                onChange={(e) => {
                  if (userRole === 'patient') return
                  setInputUserId(e.target.value)
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault()
                    if (userRole === 'patient') return
                    const trimmed = (inputUserId || '').trim()
                    if (!trimmed) return
                    if (isConnected) handleDisconnectClick()
                    setUserId(trimmed)
                  }
                }}
                placeholder="e.g. test_user_000"
              />
            </div>
            {!isConnected ? (
              <button type="submit" className="caregiver-btn caregiver-btn-primary">
                Start Monitoring
              </button>
            ) : (
              <button
                type="button"
                className="caregiver-btn caregiver-btn-danger"
                onClick={handleDisconnectClick}
              >
                Stop Monitoring
              </button>
            )}
            {isConnected &&
              (riskWsStatus === 'closed' ||
                riskWsStatus === 'error' ||
                alertWsStatus === 'closed' ||
                alertWsStatus === 'error') && (
                <button
                  type="button"
                  className="caregiver-btn caregiver-btn-secondary"
                  onClick={handleReconnectClick}
                >
                  Reconnect
                </button>
              )}
          </form>
        </div>

        {/* Linked Family Quick-Switcher (when multiple or assigned members exist) */}
        {userRole !== 'patient' &&
          (() => {
            const switcherList =
              familySwitcherMembers.length > 0
                ? familySwitcherMembers
                : assignedPatients.map((p) => ({
                    patient_id: p.patient_id,
                    display_name: p.display_name || p.patient_id,
                    relationship: p.relationship || 'Family Member',
                  }))
            if (switcherList.length === 0) return null
            return (
              <div className="family-quick-switcher" data-testid="caregiver-member-switcher">
                <span className="family-switcher-label">Switch Loved One:</span>
                <div className="family-switcher-pills">
                  {switcherList.map((m) => {
                    const isCurrent = m.patient_id === (userId || '').trim()
                    return (
                      <button
                        key={m.patient_id}
                        type="button"
                        className={`family-switcher-pill ${isCurrent ? 'active' : ''}`}
                        onClick={() => {
                          if (isCurrent) return
                          if (isConnected) handleDisconnectClick()
                          setUserId(m.patient_id)
                        }}
                      >
                        <span aria-hidden="true">{getRelationshipIcon(m.relationship)}</span>
                        <span>{m.display_name || m.patient_id}</span>
                      </button>
                    )
                  })}
                </div>
              </div>
            )
          })()}

        {/* Live Status Indicators Bar */}
        <div className="caregiver-header-badges">
          {/* Patient Consent Status Pill */}
          {patientConsent?.isConsented ? (
            <>
              <span
                className="caregiver-status-pill pill-active"
                title="Authorized patient & guardian consent on file (§2.7)"
              >
                <span className="pill-dot"></span>
                ✓ Patient Consent on File
              </span>
              {canManageConsent && (
                <button
                  type="button"
                  className="caregiver-status-pill pill-subtle clickable"
                  disabled={revokingConsent}
                  onClick={handleRevokeTelemetryConsent}
                  title="Stop telemetry & location tracking while keeping care profile accessible"
                >
                  {revokingConsent ? 'Revoking...' : 'Revoke Telemetry Consent'}
                </button>
              )}
            </>
          ) : canManageConsent ? (
            <button
              type="button"
              className="caregiver-status-pill pill-consent-required clickable"
              onClick={() => setShowConsentModal(true)}
              title="Click to set up authorized patient consent"
            >
              ⚠️ Patient Consent Required
            </button>
          ) : (
            <span
              className="caregiver-status-pill pill-consent-required"
              title="Only the primary guardian can record patient consent"
            >
              ⚠️ Patient Consent Required (Primary Guardian Only)
            </span>
          )}
          <span
            className={`caregiver-status-pill ${
              !isRiskOnline
                ? 'pill-inactive'
                : isRiskConnecting
                ? 'pill-connecting'
                : latestRisk == null && hasHistoricalOnly
                ? 'pill-subtle'
                : latestRisk == null
                ? 'pill-subtle'
                : isTelemetryStale
                ? 'pill-warning'
                : 'pill-active'
            }`}
          >
            <span className="pill-dot"></span>
            {!isRiskOnline
              ? 'Stream Disconnected'
              : isRiskConnecting
              ? 'Connecting Stream...'
              : latestRisk == null && hasHistoricalOnly
              ? 'Socket Open · Standby for Live GPS'
              : latestRisk == null
              ? 'Socket Open · Awaiting First Fix'
              : isTelemetryStale
              ? `Socket Open · GPS Stale (${telemetryTimestamp ? getRelativeTime(telemetryTimestamp, now) : 'delayed'})`
              : 'Telemetry Stream: Synchronized'}
          </span>

          <span className={`caregiver-status-pill ${batteryPillClass}`}>
            {batteryStatusText}
          </span>

          <span className={`caregiver-status-pill ${isRiskOnline && hasValidLocation && isLocationUnreliable && !isTelemetryStale ? 'pill-warning' : 'pill-subtle'}`}>
            🛰️ {!isRiskOnline
              ? 'GPS: Stream Offline'
              : !hasValidLocation
              ? 'GPS: Fix Unavailable'
              : gpsAccuracy != null
              ? `GPS ±${gpsAccuracy.toFixed(1)}m${
                  isTelemetryStale
                    ? ' (Stale)'
                    : latestRisk == null && hasHistoricalOnly
                    ? ' (Historical)'
                    : isSignalDegraded
                    ? ' (Degraded · PDR)'
                    : isAccuracyDegraded
                    ? ' (>25m Unverified)'
                    : isGeofenceBreachActive
                    ? ' (Breach)'
                    : ''
                }`
              : isSignalDegraded
              ? 'GPS: Degraded (PDR)'
              : 'GPS: Unavailable'}
          </span>

          {isAlertIssue && (
            <span className="caregiver-status-pill pill-alert-issue">
              ⚠️ Alerts Sync Issue
            </span>
          )}
        </div>
      </header>

      {/* 2. Serene Hearth Status Hero Banner with Integrated Care Action Strip */}
      <section className={`caregiver-hero-banner ${statusCardClass}`}>
        {/* Top Status & Freshness Row */}
        <div className="caregiver-hero-top-row">
          <div className="hero-status-pill-group">
            <div className={`hero-status-badge ${statusBadgeClass}`}>
              <span className="hero-status-dot-ping"></span>
              <span className="hero-status-title-text">{statusTitle}</span>
            </div>
            <span className="hero-divider-dot">·</span>
            <span className="hero-context-tag">
              {isRiskOffline ? 'Stream Inactive' : `Tier: ${riskTier}`}
            </span>
          </div>

          <div className="hero-telemetry-freshness-group">
            <span className="freshness-chip tabular-nums">
              🛰️ {!isRiskOnline
                ? 'GPS: Offline'
                : !hasValidLocation
                ? 'GPS: Fix Unavailable'
                : gpsAccuracy != null
                ? `GPS ±${gpsAccuracy.toFixed(1)}m HDOP${
                    isTelemetryStale
                      ? ' (Stale)'
                      : latestRisk == null && hasHistoricalOnly
                      ? ' (Historical)'
                      : isSignalDegraded
                      ? ' (Degraded · PDR)'
                      : isAccuracyDegraded
                      ? ' (Unverified >25m)'
                      : ''
                  }`
                : 'GPS: Awaiting Fix'}
            </span>
            <span className="freshness-chip tabular-nums">
              🔋 {isBatteryAvailable
                ? `${batteryPct}%${isTelemetryStale ? ' (Stale)' : latestRisk == null && hasHistoricalOnly ? ' (Cached)' : ''}`
                : !isRiskOnline ? 'Battery: Offline' : 'Battery: N/A'}
            </span>
            <span className="freshness-chip age-chip tabular-nums">
              ⏱️ {effectiveRisk?.timestamp ? getRelativeTime(effectiveRisk.timestamp, now) : 'Stream Inactive'}
            </span>
          </div>
        </div>

        <p className="hero-status-description">{statusDescription}</p>

        {/* Bottom Care Action Card & Quick Utility Actions */}
        <div className="caregiver-hero-action-card">
          <div className="hero-action-content-box">
            <div className="hero-action-tag-row">
              <span className={`hero-action-type-tag ${isActionUrgent ? 'tag-urgent' : 'tag-stable'}`}>
                CARE ACTION: {actionTitle}
              </span>
            </div>
            <p className="hero-action-narrative">
              {actionContent}
            </p>
            {qualitativeNotice && (
              <div className="hero-action-qualitative">
                {qualitativeNotice}
              </div>
            )}
          </div>

          {/* Approved Genuine Application Utilities (Section 6) */}
          <div className="hero-action-buttons-group">
            {pendingCount > 0 && (
              <button
                type="button"
                className="hero-action-btn hero-btn-urgent-alerts"
                onClick={() => {
                  const el = typeof document !== 'undefined' ? document.getElementById('caregiver-alerts-section') : null
                  if (el && typeof el.scrollIntoView === 'function') {
                    el.scrollIntoView({ behavior: 'smooth', block: 'start' })
                  }
                }}
                title="Jump to active safety alerts requiring review"
              >
                <span>⚠️</span>
                <span>{pendingCount} Active Alert{pendingCount === 1 ? '' : 's'} · Review</span>
              </button>
            )}
            <button
              type="button"
              className="hero-action-btn hero-btn-primary"
              onClick={() => setMapActionTrigger({ type: 'recenter', key: Date.now() })}
              title="Focus map on latest valid coordinates"
            >
              <span>🎯</span>
              <span>Recenter Map</span>
            </button>
            <button
              type="button"
              className="hero-action-btn hero-btn-secondary"
              onClick={() => setMapActionTrigger({ type: 'focusTrail', key: Date.now() })}
              title="Fit map viewport to full trajectory trail"
            >
              <span>🗺️</span>
              <span>Focus Trail</span>
            </button>
            {typeof onSwitchToTechnical === 'function' && (
              <button
                type="button"
                className="hero-action-btn hero-btn-outline"
                onClick={onSwitchToTechnical}
                title="Switch to Operator Technical Inspector"
              >
                <span>🛠️</span>
                <span>Technical View</span>
              </button>
            )}
          </div>
        </div>
      </section>

      {/* 3. Compact 4-Metric Summary Strip */}
      <div className="caregiver-metrics-strip">
        <div className="caregiver-metric-card">
          <div className="metric-icon-disc metric-disc-shield">{statusIcon}</div>
          <div className="metric-content">
            <span className="metric-eyebrow">Safety Status</span>
            <span className="metric-value">{statusTitle}</span>
            <span className="metric-hint">
              {patientConsent && patientConsent.isConsented === false
                ? 'Consent required'
                : !isRiskOnline
                ? 'Stream disconnected'
                : isRiskConnecting
                ? 'Connecting stream...'
                : isAwaitingTelemetry
                ? 'Awaiting initial fix'
                : isGeofenceBreachActive
                ? 'Outside safe zone'
                : isLocationUnreliable
                ? 'GPS unverified'
                : isTelemetryStale
                ? `Risk Tier: ${riskTier} (Stale fix)`
                : latestRisk == null && hasHistoricalOnly
                ? `Risk Tier: ${riskTier} (Historical)`
                : `Risk Tier: ${riskTier}`}
            </span>
          </div>
        </div>

        <div className="caregiver-metric-card">
          <div className="metric-icon-disc metric-disc-pace">⚡</div>
          <div className="metric-content">
            <span className="metric-eyebrow">Movement Pace</span>
            <span className="metric-value">
              {!isRiskOnline
                ? 'Stream Offline'
                : isRiskConnecting
                ? 'Connecting...'
                : isAwaitingTelemetry
                ? 'Awaiting Fix'
                : effectiveRisk?.sensor_metrics?.speed_mps != null
                ? `${(effectiveRisk.sensor_metrics.speed_mps * 3.6).toFixed(1)} km/h`
                : 'Stationary'}
            </span>
            <span className="metric-hint">
              {!isRiskOnline
                ? 'Telemetry offline'
                : isRiskConnecting
                ? 'Connecting to telemetry...'
                : isAwaitingTelemetry
                ? 'Awaiting sensor readings'
                : isTelemetryStale
                ? `Last reported ${telemetryAge || 'previously'}`
                : hasHistoricalOnly
                ? `Last reported ${telemetryAge || 'previously'}`
                : effectiveRisk?.sensor_metrics?.speed_mps != null
                ? `${effectiveRisk.sensor_metrics.speed_mps.toFixed(1)} m/s instantaneous`
                : 'Low activity window'}
            </span>
          </div>
        </div>

        <div className="caregiver-metric-card" data-testid="caregiver-metric-device-health">
          <div className="metric-icon-disc metric-disc-battery">
            {isLowBattery ? '⚠️' : '🔋'}
          </div>
          <div className="metric-content">
            <span className="metric-eyebrow">Device Power &amp; Health</span>
            <span className="metric-value">
              {!isRiskOnline
                ? primaryDevice
                  ? `${activeDevices.length} Active`
                  : revokedDevices.length > 0
                  ? 'No Active Devices'
                  : 'Stream Offline'
                : isRiskConnecting
                ? 'Connecting...'
                : isBatteryAvailable
                ? `${batteryPct}% Charged${isTelemetryStale ? ' (Stale)' : ''}`
                : primaryDevice
                ? `${activeDevices.length} Active Device${activeDevices.length === 1 ? '' : 's'}`
                : revokedDevices.length > 0
                ? 'No Active Devices'
                : devicesFetchError
                ? 'Status Unknown'
                : 'Not Reported'}
            </span>
            <span className="metric-hint">
              {(() => {
                const powerHint = !isRiskOnline
                  ? 'Stream disconnected'
                  : isRiskConnecting
                  ? 'Connecting to stream...'
                  : isLowBattery
                  ? 'Pulse power-saving mode'
                  : isTelemetryStale
                  ? `Cached (${telemetryAge || 'stale'})`
                  : latestRisk == null && hasHistoricalOnly
                  ? 'Cached from historical fix'
                  : isLiveTelemetryFresh
                  ? 'Live battery telemetry'
                  : devicesLoading
                  ? 'Checking device registry...'
                  : 'Awaiting telemetry'
                const deviceHint = primaryDevice
                  ? `${primaryDevice.device_name} · ${
                      primaryDevice.last_seen_at
                        ? isPrimaryDeviceSeenFresh
                          ? `Seen ${getRelativeTime(primaryDevice.last_seen_at, now)}`
                          : `Stale (${getRelativeTime(primaryDevice.last_seen_at, now)})`
                        : 'Never seen'
                    }`
                  : revokedDevices.length > 0
                  ? 'Registered device revoked'
                  : devicesFetchError
                  ? 'Device registry unavailable'
                  : null
                return deviceHint ? `${deviceHint} · ${powerHint}` : powerHint
              })()}
            </span>
          </div>
        </div>

        <div className="caregiver-metric-card">
          <div className="metric-icon-disc metric-disc-trail">📍</div>
          <div className="metric-content">
            <span className="metric-eyebrow">Walking Trail</span>
            <span className="metric-value">
              {locationHistory.length} Waypoint{locationHistory.length === 1 ? '' : 's'}
            </span>
            <span className="metric-hint">
              {locationHistory.length === 0
                ? !isRiskOnline
                  ? 'No recorded trail'
                  : isRiskConnecting
                  ? 'Connecting...'
                  : isCritical
                  ? 'GPS fix unavailable · Risk: CRITICAL'
                  : isSuspicious
                  ? 'GPS fix unavailable · Risk: SUSPICIOUS'
                  : 'Awaiting device fix'
                : !isRiskOnline
                ? `Recorded trail (${locationHistory.length} points)`
                : isTelemetryStale
                ? `Trail paused · ${telemetryAge || 'stale'}`
                : hasHistoricalOnly
                ? `Trail paused · ${telemetryAge || 'historical'}`
                : isLiveTelemetryFresh
                ? '● Live trail tracking'
                : `Recorded trail (${locationHistory.length} points)`}
            </span>
          </div>
        </div>

        <div className="caregiver-metric-card" data-testid="caregiver-metric-heartbeat">
          <div className={`metric-icon-disc metric-disc-heart ${hbDisplay.pulseActive ? 'heartbeat-pulsing' : ''}`}>
            💓
          </div>
          <div className="metric-content">
            <div className="metric-header-row" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '6px' }}>
              <span className="metric-eyebrow">Patient Heartbeat</span>
              {hbDisplay.showProvenanceBadge && heartRateBpm != null && (
                <span
                  className="provenance-badge"
                  style={{
                    fontSize: '10px',
                    fontWeight: 700,
                    textTransform: 'uppercase',
                    whiteSpace: 'nowrap',
                    padding: '2px 6px',
                    borderRadius: '4px',
                    background:
                      hbDisplay.mode === 'historical' || hbDisplay.mode === 'stale'
                        ? '#f1f5f9'
                        : isSimulated
                        ? '#fef3c7'
                        : isHardware
                        ? '#dcfce7'
                        : '#f1f5f9',
                    color:
                      hbDisplay.mode === 'historical' || hbDisplay.mode === 'stale'
                        ? '#475569'
                        : isSimulated
                        ? '#b45309'
                        : isHardware
                        ? '#15803d'
                        : '#64748b',
                    border: `1px solid ${
                      hbDisplay.mode === 'historical' || hbDisplay.mode === 'stale'
                        ? '#cbd5e1'
                        : isSimulated
                        ? '#fde68a'
                        : isHardware
                        ? '#bbf7d0'
                        : '#cbd5e1'
                    }`,
                  }}
                >
                  {hbDisplay.mode === 'historical'
                    ? `Last Recorded · ${isSimulated ? 'Simulated' : isHardware ? 'Hardware' : 'Unverified'}`
                    : hbDisplay.mode === 'stale'
                    ? `Stale · ${isSimulated ? 'Simulated' : isHardware ? 'Hardware' : 'Unverified'}`
                    : isSimulated
                    ? 'Simulated'
                    : isHardware
                    ? 'Hardware'
                    : 'Unverified'}
                </span>
              )}
            </div>
            <span className="metric-value">{hrValueDisplay}</span>
            <span className="metric-hint">{hrHintDisplay}</span>
          </div>
        </div>
      </div>

      {/* Main Grid: Map (Left) and Caregiver Insights & Alerts (Right) */}
      <div className="caregiver-grid">
        <div className="caregiver-map-col">
          <MapPanel
            currentLocation={currentLocation}
            locationHistory={locationHistory}
            trailMetadata={trailMetadata}
            currentRiskTier={riskTier}
            currentRiskScore={effectiveRisk?.risk_score}
            userId={userId}
            isCaregiverMode={true}
            isLive={isLiveTelemetryFresh}
            isTelemetryStale={isTelemetryStale}
            hasHistoricalOnly={hasHistoricalOnly}
            isConnecting={isRiskConnecting}
            isOffline={isRiskOffline}
            telemetryTimestamp={telemetryTimestamp}
            telemetryAge={telemetryAge}
            actionTrigger={mapActionTrigger}
            activeCompanion={activeCompanion}
            configuredSafeZone={activeCompanion?.safe_zone}
            patientSafeZones={safeZones}
            patientStatus={patientStatus}
            gpsAccuracy={gpsAccuracy}
            isSignalDegraded={isSignalDegraded}
            geofenceStatus={geofenceStatus}
            zonePickerMode={zonePickerMode}
            zoneDraft={zoneDraft}
            isEditingZone={isEditingSafeZone}
            onMapPickLocation={(coords) => setPickedLocation({ coords, key: Date.now() })}
            liveGroupSnapshot={liveGroupSnapshot}
            onExitLiveGroup={() => {
              setActiveLiveGroup(null)
              setLiveGroupSnapshot(null)
            }}
          />
        </div>

        <div className="caregiver-side-col">
          {/* Trusted Companion Mode */}
          <TrustedCompanionPanel
            userId={userId}
            currentLocation={currentLocation}
            onCompanionStateChange={setActiveCompanion}
            patientConsent={patientConsent}
            onOpenConsentModal={canManageConsent ? () => setShowConsentModal(true) : null}
            devSimulationEnabled={devSimulationEnabled}
            canManageCompanion={caregiverAccessLevel !== 'secondary_caregiver'}
          />

          {/* Saved Places & Safe Zones Management (Batch A1) */}
          <SavedPlacesPanel
            userId={userId}
            safeZones={safeZones}
            refreshSafeZones={refreshSafeZones}
            currentLocation={currentLocation}
            patientConsent={patientConsent}
            onOpenConsentModal={canManageConsent ? () => setShowConsentModal(true) : null}
            canManageSafety={canManageSafety}
            hasMountedMap={Boolean(canManageSafety || currentLocation?.lat != null || locationHistory.length > 0 || safeZones.some((z) => z.is_enabled !== false))}
            zonePickerMode={zonePickerMode}
            setZonePickerMode={setZonePickerMode}
            onDraftChange={setZoneDraft}
            onFormOpenChange={setIsEditingSafeZone}
            pickedLocation={pickedLocation}
            onClearPickedLocation={() => setPickedLocation(null)}
            onFocusZone={(coords) => setMapActionTrigger({ type: 'focusZone', coords, key: Date.now() })}
          />

          {/* Daily Care Observations (Phase 3) */}
          <DailyCareLogPanel
            userId={userId}
            userRole={userRole}
          />

          {/* Daily Movement Summary (Batch A2) */}
          <DailySummaryPanel
            userId={userId}
            patientConsent={patientConsent}
          />

          {/* Patient-Side Foreground Browser GPS Sender (when signed in as patient) */}
          {userRole === 'patient' && (
            <PatientLocationSenderPanel
              userId={userId}
              patientConsent={patientConsent}
            />
          )}

          {/* Patient Tracking Devices (Phase 1) */}
          <DeviceManagementPanel
            userId={userId}
            devices={patientDevices}
            loading={devicesLoading}
            canManageSafety={canManageSafety}
            onRefreshDevices={fetchPatientDevices}
          />

          {/* Patient Info & Care Plan (Phase 1) */}
          <PatientCareProfilePanel
            userId={userId}
            userRole={userRole}
            canManageSafety={canManageSafety}
            onProfileLoaded={setCareProfile}
          />

          {/* Medication Management (Phase 2) */}
          <MedicationCarePanel
            userId={userId}
            userRole={userRole}
            canManageSafety={canManageSafety}
          />

          {/* Discharge Readiness & Care Tasks (Phase 2) */}
          <DischargeTasksPanel
            userId={userId}
            userRole={userRole}
            canManageSafety={canManageSafety}
          />

          {/* Care Team Roles & Persistent Multi-Member Groups (Batch A3) */}
          <CaregiverTeamGroupsPanel
            userId={userId}
            userRole={userRole}
            caregiverAccessLevel={caregiverAccessLevel}
            canManageSafety={canManageSafety}
            patientConsent={patientConsent}
            activeCompanion={activeCompanion}
            activeLiveGroupId={activeLiveGroup?.group_id || null}
            liveGroupSnapshot={liveGroupSnapshot}
            onSelectLiveGroup={(grp) => {
              if (!grp) {
                setActiveLiveGroup(null)
                setLiveGroupSnapshot(null)
              } else {
                setActiveLiveGroup(grp)
              }
            }}
          />

          {/* Patient-Side Family Invitations & Acceptance */}
          {userRole === 'patient' && (
            <PatientFamilyInvitesPanel
              patientConsent={patientConsent}
              pendingInviteToken={pendingFamilyInviteToken}
              onClearPendingInviteToken={onClearPendingFamilyInviteToken}
            />
          )}

          {/* Card 1: Plain-Language Movement Observations (Requirement 1) */}
          <div className="panel caregiver-insights-card">
            <div className="panel-header">
              <h2 className="panel-title">Movement Observations</h2>
              <span className="badge-count">
                {isRiskOffline
                  ? 'Stream Offline'
                  : isRiskConnecting
                  ? 'Connecting...'
                  : isAwaitingTelemetry
                  ? 'Awaiting Fix'
                  : isTelemetryStale
                  ? `Stale (${telemetryAge || 'delayed'})`
                  : topFeatures.length > 0
                  ? `${topFeatures.length} factors`
                  : 'Live Insights'}
              </span>
            </div>
            <div className="caregiver-insights-body">
              {topFeatures.length === 0 ? (
                <div className={`caregiver-quiet-observations ${isRiskOffline ? 'quiet-offline' : ''}`}>
                  <div className="quiet-icon-circle">{isRiskOffline ? '⚪' : isRiskConnecting ? '🔄' : isAwaitingTelemetry ? '📡' : '✓'}</div>
                  <div className="quiet-content">
                    <h4 className="quiet-title">
                      {isRiskOffline
                        ? 'Telemetry Stream Offline'
                        : isRiskConnecting
                        ? 'Connecting to Movement Stream'
                        : isAwaitingTelemetry
                        ? 'Awaiting Movement Telemetry'
                        : isTelemetryStale
                        ? 'No Anomalous Dynamics Flagged (Stale)'
                        : 'No Anomalous Dynamics Flagged'}
                    </h4>
                    <p className="quiet-desc">
                      {isRiskOffline
                        ? 'Live movement factors cannot be evaluated while the telemetry stream is disconnected.'
                        : isRiskConnecting
                        ? 'Establishing connection to telemetry stream...'
                        : isAwaitingTelemetry
                        ? 'Connected to stream. Waiting for device sensor fix to evaluate movement dynamics.'
                        : isTelemetryStale
                        ? `Last observation window (${telemetryAge || 'delayed'}) reported no unusual movement. Telemetry is currently delayed.`
                        : 'No unusual acceleration, directional jitter, or pacing patterns flagged in the latest observation window.'}
                    </p>
                  </div>
                </div>
              ) : (
                <div className="caregiver-insights-list">
                  {topFeatures.map((feat, idx) => {
                    const isExpanded = expandedFeatureIndices.has(idx)
                    const isElevated = feat.shap_value != null ? feat.shap_value > 0 : true
                    const featKey = (feat.feature || feat.feature_name || '').toLowerCase()
                    let factorCategory = 'Movement Dynamic'
                    let factorIcon = '📍'
                    if (featKey.includes('speed')) {
                      factorCategory = 'Velocity Analysis'
                      factorIcon = '⚡'
                    } else if (featKey.includes('accel')) {
                      factorCategory = 'Acceleration Pattern'
                      factorIcon = '📈'
                    } else if (featKey.includes('heading') || featKey.includes('turn') || featKey.includes('tortuosity')) {
                      factorCategory = 'Direction & Heading'
                      factorIcon = '🧭'
                    } else if (featKey.includes('displacement') || featKey.includes('anchor')) {
                      factorCategory = 'Location Displacement'
                      factorIcon = '📍'
                    }

                    return (
                      <div
                        key={idx}
                        className={`caregiver-insight-card ${isExpanded ? 'insight-expanded' : ''}`}
                      >
                        <div
                          className="insight-summary-row"
                          role="button"
                          tabIndex={0}
                          aria-expanded={isExpanded}
                          aria-controls={`feature-detail-${idx}`}
                          onClick={() => toggleFeatureExpand(idx)}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault()
                              toggleFeatureExpand(idx)
                            }
                          }}
                        >
                          <div className="insight-icon-disc">{factorIcon}</div>
                          <div className="insight-title-group">
                            <span className="insight-category-tag">{factorCategory}</span>
                            <span className="insight-text">{feat.human_readable}</span>
                          </div>
                          <span className={`insight-weight-pill ${isElevated ? 'pill-elevated' : 'pill-calm'}`}>
                            {isElevated ? 'Elevated' : 'Steady'}
                          </span>
                          <span className="insight-expand-icon" aria-hidden="true">
                            {isExpanded ? '▲' : '▼'}
                          </span>
                        </div>

                        {isExpanded && (
                          <div id={`feature-detail-${idx}`} className="insight-expanded-body">
                            <div className="insight-detail-row">
                              <span className="insight-detail-label">Factor Focus:</span>
                              <span className="insight-detail-val">{factorCategory}</span>
                            </div>
                            <div className="insight-detail-row">
                              <span className="insight-detail-label">Model Evaluation:</span>
                              <span className={`insight-detail-val ${isElevated ? 'val-elevated' : 'val-calm'}`}>
                                {isElevated ? 'Contributed towards elevated movement alert' : 'Contributed towards stability/calm'}
                              </span>
                            </div>
                            {effectiveRisk?.sensor_metrics?.speed_mps != null && (
                              <div className="insight-detail-row">
                                <span className="insight-detail-label">Current Telemetry Speed:</span>
                                <span className="insight-detail-val">
                                  {effectiveRisk.sensor_metrics.speed_mps.toFixed(1)} m/s ({(effectiveRisk.sensor_metrics.speed_mps * 3.6).toFixed(1)} km/h)
                                </span>
                              </div>
                            )}
                            {effectiveRisk?.timestamp && (
                              <div className="insight-detail-row">
                                <span className="insight-detail-label">Observation Window:</span>
                                <span className="insight-detail-val">
                                  Evaluated at {new Date(effectiveRisk.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
                                </span>
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    )
                  })}
                </div>
              )}

              <div className="caregiver-status-footnote">
                {isRiskOffline && '• Telemetry stream disconnected. Safety cannot be verified.'}
                {isRiskConnecting && '• Connecting to telemetry stream...'}
                {isAwaitingTelemetry && '• Awaiting initial device fix. Safety cannot be verified.'}
                {isTelemetryStale && `• Telemetry is delayed (${telemetryAge || 'stale'}). Live safety cannot be inferred.`}
                {!isRiskOffline && !isRiskConnecting && !isAwaitingTelemetry && !isTelemetryStale && isQuiescent && '• Stationary or low-activity window.'}
                {!isRiskOffline && !isRiskConnecting && !isAwaitingTelemetry && !isTelemetryStale && isNormalTransit && '• Active movement at a steady pace.'}
                {!isRiskOffline && !isRiskConnecting && !isAwaitingTelemetry && !isTelemetryStale && isSuspicious && '• Pacing, erratic turning, or elevated velocity variance.'}
                {!isRiskOffline && !isRiskConnecting && !isAwaitingTelemetry && !isTelemetryStale && isCritical && '• Sustained high velocity or rapid displacement.'}
              </div>
            </div>
          </div>

          {/* Card 2: Alerts & Safe Route Recalibration (Requirement 2) */}
          <div id="caregiver-alerts-section" className="panel caregiver-alerts-card">
            <div className="panel-header">
              <div className="alert-header-title-row">
                <h2 className="panel-title">Active Safety Alerts</h2>
                <span className="badge-count">
                  {isAlertOffline
                    ? alertMessages.length === 0
                      ? 'Monitoring Inactive · Connect to Sync Alerts'
                      : `${activeAlertCount} active · ${dismissedCount} dismissed (Stream Offline)`
                    : isAlertConnecting || alertsLoading
                    ? 'Syncing alerts...'
                    : alertsError && alertMessages.length === 0
                    ? 'Alerts unavailable'
                    : activeAlertCount === 0
                    ? dismissedCount > 0
                      ? `0 active (${dismissedCount} dismissed)`
                      : '0 active alerts'
                    : `${activeAlertCount} active alert${activeAlertCount === 1 ? '' : 's'}${dismissedCount > 0 ? ` (${dismissedCount} dismissed)` : ''}`}
                </span>
              </div>
              <div className="alert-header-actions-row">
                <div className="alert-filter-tabs" role="tablist" aria-label="Filter alerts by status">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={alertFilter === 'all'}
                    className={`alert-filter-tab ${alertFilter === 'all' ? 'active' : ''}`}
                    onClick={() => setAlertFilter('all')}
                  >
                    All ({alertMessages.length})
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={alertFilter === 'active'}
                    className={`alert-filter-tab ${alertFilter === 'active' ? 'active' : ''}`}
                    onClick={() => setAlertFilter('active')}
                  >
                    Active ({activeAlertCount})
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={alertFilter === 'history'}
                    className={`alert-filter-tab ${alertFilter === 'history' ? 'active' : ''}`}
                    onClick={() => setAlertFilter('history')}
                  >
                    History ({historyAlertCount})
                  </button>
                </div>
                {canTriggerSos && (userId || '').trim() && (
                  <button
                    type="button"
                    className="btn-sos-trigger"
                    disabled={sosSubmitting || patientConsent?.isConsented === false}
                    onClick={handleTriggerSos}
                    title={
                      patientConsent?.isConsented === false
                        ? 'Consent required before triggering SOS'
                        : 'Trigger immediate Tier-3 SOS emergency alert'
                    }
                  >
                    {sosSubmitting ? 'Sending SOS...' : '🆘 Trigger SOS'}
                  </button>
                )}
              </div>
            </div>

            {sosFeedback && (
              <div
                className={sosFeedback.type === 'error' ? 'alert-error-banner' : 'alert-confirmed-badge'}
                role="status"
                style={{ marginBottom: '12px' }}
              >
                {sosFeedback.message}
              </div>
            )}

            {activeAlerts.length > 0 &&
              careProfile &&
              (careProfile.emergency_contacts?.length > 0 ||
                careProfile.calming_strategies?.length > 0) && (
                <div
                  className="care-alert-responder-strip"
                  style={{
                    padding: '8px 12px',
                    borderRadius: '8px',
                    background: '#fff7ed',
                    border: '1px solid #fed7aa',
                    marginBottom: '12px',
                    fontSize: '12px',
                  }}
                >
                  {careProfile.emergency_contacts?.length > 0 && (
                    <div>
                      <strong>Emergency Contacts:</strong>{' '}
                      {careProfile.emergency_contacts
                        .map((c) => `${c.name} (${c.relationship}): ${c.phone}`)
                        .join(' · ')}
                    </div>
                  )}
                  {careProfile.calming_strategies?.length > 0 && (
                    <div style={{ marginTop: '2px' }}>
                      <strong>Calming Guidance:</strong> {careProfile.calming_strategies.join(', ')}
                    </div>
                  )}
                </div>
              )}

            {/* Safe Route Recalibration Banner */}
            {recalibrationPrompt && (
              <div className="caregiver-recalibration-card" role="alert">
                <div className="recal-header">
                  <strong>🗺️ Repeated Zone Confirmations · Recalibration Lockout</strong>
                </div>
                <p className="recal-body">
                  {recalibrationPrompt.message ||
                    'Frequent dismissals detected in this zone. Quick dismissal is locked to prevent masking risks. Would you like to update the monitored profile baseline for this zone to adapt to routine travel?'}
                </p>
                <div className="recal-caveat">
                  <em>Note: Updating the profile baseline adjusts alert sensitivity thresholds; it does not verify or guarantee that any route is safe.</em>
                </div>
                <div className="recal-actions">
                  <button
                    type="button"
                    className="recal-btn-primary"
                    onClick={() => handleRecalibrationAnswer('Update Baseline')}
                  >
                    ✓ Update Profile Baseline
                  </button>
                  <button
                    type="button"
                    className="recal-btn-secondary"
                    onClick={() => handleRecalibrationAnswer('Keep Standard')}
                  >
                    Keep Standard Sensitivity
                  </button>
                </div>
              </div>
            )}

            {alertMessages.length === 0 ? (
              <div className={`caregiver-all-clear-card ${emptyAlertCardClass}`}>
                <div className={`all-clear-badge-disc ${emptyAlertDiscClass}`}>{emptyAlertIcon}</div>
                <div className="all-clear-content">
                  <h3 className="all-clear-title">{emptyAlertTitle}</h3>
                  <p className="all-clear-desc">
                    {emptyAlertDesc}
                  </p>
                  <div className="all-clear-meta">
                    <span className="all-clear-pill">{emptyAlertPillText}</span>
                    <span className="all-clear-zone">{emptyAlertZoneText}</span>
                  </div>
                </div>
              </div>
            ) : (
              <div className="caregiver-alerts-list">
                {(() => {
                  const orderedAlerts = [...pendingAlerts, ...alertMessages.filter((a) => a.status !== 'PENDING')]
                  const priorityRank = {
                    ESCALATED: 0,
                    PENDING: 1,
                    ACKNOWLEDGED: 2,
                    DISMISSED_SAFE: 3,
                    AUTO_RESOLVED: 4,
                  }
                  const prioritizedAlerts = [...orderedAlerts].sort(
                    (a, b) => (priorityRank[a.status] ?? 5) - (priorityRank[b.status] ?? 5)
                  )
                  const displayedAlerts =
                    alertFilter === 'active'
                      ? prioritizedAlerts.filter((a) => a.status === 'PENDING' || a.status === 'ACKNOWLEDGED' || a.status === 'ESCALATED')
                      : alertFilter === 'history'
                      ? prioritizedAlerts.filter((a) => a.status === 'DISMISSED_SAFE' || a.status === 'AUTO_RESOLVED')
                      : prioritizedAlerts
                  if (displayedAlerts.length === 0) {
                    return (
                      <div className="empty-state">
                        No {alertFilter === 'active' ? 'active' : 'historical'} alerts recorded for this filter.
                      </div>
                    )
                  }
                  return displayedAlerts.map((alert) => {
                  const alertId = alert.alert_id
                  const isDismissing = dismissingIds.has(alertId)
                  const isAcknowledging = acknowledgingIds.has(alertId)
                  const isEscalating = escalatingIds.has(alertId)
                  const isBusy = isDismissing || isAcknowledging || isEscalating
                  const isRecalibrating = recalibrationPrompt?.alertId === alertId
                  const errorMsg = dismissErrors[alertId]
                  const isPending = alert.status === 'PENDING'
                  const isAcknowledged = alert.status === 'ACKNOWLEDGED'
                  const isEscalated = alert.status === 'ESCALATED'
                  const isActionable = isPending || isAcknowledged || isEscalated
                  const isDismissed = alert.status === 'DISMISSED_SAFE'
                  const isAutoResolved = alert.status === 'AUTO_RESOLVED'
                  const isExpanded = expandedAlertIds.has(alertId)
                  const dismissalCount =
                    alert.dismissal_count_in_window ??
                    alert.dismissal?.dismissal_count_in_window
                  const sensitivityMultiplier =
                    alert.sensitivity_multiplier ??
                    (dismissalCount != null
                      ? 1.0 - Math.min(0.30, 0.10 * dismissalCount)
                      : null)
                  const matchedZone =
                    alert.zone_id && alert.zone_id.startsWith('zone_')
                      ? safeZones.find((z) => z.zone_id === alert.zone_id)
                      : null
                  const alertTitle =
                    alert.title
                      ? alert.title
                      : alert.zone_id === 'sos_emergency'
                      ? '🆘 Emergency SOS Triggered'
                      : alert.zone_id && alert.zone_id.startsWith('zone_')
                      ? `${matchedZone ? getSafeZoneCategoryMeta(matchedZone.category).icon : '🛡️'} Safe Zone Departure (${matchedZone?.name || 'Safe Zone'})`
                      : alert.zone_id === 'telemetry_silence'
                      ? '📡 Telemetry Signal Lost (Monitoring Interrupted)'
                      : alert.zone_id === 'gps_degradation'
                      ? '🛰️ Prolonged GPS Signal Loss / Blind Spot'
                      : alert.zone_id === 'group_separation'
                      ? '👥 Group Separation Alert'
                      : alert.zone_id === 'loop_detection'
                      ? '🔄 Repetitive Looping Outlier'
                      : alert.zone_id === 'behavioral_escalation'
                      ? '⚠️ Behavioral Trajectory Escalation'
                      : alert.alert_tier === 3
                      ? '🚨 High-Risk Movement Alert'
                      : '⚠️ Unusual Movement Alert'

                  return (
                    <div
                      key={alertId}
                      className={`caregiver-alert-card ${
                        alert.alert_tier === 3 ? 'alert-tier-3' : 'alert-tier-2'
                      } ${!isActionable ? 'alert-card-resolved' : ''} ${isExpanded ? 'alert-card-expanded' : ''}`}
                    >
                      {/* Top Bar: Severity Badge, Status Pill, Relative Time */}
                      <div className="alert-card-header">
                        <div className="alert-badge-group">
                          <span
                            className={`alert-severity-badge ${
                              alert.alert_tier === 3 ? 'severity-critical' : 'severity-warning'
                            }`}
                          >
                            {alert.alert_tier === 3
                              ? '🚨 Urgent Priority (Tier 3)'
                              : '⚠️ Cautionary (Tier 2)'}
                          </span>
                          <span
                            className={`alert-status-pill ${
                              isDismissed
                                ? 'pill-dismissed'
                                : isEscalated
                                ? 'pill-escalated'
                                : isAcknowledged
                                ? 'pill-acknowledged'
                                : isPending
                                ? 'pill-pending'
                                : 'pill-other'
                            }`}
                          >
                            {isDismissed
                              ? '✓ Dismissed Safe'
                              : isAutoResolved
                              ? '✓ Auto-Resolved'
                              : isEscalated
                              ? '🚨 Escalated to Secondary'
                              : isAcknowledged
                              ? '👁️ Acknowledged'
                              : isPending
                              ? '● Action Recommended'
                              : alert.status}
                          </span>
                        </div>
                        <span
                          className="alert-time-stamp"
                          title={alert.timestamp ? new Date(alert.timestamp).toLocaleString() : ''}
                        >
                          {alert.timestamp ? getRelativeTime(alert.timestamp, now) : 'Recently'}
                        </span>
                      </div>

                      <h4 className="caregiver-alert-title">{alertTitle}</h4>

                      {/* Primary Description */}
                      <p className="alert-message-text">
                        {(() => {
                          if (alert.zone_id === 'sos_emergency') {
                            return 'Manual or device SOS emergency alert activated. Immediate direct contact with the monitored person is recommended.'
                          }
                          if (alert.zone_id && alert.zone_id.startsWith('zone_')) {
                            const zoneLabel = matchedZone?.name || 'designated safe zone'
                            return `${matchedZone?.name ? `${matchedZone.name} geofence exit confirmed.` : 'Safe-zone exit confirmed.'} Monitored person departed ${zoneLabel}. Prompt check recommended.`
                          }
                          if (alert.zone_id === 'gps_degradation') {
                            return 'Prolonged GPS signal degradation or untracked PDR displacement detected. Location and safe-zone status cannot be verified reliably.'
                          }
                          if (alert.zone_id === 'telemetry_silence') {
                            return 'No live telemetry packets have been received within the freshness window. Monitoring continuity is interrupted and patient safety cannot be verified.'
                          }
                          if (alert.zone_id === 'group_separation') {
                            return 'Companion / group separation detected outside the 50m proximity threshold while monitoring.'
                          }
                          if (alert.zone_id === 'behavioral_escalation') {
                            return 'Sustained anomalous pacing pattern detected outside safe area. Caregiver verification recommended.'
                          }
                          if (alert.zone_id === 'loop_detection') {
                            return 'Repetitive trajectory looping detected outside designated safe area. Check status.'
                          }
                          return alert.alert_tier === 3
                            ? 'High-risk movement pattern or rapid displacement detected. Prompt check recommended.'
                            : 'Unusual movement pattern, pacing, or elevated velocity variance detected.'
                        })()}
                      </p>

                      {isEscalated && Array.isArray(alert.escalated_to) && alert.escalated_to.length > 0 && (
                        <div className="alert-action-prompt">
                          <span className="prompt-icon">📣</span>
                          <span>
                            Escalated to secondary caregivers:{' '}
                            <strong>
                              {alert.escalated_to
                                .map((t) => t.display_name || t.caregiver_id)
                                .join(', ')}
                            </strong>
                          </span>
                        </div>
                      )}

                      {/* Recommended Action Prompt */}
                      {isPending && (
                        <div className="alert-action-prompt">
                          <span className="prompt-icon">💡</span>
                          <span>
                            Recommended Action: Check on <strong>{personLabel}</strong> directly to confirm their safety.
                          </span>
                        </div>
                      )}

                      {/* Expand/Collapse Context Toggle */}
                      <div className="alert-expand-bar">
                        <button
                          type="button"
                          className="alert-expand-btn"
                          onClick={() => toggleAlertExpand(alertId)}
                          aria-expanded={isExpanded}
                          aria-controls={`alert-details-${alertId}`}
                        >
                          <span>{isExpanded ? 'Hide Technical Context' : 'View Event Context & Safeguards'}</span>
                          <span className="alert-expand-icon" aria-hidden="true">
                            {isExpanded ? '▲' : '▼'}
                          </span>
                        </button>
                      </div>

                      {/* Expandable Technical Context Panel */}
                      {isExpanded && (
                        <div id={`alert-details-${alertId}`} className="alert-details-panel">
                          <div className="alert-detail-grid">
                            <div className="detail-field">
                              <span className="field-label">Alert Reference:</span>
                              <span className="field-value mono">{alertId}</span>
                            </div>
                            {alert.timestamp && (
                              <div className="detail-field">
                                <span className="field-label">Recorded At:</span>
                                <span className="field-value">
                                  {new Date(alert.timestamp).toLocaleTimeString([], {
                                    hour: '2-digit',
                                    minute: '2-digit',
                                    second: '2-digit',
                                  })}
                                </span>
                              </div>
                            )}
                            {alert.grid_cell_id && (
                              <div className="detail-field">
                                <span className="field-label">Monitored Zone:</span>
                                <span className="field-value mono">{alert.grid_cell_id}</span>
                              </div>
                            )}
                            {alert.acknowledged_at && (
                              <div className="detail-field">
                                <span className="field-label">Acknowledged:</span>
                                <span className="field-value">
                                  {getRelativeTime(alert.acknowledged_at, now)}
                                  {alert.acknowledged_by ? ` (${alert.acknowledged_by})` : ''}
                                </span>
                              </div>
                            )}
                            {alert.escalated_at && (
                              <div className="detail-field">
                                <span className="field-label">Escalated:</span>
                                <span className="field-value">
                                  {getRelativeTime(alert.escalated_at, now)}
                                  {alert.escalated_by ? ` (${alert.escalated_by})` : ''}
                                </span>
                              </div>
                            )}
                            {sensitivityMultiplier != null && (
                              <div className="detail-field">
                                <span className="field-label">Zone Sensitivity:</span>
                                <span className="field-value">
                                  {(sensitivityMultiplier * 100).toFixed(0)}%
                                  {sensitivityMultiplier < 1
                                    ? ` (${(100 - sensitivityMultiplier * 100).toFixed(0)}% suppression applied)`
                                    : ' (Standard)'}
                                </span>
                              </div>
                            )}
                            {dismissalCount != null && (
                              <div className="detail-field">
                                <span className="field-label">Window Confirmations:</span>
                                <span className="field-value">
                                  {dismissalCount} / 3 before safe-route update
                                </span>
                              </div>
                            )}
                          </div>
                        </div>
                      )}

                      {/* Error Banner on Failure */}
                      {errorMsg && (
                        <div className="alert-error-banner" role="alert">
                          <span className="error-icon">⚠️</span>
                          <span>{errorMsg}</span>
                        </div>
                      )}

                      {/* Action Footer */}
                      <div className="alert-footer-actions">
                        {isActionable && canDismissAlerts ? (
                          <div className="alert-action-buttons-group">
                            {isPending && (
                              <button
                                type="button"
                                className="btn btn-secondary alert-secondary-btn"
                                disabled={isBusy}
                                onClick={() => handleAcknowledge(alert)}
                                aria-busy={isAcknowledging}
                              >
                                {isAcknowledging ? 'Acknowledging...' : '👁️ Acknowledge'}
                              </button>
                            )}
                            {(isPending || isAcknowledged) && canEscalateAlerts && (
                              <button
                                type="button"
                                className="btn alert-escalate-btn"
                                disabled={isBusy}
                                onClick={() => handleEscalate(alert)}
                                aria-busy={isEscalating}
                              >
                                {isEscalating ? 'Escalating...' : '🚨 Escalate to Secondary'}
                              </button>
                            )}
                            {(isPending || isAcknowledged || isEscalated) && (
                              <button
                                type="button"
                                className="btn btn-secondary alert-secondary-btn"
                                disabled={isBusy}
                                onClick={() => handleResolve(alert)}
                              >
                                {resolvingIds.has(alertId) ? 'Resolving...' : '✓ Resolve'}
                              </button>
                            )}
                            <button
                              type="button"
                              className="btn btn-primary alert-confirm-btn"
                              disabled={isBusy || isRecalibrating}
                              onClick={() => handleDismiss(alert)}
                              aria-busy={isDismissing}
                              aria-label="Confirm status and dismiss alert"
                            >
                              {isDismissing ? (
                                <>
                                  <span className="spinner-inline" aria-hidden="true">⏳</span>
                                  <span>Confirming & Dismissing...</span>
                                </>
                              ) : isRecalibrating ? (
                                <>
                                  <span aria-hidden="true">🔒</span>
                                  <span>Baseline Update Required</span>
                                </>
                              ) : (
                                <>
                                  <span aria-hidden="true">✓</span>
                                  <span>Confirm Status & Dismiss</span>
                                </>
                              )}
                            </button>
                          </div>
                        ) : isActionable ? (
                          <div className="alert-confirmed-badge">
                            <span>
                              {isEscalated
                                ? 'Escalated — Caregiver Response Pending'
                                : isAcknowledged
                                ? 'Acknowledged by Caregiver'
                                : 'Pending Caregiver Review'}
                            </span>
                          </div>
                        ) : isDismissed ? (
                          <div className="alert-confirmed-badge">
                            <span aria-hidden="true">✓</span>
                            <span>Dismissed Safe by Caregiver</span>
                          </div>
                        ) : isAutoResolved ? (
                          <div className="alert-confirmed-badge" style={{ color: '#059669' }}>
                            <span aria-hidden="true">✓</span>
                            <span>
                              {alert.zone_id === 'group_separation'
                                ? 'Auto-Resolved (Group Reunited)'
                                : alert.zone_id === 'loop_detection'
                                ? 'Auto-Resolved (Looping Resolved)'
                                : alert.zone_id === 'behavioral_escalation'
                                ? 'Auto-Resolved (Movement Normalized)'
                                : alert.zone_id === 'gps_degradation'
                                ? 'Auto-Resolved (Clear GPS Restored)'
                                : alert.zone_id === 'telemetry_silence'
                                ? 'Auto-Resolved (Live Telemetry Resumed)'
                                : alert.zone_id && alert.zone_id.startsWith('zone_')
                                ? 'Auto-Resolved (Safe Zone Re-entered)'
                                : 'Auto-Resolved'}
                            </span>
                          </div>
                        ) : alert.status === 'RESOLVED' ? (
                          <div className="alert-confirmed-badge" style={{ color: '#059669' }}>
                            <span aria-hidden="true">✓</span>
                            <span>
                              Resolved{alert.resolved_by ? ` by ${alert.resolved_by}` : ''}
                            </span>
                          </div>
                        ) : (
                          <span className="status-label">{alert.status}</span>
                        )}
                      </div>
                    </div>
                  )
                  })
                })()}
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Patient Consent Setup Modal */}
      {showConsentModal && canManageConsent && (
        <PatientConsentModal
          userId={userId}
          onClose={() => setShowConsentModal(false)}
          onConsentRecorded={handleConsentRecorded}
        />
      )}
    </div>
  )
}
