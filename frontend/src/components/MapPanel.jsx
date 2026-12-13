import React, { useState, useEffect, useRef, useMemo } from 'react'
import { resolveLocationReliability } from './mlEvaluationStatus'
import {
  getSafeZoneCategoryMeta,
  getSafeZoneRepresentativeCoord,
} from './caregiver/safeZoneCategories'
import {
  getDraftPreviewCenter,
  isValidCircleSafeZone,
  isValidConfiguredFallbackZone,
  isValidFiniteCoord,
  resolveFirstTimePickerView,
  shouldPauseLiveFollow,
} from './caregiver/safeZoneMapUtils'
import {
  MapContainer,
  TileLayer,
  Marker,
  Polyline,
  Popup,
  CircleMarker,
  Tooltip,
  Circle,
  Polygon,
  useMap,
  useMapEvents,
} from 'react-leaflet'
import L from 'leaflet'

// Color map for risk tiers per spec
const TIER_COLORS = {
  QUIESCENT: '#3b82f6', // Vivid Blue
  NORMAL_TRANSIT: '#10b981', // Emerald Teal
  SUSPICIOUS: '#f59e0b', // Warm Amber
  CRITICAL: '#ef4444', // High-Risk Red
}

const TIER_LABELS = {
  QUIESCENT: 'Stationary / Low Activity',
  NORMAL_TRANSIT: 'Normal Steady Pace',
  SUSPICIOUS: 'Unusual Movement Pattern',
  CRITICAL: 'High Risk / Attention Recommended',
}

// Curated palette for real multi-patient trajectory comparison
const MULTI_PATIENT_PALETTE = [
  { color: '#2563eb', dashArray: null, badge: 'P1' },        // Royal Blue (solid)
  { color: '#059669', dashArray: '6, 6', badge: 'P2' },       // Emerald (dashed)
  { color: '#d97706', dashArray: '3, 6', badge: 'P3' },       // Amber (dotted)
  { color: '#7c3aed', dashArray: '8, 4, 2, 4', badge: 'P4' }, // Purple (dash-dot)
  { color: '#db2777', dashArray: '12, 6', badge: 'P5' },      // Rose (long dash)
  { color: '#0891b2', dashArray: '4, 4', badge: 'P6' },       // Cyan (short dash)
]

// Pure Haversine distance in meters
function haversineMeters(coord1, coord2) {
  if (!coord1 || !coord2) return 0
  const [lat1, lon1] = coord1
  const [lat2, lon2] = coord2
  const R = 6371000
  const dLat = ((lat2 - lat1) * Math.PI) / 180
  const dLon = ((lon2 - lon1) * Math.PI) / 180
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos((lat1 * Math.PI) / 180) *
      Math.cos((lat2 * Math.PI) / 180) *
      Math.sin(dLon / 2) *
      Math.sin(dLon / 2)
  const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a))
  return Math.round(R * c * 10) / 10
}

// Split coordinates into contiguous segments to prevent drawing misleading lines across distant sessions
function splitIntoContinuousSegments(coords, metadata = [], maxGapMeters = 5000, maxGapMinutes = 15) {
  if (!coords || coords.length === 0) return []
  const segments = []
  let currentSeg = [coords[0]]

  for (let i = 1; i < coords.length; i++) {
    const prevCoord = coords[i - 1]
    const currCoord = coords[i]
    const dist = haversineMeters(prevCoord, currCoord)
    let timeDiffMin = 0
    if (metadata[i]?.timestamp && metadata[i - 1]?.timestamp) {
      timeDiffMin = Math.abs(new Date(metadata[i].timestamp) - new Date(metadata[i - 1].timestamp)) / 60000
    }
    // If distance jump > 5km or time gap > 15 min, break into a new segment
    if (dist > maxGapMeters || timeDiffMin > maxGapMinutes) {
      if (currentSeg.length > 0) {
        segments.push(currentSeg)
      }
      currentSeg = [currCoord]
    } else {
      currentSeg.push(currCoord)
    }
  }
  if (currentSeg.length > 0) {
    segments.push(currentSeg)
  }
  return segments
}

// Helpers for truthful presentation
function formatTimestamp(isoString) {
  if (!isoString) return 'Timestamp unavailable'
  try {
    const date = new Date(isoString)
    if (isNaN(date.getTime())) return 'Timestamp unavailable'
    return date.toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    })
  } catch {
    return 'Timestamp unavailable'
  }
}

function formatRelativeTime(isoString, now) {
  if (!isoString) return ''
  try {
    const d = new Date(isoString).getTime()
    if (isNaN(d)) return ''
    const diffSec = Math.floor((now - d) / 1000)
    if (diffSec < 5) return 'just now'
    if (diffSec < 60) return `${diffSec}s ago`
    const diffMin = Math.floor(diffSec / 60)
    if (diffMin < 60) return `${diffMin}m ago`
    const diffHr = Math.floor(diffMin / 60)
    return `${diffHr}h ago`
  } catch {
    return ''
  }
}

function formatSpeed(speedMps) {
  if (speedMps == null || isNaN(speedMps)) return 'Speed not recorded'
  const mps = Number(speedMps)
  const kmh = mps * 3.6
  return `${mps.toFixed(1)} m/s (${kmh.toFixed(1)} km/h)`
}

// Custom DivIcon creator for monitored patient
function createRiskMarkerIcon(riskTier, isCaregiverMode = false) {
  let color = TIER_COLORS[riskTier] || '#6366f1'
  if (isCaregiverMode) {
    if (riskTier === 'QUIESCENT') color = '#3b82f6'
    else if (riskTier === 'NORMAL_TRANSIT') color = '#244a38'
    else if (riskTier === 'SUSPICIOUS') color = '#d97736'
    else if (riskTier === 'CRITICAL') color = '#ba1a1a'
  }
  const html = `
    <div class="custom-live-marker-wrapper">
      <div class="custom-live-marker-halo" style="background-color: ${color};"></div>
      <div class="custom-live-marker-pin" style="background-color: ${color};">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
          <circle cx="12" cy="7" r="4" fill="#ffffff" />
          <path d="M5.5 21v-2a6.5 6.5 0 0 1 13 0v2" />
        </svg>
      </div>
      <div class="custom-live-marker-tip" style="border-top-color: ${color};"></div>
    </div>
  `
  return L.divIcon({
    className: 'custom-risk-marker',
    html,
    iconSize: [36, 46],
    iconAnchor: [18, 44],
    popupAnchor: [0, -44],
  })
}

function escapeHtml(raw) {
  return String(raw ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')
}

// Custom DivIcon for real Multi-Patient Tracking (clearly tied to real Patient ID)
function createMultiPatientMarkerIcon(patientId, color, badge, pointCount) {
  const safePatientId = escapeHtml(patientId)
  const safeBadge = escapeHtml(badge)
  const safeColor = escapeHtml(color)
  const html = `
    <div class="custom-live-marker-wrapper multi-patient-marker-wrapper">
      <div class="custom-live-marker-halo" style="background-color: ${safeColor}; color: ${safeColor};"></div>
      <div class="custom-live-marker-pin" style="background-color: ${safeColor}; color: #ffffff; font-weight: 800; font-size: 11px;">
        ${safeBadge}
      </div>
      <div class="custom-live-marker-tip" style="border-top-color: ${safeColor};"></div>
      <div class="multi-patient-pill-tag" style="background-color: ${safeColor};">${safePatientId}</div>
    </div>
  `
  return L.divIcon({
    className: 'custom-risk-marker custom-multi-patient-marker',
    html,
    iconSize: [44, 56],
    iconAnchor: [22, 54],
    popupAnchor: [0, -44],
  })
}

// Custom DivIcon for Trusted Companion / Family Member
function createCompanionMarkerIcon(isStale = false, relationship = 'trusted_companion') {
  const isFamily = relationship === 'family'
  const color = isStale ? '#94a3b8' : (isFamily ? '#2563eb' : '#8b5cf6')
  const icon = isFamily ? '👤' : '🤝'
  const tag = isStale ? 'STALE' : (isFamily ? 'FAMILY' : 'COMPANION')
  const html = `
    <div class="custom-live-marker-wrapper companion-marker-wrapper">
      <div class="custom-live-marker-halo" style="background-color: ${color}; color: ${color};"></div>
      <div class="custom-live-marker-pin" style="background-color: ${color}; color: #ffffff; font-weight: 800; font-size: 14px;">
        ${icon}
      </div>
      <div class="custom-live-marker-tip" style="border-top-color: ${color};"></div>
      <div class="companion-pill-tag" style="background-color: ${color};">${tag}</div>
    </div>
  `
  return L.divIcon({
    className: 'custom-companion-marker',
    html,
    iconSize: [38, 48],
    iconAnchor: [19, 46],
    popupAnchor: [0, -44],
  })
}

// Compact category marker for Saved Places / Safe Zones
function createSavedPlaceMarkerIcon(zone) {
  const meta = getSafeZoneCategoryMeta(zone?.category)
  const safeColor = escapeHtml(meta.color)
  const safeIcon = escapeHtml(meta.icon)
  const safeName = escapeHtml(zone?.name || meta.label)
  const html = `
    <div class="saved-place-map-pin" style="border-color: ${safeColor}; color: ${safeColor};">
      <span class="saved-place-map-icon">${safeIcon}</span>
      <span class="saved-place-map-label">${safeName}</span>
    </div>
  `
  return L.divIcon({
    className: 'custom-saved-place-marker',
    html,
    iconSize: [120, 26],
    iconAnchor: [60, 13],
  })
}

// Custom DivIcon for Live Care Group member (distinguished by role and separation status)
function createLiveGroupMemberIcon(member) {
  const role = member?.member_role || 'secondary_companion'
  const isStale = member?.location_status === 'STALE'
  const isSeparated = member?.cohesion_status === 'SEPARATED'
  const color = isStale
    ? '#94a3b8'
    : isSeparated
    ? '#d97706'
    : role === 'patient'
    ? '#dc2626'
    : role === 'primary_caregiver'
    ? '#2563eb'
    : '#7c3aed'
  const icon = role === 'patient' ? '🧭' : role === 'primary_caregiver' ? '🛡️' : '🤝'
  const roleTag = isStale
    ? 'STALE'
    : role === 'patient'
    ? 'PATIENT'
    : role === 'primary_caregiver'
    ? 'CAREGIVER'
    : 'COMPANION'
  const safeLabel = escapeHtml(member?.display_label || member?.member_id || 'Member')
  const html = `
    <div class="custom-live-marker-wrapper live-group-marker-wrapper">
      <div class="custom-live-marker-halo" style="background-color: ${color}; color: ${color};"></div>
      <div class="custom-live-marker-pin" style="background-color: ${color}; color: #ffffff; font-weight: 800; font-size: 13px;">
        ${icon}
      </div>
      <div class="custom-live-marker-tip" style="border-top-color: ${color};"></div>
      <div class="companion-pill-tag" style="background-color: ${color};">${roleTag} · ${safeLabel}</div>
    </div>
  `
  return L.divIcon({
    className: 'custom-companion-marker custom-live-group-marker',
    html,
    iconSize: [44, 54],
    iconAnchor: [22, 52],
    popupAnchor: [0, -44],
  })
}

// Map click handler for Safe-Zone center/vertex picking
function MapClickPickerController({ activeMode, onPick }) {
  const map = useMap()
  useEffect(() => {
    const container = map?.getContainer?.()
    if (!container) return
    container.style.cursor = activeMode ? 'crosshair' : ''
    return () => {
      container.style.cursor = ''
    }
  }, [map, activeMode])

  useMapEvents({
    click(e) {
      if (!activeMode || typeof onPick !== 'function' || !e?.latlng) return
      const lat = Number(e.latlng.lat.toFixed(6))
      const lng = Number(e.latlng.lng.toFixed(6))
      onPick([lat, lng])
    },
  })
  return null
}

// Controller component to smoothly fly/pan/fit map when viewTarget changes
function MapViewController({ viewTarget }) {
  const map = useMap()
  useEffect(() => {
    if (!viewTarget) return
    if (viewTarget.mode === 'fitBounds' && viewTarget.bounds) {
      map.fitBounds(viewTarget.bounds, { padding: [40, 40], maxZoom: 17 })
    } else if (viewTarget.coords && viewTarget.coords[0] != null && viewTarget.coords[1] != null) {
      if (viewTarget.mode === 'fly') {
        map.flyTo(viewTarget.coords, 16, { animate: true, duration: 0.8 })
      } else {
        map.panTo(viewTarget.coords, { animate: true, duration: 0.4 })
      }
    }
  }, [map, viewTarget])
  return null
}

// Controller component for following live position when not inspecting historical point or editing safe zones
function MapLiveFollowController({ lat, lng, isPaused }) {
  const map = useMap()
  useEffect(() => {
    if (!isPaused && isValidFiniteCoord(lat, lng)) {
      map.panTo([lat, lng], { animate: true, duration: 0.5 })
    }
  }, [map, lat, lng, isPaused])
  return null
}

// Controller component to fit bounds when in Multi-Patient view
function MapMultiPatientBoundsController({ isMultiPatientView, bounds }) {
  const map = useMap()
  useEffect(() => {
    if (isMultiPatientView && bounds) {
      map.fitBounds(bounds, { padding: [45, 45], maxZoom: 16 })
    }
  }, [map, isMultiPatientView, bounds])
  return null
}

export default function MapPanel({
  currentLocation,
  locationHistory = [],
  trailMetadata = [],
  currentRiskTier,
  currentRiskScore,
  userId,
  isCaregiverMode = false,
  isLive = true,
  isTelemetryStale = false,
  hasHistoricalOnly = false,
  isConnecting = false,
  isOffline = false,
  telemetryTimestamp = null,
  telemetryAge = '',
  actionTrigger = null,
  activeCompanion = null,
  configuredSafeZone = null,
  patientSafeZones = [],
  patientStatus = null,
  gpsAccuracy: gpsAccuracyProp = null,
  isSignalDegraded: isSignalDegradedProp = false,
  geofenceStatus: geofenceStatusProp = null,
  zonePickerMode = null,
  zoneDraft = null,
  isEditingZone = false,
  onMapPickLocation = null,
  liveGroupSnapshot = null,
  onExitLiveGroup = null,
}) {
  const [selectedPointIndex, setSelectedPointIndex] = useState(null)
  const [isFocusedOnZone, setIsFocusedOnZone] = useState(false)
  const [viewTarget, setViewTarget] = useState(null)
  const [now, setNow] = useState(Date.now())
  const timelineRef = useRef(null)
  const wasInteractingWithZoneRef = useRef(false)

  // Distinct Live Persistent Care Group mode (Batch A3 — never conflated with historical multi-patient view)
  const isLiveGroupMode = Boolean(
    liveGroupSnapshot && Array.isArray(liveGroupSnapshot.members)
  )
  const liveGroupCoords = useMemo(() => {
    if (!isLiveGroupMode) return []
    return liveGroupSnapshot.members
      .filter((m) => typeof m.lat === 'number' && !isNaN(m.lat) && typeof m.lng === 'number' && !isNaN(m.lng))
      .map((m) => [m.lat, m.lng])
  }, [isLiveGroupMode, liveGroupSnapshot])
  const liveGroupBounds = useMemo(() => {
    return liveGroupCoords.length > 0 ? L.latLngBounds(liveGroupCoords) : null
  }, [liveGroupCoords])

  // Real Multi-Patient Tracking view state (replaces fake Group Demo)
  const [isMultiPatientView, setIsMultiPatientView] = useState(false)
  const [multiPatientIds, setMultiPatientIds] = useState([])

  // Selected comparison patient IDs (excluding the primary user)
  const comparisonPatientIds = useMemo(() => {
    const primary = (userId || '').trim()
    return multiPatientIds.filter((pid) => pid && pid.trim() && pid.trim() !== primary)
  }, [multiPatientIds, userId])

  const hasComparisonSelection = comparisonPatientIds.length > 0
  const [newPatientInput, setNewPatientInput] = useState('')
  const [multiPatientData, setMultiPatientData] = useState({})
  const [multiPatientLoading, setMultiPatientLoading] = useState(false)

  // When patient selection changes, sync multiPatientIds to include the active userId
  useEffect(() => {
    if (userId && userId.trim()) {
      const cleanId = userId.trim()
      setMultiPatientIds((prev) => (prev.includes(cleanId) ? prev : [cleanId, ...prev]))
    }
  }, [userId])

  // Fetch real records independently for each patient in multiPatientIds
  useEffect(() => {
    if (!isMultiPatientView) return

    let isMounted = true
    const fetchAllMultiPatients = async () => {
      setMultiPatientLoading(true)
      const results = {}

      for (let i = 0; i < multiPatientIds.length; i++) {
        const pid = multiPatientIds[i].trim()
        if (!pid) continue
        const palette = MULTI_PATIENT_PALETTE[i % MULTI_PATIENT_PALETTE.length]

        try {
          const res = await fetch(`/api/risk-history/${encodeURIComponent(pid)}?limit=100`)
          let data = []
          if (res.ok) {
            data = await res.json()
          }

          let exists = data.length > 0
          try {
            const cRes = await fetch(`/api/consent/${encodeURIComponent(pid)}`)
            if (cRes.ok) {
              const cData = await cRes.json()
              if (cData.status !== 'not_found') {
                exists = true
              }
            }
          } catch {
            // ignore consent query error
          }

          const validCoords = []
          const validMeta = []
          const chronological = [...data].sort((a, b) => new Date(a.timestamp) - new Date(b.timestamp))

          for (const entry of chronological) {
            if (entry.location && entry.location.lat != null && entry.location.lng != null) {
              validCoords.push([entry.location.lat, entry.location.lng])
              validMeta.push({
                timestamp: entry.timestamp,
                riskTier: entry.risk_tier,
                riskScore: entry.risk_score,
                speed: entry.sensor_metrics?.speed_mps,
              })
            }
          }

          // Isolate latest contiguous session to prevent cross-continent straight lines
          const sessionCoords = []
          const sessionMeta = []
          if (validCoords.length > 0) {
            const lastIdx = validCoords.length - 1
            let startIdx = lastIdx
            for (let j = lastIdx - 1; j >= 0; j--) {
              const dLat = Math.abs(validCoords[j + 1][0] - validCoords[j][0])
              const dLng = Math.abs(validCoords[j + 1][1] - validCoords[j][1])
              const t1 = new Date(validMeta[j]?.timestamp || 0)
              const t2 = new Date(validMeta[j + 1]?.timestamp || 0)
              const diffMin = Math.abs(t2 - t1) / 60000
              if (dLat > 0.45 || dLng > 0.45 || diffMin > 30) {
                startIdx = j + 1
                break
              }
              startIdx = j
            }
            for (let j = startIdx; j <= lastIdx; j++) {
              sessionCoords.push(validCoords[j])
              sessionMeta.push(validMeta[j])
            }
          }

          results[pid] = {
            id: pid,
            color: palette.color,
            dashArray: palette.dashArray,
            badge: palette.badge,
            records: data,
            coords: sessionCoords,
            trailMetadata: sessionMeta,
            exists,
            hasData: validCoords.length > 0,
          }
        } catch (err) {
          results[pid] = {
            id: pid,
            color: palette.color,
            dashArray: palette.dashArray,
            badge: palette.badge,
            records: [],
            coords: [],
            trailMetadata: [],
            exists: false,
            hasData: false,
            error: err.message,
          }
        }
      }

      if (isMounted) {
        setMultiPatientData(results)
        setMultiPatientLoading(false)
      }
    }

    fetchAllMultiPatients()
    return () => {
      isMounted = false
    }
  }, [isMultiPatientView, multiPatientIds])

  // Derive all valid coordinates across all loaded patients in multi-patient mode
  const allMultiPatientCoords = useMemo(() => {
    if (!isMultiPatientView) return []
    const coords = []
    Object.values(multiPatientData).forEach((p) => {
      if (p.coords && p.coords.length > 0) {
        coords.push(...p.coords)
      }
    })
    return coords
  }, [isMultiPatientView, multiPatientData])

  const multiPatientBounds = useMemo(() => {
    if (allMultiPatientCoords.length > 0) {
      return L.latLngBounds(allMultiPatientCoords)
    }
    return null
  }, [allMultiPatientCoords])

  // Split single-patient location history into continuous segments
  const trajectorySegments = useMemo(
    () => splitIntoContinuousSegments(locationHistory, trailMetadata),
    [locationHistory, trailMetadata]
  )

  // Derive bounding box for active session (not spanning across disparate historical sessions)
  const activeSessionBounds = useMemo(() => {
    if (!locationHistory || locationHistory.length === 0) return null
    const segments = splitIntoContinuousSegments(locationHistory, trailMetadata)
    const latestSegment = segments.length > 0 ? segments[segments.length - 1] : locationHistory
    if (latestSegment.length > 1) {
      return L.latLngBounds(latestSegment)
    }
    return null
  }, [locationHistory, trailMetadata])

  // Active single-patient position
  const activePosition =
    currentLocation && currentLocation.lat != null && currentLocation.lng != null
      ? [currentLocation.lat, currentLocation.lng]
      : locationHistory.length > 0
      ? locationHistory[locationHistory.length - 1]
      : null

  // Identify valid enabled safe zones with usable finite coordinates and positive radius
  const validSafeZones = useMemo(() => {
    if (!Array.isArray(patientSafeZones)) return []
    return patientSafeZones.filter((zone) => {
      if (!zone || zone.is_enabled === false) return false
      if (zone.geometry_type === 'polygon') {
        return (
          Array.isArray(zone.polygon_vertices) &&
          zone.polygon_vertices.length >= 3 &&
          zone.polygon_vertices.every(
            (v) =>
              Array.isArray(v) &&
              v.length >= 2 &&
              typeof v[0] === 'number' &&
              !isNaN(v[0]) &&
              Number.isFinite(v[0]) &&
              v[0] >= -90 &&
              v[0] <= 90 &&
              typeof v[1] === 'number' &&
              !isNaN(v[1]) &&
              Number.isFinite(v[1]) &&
              v[1] >= -180 &&
              v[1] <= 180
          )
        )
      }
      return (
        typeof zone.center_lat === 'number' &&
        !isNaN(zone.center_lat) &&
        Number.isFinite(zone.center_lat) &&
        zone.center_lat >= -90 &&
        zone.center_lat <= 90 &&
        typeof zone.center_lng === 'number' &&
        !isNaN(zone.center_lng) &&
        Number.isFinite(zone.center_lng) &&
        zone.center_lng >= -180 &&
        zone.center_lng <= 180 &&
        typeof zone.radius_m === 'number' &&
        Number.isFinite(zone.radius_m) &&
        zone.radius_m > 0
      )
    })
  }, [patientSafeZones])

  // Determine fallback safe-zone center if any valid enabled safe zone exists
  const safeZoneCenter = useMemo(() => {
    if (validSafeZones.length > 0) {
      const first = validSafeZones[0]
      if (typeof first.center_lat === 'number' && !isNaN(first.center_lat) && typeof first.center_lng === 'number' && !isNaN(first.center_lng)) {
        return [first.center_lat, first.center_lng]
      }
      if (first.geometry_type === 'polygon' && first.polygon_vertices && first.polygon_vertices.length >= 3) {
        const lats = first.polygon_vertices.map((v) => v[0])
        const lngs = first.polygon_vertices.map((v) => v[1])
        const avgLat = lats.reduce((a, b) => a + b, 0) / lats.length
        const avgLng = lngs.reduce((a, b) => a + b, 0) / lngs.length
        return [avgLat, avgLng]
      }
    }
    if (
      configuredSafeZone &&
      configuredSafeZone.configured &&
      Array.isArray(configuredSafeZone.center) &&
      configuredSafeZone.center.length >= 2 &&
      typeof configuredSafeZone.center[0] === 'number' &&
      !isNaN(configuredSafeZone.center[0]) &&
      typeof configuredSafeZone.center[1] === 'number' &&
      !isNaN(configuredSafeZone.center[1])
    ) {
      return configuredSafeZone.center
    }
    return null
  }, [validSafeZones, configuredSafeZone])

  const hasUsableLocation = Boolean(activePosition || (locationHistory && locationHistory.length > 0))
  const isSafeZoneOnly = !isMultiPatientView && !hasUsableLocation && Boolean(safeZoneCenter)

  // Explicit toggle handler to switch between Single Patient and Multi-Patient Tracking
  const handleToggleMultiPatientView = (enabled) => {
    setIsMultiPatientView(enabled)
    setSelectedPointIndex(null)
    if (enabled) {
      if (multiPatientBounds) {
        setViewTarget({ bounds: multiPatientBounds, mode: 'fitBounds', key: Date.now() })
      }
    } else {
      if (locationHistory && locationHistory.length > 1) {
        const bounds = L.latLngBounds(locationHistory)
        setViewTarget({ bounds, mode: 'fitBounds', key: Date.now() })
      } else if (activePosition) {
        setViewTarget({ coords: activePosition, mode: 'fly', key: Date.now() })
      } else if (safeZoneCenter) {
        setViewTarget({ coords: safeZoneCenter, mode: 'fly', key: Date.now() })
      }
    }
  }

  // Multi-patient addition and removal handlers
  const handleAddMultiPatient = (e) => {
    if (e) {
      e.preventDefault()
      e.stopPropagation()
    }
    const trimmed = (newPatientInput || '').trim()
    if (!trimmed) return
    if (!multiPatientIds.includes(trimmed)) {
      setMultiPatientIds((prev) => [...prev, trimmed])
    }
    setNewPatientInput('')
  }

  const handleRemoveMultiPatient = (idToRemove) => {
    setMultiPatientIds((prev) => prev.filter((id) => id !== idToRemove))
  }

  const activePosLat = activePosition ? activePosition[0] : null
  const activePosLng = activePosition ? activePosition[1] : null
  const draftPreviewCenter = useMemo(() => getDraftPreviewCenter(zoneDraft), [zoneDraft])
  const liveFollowPaused = shouldPauseLiveFollow({
    isInspecting: selectedPointIndex !== null,
    zonePickerMode,
    isEditingZone,
    hasZoneDraft: Boolean(zoneDraft),
    isFocusedOnZone,
  })
  const firstTimePickerView = useMemo(
    () =>
      resolveFirstTimePickerView({
        activePosition,
        safeZoneCenter,
        zoneDraft,
        zonePickerMode,
        isMultiPatientView,
        isLiveGroupMode,
      }),
    [activePosLat, activePosLng, safeZoneCenter?.[0], safeZoneCenter?.[1], zoneDraft, zonePickerMode, isMultiPatientView, isLiveGroupMode]
  )

  // Resume predictable live tracking when exiting saved-place edit or picker interactions
  useEffect(() => {
    const interacting = Boolean(zonePickerMode || isEditingZone || zoneDraft)
    if (wasInteractingWithZoneRef.current && !interacting) {
      setIsFocusedOnZone(false)
      if (isValidFiniteCoord(activePosLat, activePosLng)) {
        setViewTarget({ coords: [activePosLat, activePosLng], mode: 'pan', key: Date.now() })
      }
    }
    wasInteractingWithZoneRef.current = interacting
  }, [zonePickerMode, isEditingZone, zoneDraft, activePosLat, activePosLng])

  useEffect(() => {
    setIsFocusedOnZone(false)
    setSelectedPointIndex(null)
    setViewTarget(null)
  }, [userId])

  // Clear stale camera target whenever the patient has no usable telemetry or active safe zones
  useEffect(() => {
    if (!isMultiPatientView && !isLiveGroupMode && !hasUsableLocation && !safeZoneCenter && !isFocusedOnZone) {
      setViewTarget(null)
    }
  }, [isMultiPatientView, isLiveGroupMode, hasUsableLocation, safeZoneCenter, isFocusedOnZone])

  // When patient selection or locationHistory changes, automatically focus the real patient's trajectory
  // (skipped while caregiver is inspecting points, picking coordinates, editing, or focused on a safe zone)
  useEffect(() => {
    if (isMultiPatientView || isLiveGroupMode || liveFollowPaused) return
    setSelectedPointIndex(null)
    if (locationHistory && locationHistory.length > 1) {
      const bounds = L.latLngBounds(locationHistory)
      setViewTarget({ bounds, mode: 'fitBounds', key: Date.now() })
    } else if (activePosition) {
      setViewTarget({ coords: activePosition, mode: 'fly', key: Date.now() })
    } else if (safeZoneCenter) {
      setViewTarget({ coords: safeZoneCenter, mode: 'fly', key: Date.now() })
    } else {
      setViewTarget(null)
    }
  }, [userId, activePosLat, activePosLng, isMultiPatientView, isLiveGroupMode, liveFollowPaused, locationHistory.length, safeZoneCenter?.[0], safeZoneCenter?.[1]])

  // Refresh relative time every 5 seconds
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 5000)
    return () => clearInterval(timer)
  }, [])

  // Auto-scroll timeline to selected card when selectedPointIndex changes
  useEffect(() => {
    if (selectedPointIndex !== null && timelineRef.current) {
      const selectedEl = timelineRef.current.querySelector(
        `[data-waypoint-index="${selectedPointIndex}"]`
      )
      if (selectedEl) {
        selectedEl.scrollIntoView({
          behavior: 'smooth',
          block: 'nearest',
        })
      }
    }
  }, [selectedPointIndex])

  // Center coordinate determination (purely derived from actual coordinates)
  const center = isMultiPatientView
    ? (allMultiPatientCoords.length > 0 ? allMultiPatientCoords[0] : null)
    : (activePosition || (locationHistory.length > 0 ? locationHistory[0] : safeZoneCenter))

  const riskTier = currentRiskTier || 'QUIESCENT'
  const markerIcon = createRiskMarkerIcon(riskTier, isCaregiverMode)
  const trailColor = TIER_COLORS[riskTier] || '#2563eb'

  const latestTrailMeta =
    Array.isArray(trailMetadata) && trailMetadata.length > 0
      ? trailMetadata[trailMetadata.length - 1]
      : null
  const metaReliability = resolveLocationReliability(latestTrailMeta)
  const effectiveGpsAccuracy = gpsAccuracyProp != null ? gpsAccuracyProp : metaReliability.gpsAccuracy
  const effectiveSignalDegraded = Boolean(isSignalDegradedProp || metaReliability.isSignalDegraded)
  const effectiveGeofenceStatus = geofenceStatusProp || metaReliability.geofenceStatus
  const isAccuracyDegraded = effectiveGpsAccuracy != null && effectiveGpsAccuracy > 25.0
  const isLocationUnverified = Boolean(
    effectiveSignalDegraded ||
      isAccuracyDegraded ||
      effectiveGeofenceStatus === 'INSUFFICIENT_GPS'
  )

  const personLabel = userId && userId.trim() ? `User (${userId.trim()})` : 'Monitored Person'
  const caregiverStatusText = patientStatus?.isConsented === false
    ? 'Consent Required · Tracking Paused'
    : isOffline
    ? 'Monitoring Disconnected · Last Known'
    : isLocationUnverified
    ? effectiveSignalDegraded
      ? 'GPS Degraded · Location Unverified'
      : 'Low GPS Accuracy · Location Unverified'
    : isTelemetryStale
    ? effectiveGeofenceStatus === 'BREACH_ACTIVE'
      ? `Safe Zone Departure · Telemetry Stale (${telemetryAge || '>45s'})`
      : `Telemetry Silent · Location Stale (${telemetryAge || '>45s'})`
    : effectiveGeofenceStatus === 'BREACH_ACTIVE'
    ? 'Outside Safe Zone · Attention Recommended'
    : riskTier === 'QUIESCENT'
    ? 'All Looks Well'
    : riskTier === 'NORMAL_TRANSIT'
    ? 'Normal Movement'
    : riskTier === 'SUSPICIOUS'
    ? 'Unusual Movement Pattern'
    : 'Attention Recommended'

  // Recenter handler
  const handleRecenter = () => {
    if (isMultiPatientView) {
      if (multiPatientBounds) {
        setViewTarget({ bounds: multiPatientBounds, mode: 'fitBounds', key: Date.now() })
      }
      return
    }
    setIsFocusedOnZone(false)
    if (activePosition) {
      setSelectedPointIndex(null)
      setViewTarget({ coords: activePosition, mode: 'fly', key: Date.now() })
    } else if (safeZoneCenter) {
      setSelectedPointIndex(null)
      setViewTarget({ coords: safeZoneCenter, mode: 'fly', key: Date.now() })
    }
  }

  // Focus Trail handler
  const handleFocusTrail = () => {
    if (isMultiPatientView) {
      if (multiPatientBounds) {
        setViewTarget({ bounds: multiPatientBounds, mode: 'fitBounds', key: Date.now() })
      }
      return
    }
    setIsFocusedOnZone(false)
    if (locationHistory && locationHistory.length > 1) {
      setSelectedPointIndex(null)
      const bounds = L.latLngBounds(locationHistory)
      setViewTarget({ bounds, mode: 'fitBounds', key: Date.now() })
    } else if (activePosition) {
      handleRecenter()
    }
  }

  // External action trigger listener
  useEffect(() => {
    if (!actionTrigger) return
    if (actionTrigger.type === 'recenter') {
      handleRecenter()
    } else if (actionTrigger.type === 'focusTrail') {
      handleFocusTrail()
    } else if (actionTrigger.type === 'focusZone' && Array.isArray(actionTrigger.coords)) {
      setSelectedPointIndex(null)
      setIsFocusedOnZone(true)
      setViewTarget({ coords: actionTrigger.coords, mode: 'fly', key: Date.now() })
    }
  }, [actionTrigger])

  // Select trail point handler
  const handleSelectPoint = (idx) => {
    setSelectedPointIndex(idx)
    const targetCoords = locationHistory[idx]
    if (targetCoords) {
      setViewTarget({ coords: targetCoords, mode: 'pan', key: Date.now() })
    }
  }

  // Dismiss inspector handler
  const handleCloseInspector = () => {
    setSelectedPointIndex(null)
    if (activePosition) {
      setViewTarget({ coords: activePosition, mode: 'fly', key: Date.now() })
    }
  }

  // Keyboard shortcut: Escape closes inspector
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape' && selectedPointIndex !== null) {
        handleCloseInspector()
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [selectedPointIndex, activePosition])

  const selectedCoords =
    selectedPointIndex !== null && locationHistory[selectedPointIndex]
      ? locationHistory[selectedPointIndex]
      : null
  const selectedMeta =
    selectedPointIndex !== null && trailMetadata[selectedPointIndex]
      ? trailMetadata[selectedPointIndex]
      : {}

  const isShowingLiveGroup = isLiveGroupMode && !isMultiPatientView
  const liveGroupMembers = isShowingLiveGroup ? (liveGroupSnapshot?.members || []) : []
  const locatedLiveGroupMembers = liveGroupMembers.filter(
    (m) => typeof m.lat === 'number' && !isNaN(m.lat) && typeof m.lng === 'number' && !isNaN(m.lng)
  )
  const liveGroupPrimaryPatient =
    locatedLiveGroupMembers.find((m) => m.member_role === 'patient') ||
    locatedLiveGroupMembers.find((m) => m.member_id === (userId || '').trim()) ||
    null

  const savedZoneRenderItems = useMemo(() => {
    return validSafeZones.map((zone) => {
      const catMeta = getSafeZoneCategoryMeta(zone.category)
      const repCoord = getSafeZoneRepresentativeCoord(zone)
      const pinIcon = createSavedPlaceMarkerIcon(zone)
      const pathOptions = {
        color: catMeta.color,
        fillColor: catMeta.color,
        fillOpacity: 0.12,
        dashArray: '6, 8',
        weight: 2.5,
      }
      return {
        zone,
        catMeta,
        repCoord,
        pinIcon,
        pathOptions,
        circleCenter:
          zone.geometry_type !== 'polygon' && isValidCircleSafeZone(zone)
            ? [zone.center_lat, zone.center_lng]
            : null,
      }
    })
  }, [validSafeZones])

  const configuredFallbackZoneValid = useMemo(
    () => isValidConfiguredFallbackZone(configuredSafeZone),
    [configuredSafeZone]
  )
  const configuredFallbackPathOptions = useMemo(
    () => ({
      color: '#2563eb',
      fillColor: '#3b82f6',
      fillOpacity: 0.08,
      dashArray: '6, 8',
      weight: 2,
    }),
    []
  )

  const renderSavedZonesLayers = () => {
    if (savedZoneRenderItems.length === 0) return null
    return savedZoneRenderItems.map(({ zone, catMeta, repCoord, pinIcon, pathOptions, circleCenter }) => {
      if (zone.geometry_type === 'polygon' && Array.isArray(zone.polygon_vertices) && zone.polygon_vertices.length >= 3) {
        return (
          <React.Fragment key={zone.zone_id || 'poly'}>
            <Polygon positions={zone.polygon_vertices} pathOptions={pathOptions}>
              <Tooltip direction="top" opacity={0.95}>
                <div style={{ fontSize: '11px', fontWeight: 600 }}>
                  {catMeta.icon} {zone.name || 'Safe Zone Boundary'} ({catMeta.label})
                  <br />
                  <span style={{ fontSize: '10px', color: '#64748b' }}>
                    Polygonal Safe Zone ({zone.polygon_vertices.length} vertices)
                  </span>
                </div>
              </Tooltip>
            </Polygon>
            {repCoord && (
              <Marker position={repCoord} icon={pinIcon} interactive={false} />
            )}
          </React.Fragment>
        )
      }
      if (circleCenter) {
        return (
          <React.Fragment key={zone.zone_id || 'circle'}>
            <Circle center={circleCenter} radius={zone.radius_m} pathOptions={pathOptions}>
              <Tooltip direction="top" opacity={0.95}>
                <div style={{ fontSize: '11px', fontWeight: 600 }}>
                  {catMeta.icon} {zone.name || 'Safe Zone Perimeter'} ({catMeta.label})
                  <br />
                  <span style={{ fontSize: '10px', color: '#64748b' }}>
                    Radius: {zone.radius_m}m · Configured Safe Boundary
                  </span>
                </div>
              </Tooltip>
            </Circle>
            {repCoord && (
              <Marker position={repCoord} icon={pinIcon} interactive={false} />
            )}
          </React.Fragment>
        )
      }
      return null
    })
  }

  const renderDraftZoneLayers = () => (
    <>
      {zoneDraft && zoneDraft.geometry_type === 'circle' && isValidCircleSafeZone(zoneDraft) && (
        <Circle
          center={[zoneDraft.center_lat, zoneDraft.center_lng]}
          radius={zoneDraft.radius_m}
          pathOptions={{
            color: '#d97706',
            fillColor: '#f59e0b',
            fillOpacity: 0.16,
            dashArray: '4, 4',
            weight: 2.5,
          }}
        />
      )}
      {zoneDraft && zoneDraft.geometry_type === 'polygon' && Array.isArray(zoneDraft.polygon_vertices) && (
        <>
          {zoneDraft.polygon_vertices.length >= 3 &&
            zoneDraft.polygon_vertices.every((pt) => Array.isArray(pt) && isValidFiniteCoord(pt[0], pt[1])) && (
              <Polygon
                positions={zoneDraft.polygon_vertices}
                pathOptions={{
                  color: '#d97706',
                  fillColor: '#f59e0b',
                  fillOpacity: 0.16,
                  dashArray: '4, 4',
                  weight: 2.5,
                }}
              />
            )}
          {zoneDraft.polygon_vertices
            .filter((pt) => Array.isArray(pt) && isValidFiniteCoord(pt[0], pt[1]))
            .map((pt, idx) => (
              <CircleMarker
                key={`draft-pt-${idx}`}
                center={pt}
                radius={5}
                pathOptions={{ color: '#b45309', fillColor: '#f59e0b', fillOpacity: 0.9, weight: 2 }}
              />
            ))}
        </>
      )}
    </>
  )

  return (
    <div className="panel map-panel-container">
      {/* Panel Header */}
      <div className="panel-header">
        <div className="map-header-left">
          <h2 className="panel-title">
            {isMultiPatientView
              ? 'Multi-Patient Tracking · Trajectory Comparison'
              : isShowingLiveGroup
              ? `Live Group Map · ${liveGroupSnapshot.name || 'Care Group'}`
              : isCaregiverMode
              ? isSafeZoneOnly
                ? 'Spatial Tracking (Awaiting GPS)'
                : !activePosition
                ? riskTier === 'CRITICAL'
                  ? 'Spatial Tracking (GPS Unavailable · Critical Risk)'
                  : riskTier === 'SUSPICIOUS'
                  ? 'Spatial Tracking (GPS Unavailable · Elevated Risk)'
                  : 'Awaiting Initial Telemetry'
                : isLive
                ? 'Live Location & Walking Trail'
                : isTelemetryStale
                ? 'Last-Known Location & Trail'
                : hasHistoricalOnly
                ? 'Cached Location & Trail'
                : 'Last-Known Location & Trail'
              : 'Spatial Tracking & Trajectory Map'}
          </h2>
          {isMultiPatientView ? (
            <span className="map-header-sector-badge" style={{ color: '#059669', borderColor: '#10b981' }}>
              Historical Trajectories · {allMultiPatientCoords.length} pts across {multiPatientIds.filter((id) => multiPatientData[id]?.hasData).length} users
            </span>
          ) : isShowingLiveGroup ? (
            <span className="map-header-sector-badge" style={{ color: '#2563eb', borderColor: '#60a5fa' }}>
              Live Group Cohesion: {liveGroupSnapshot.overall_cohesion_status || 'UNVERIFIED'} · {locatedLiveGroupMembers.length}/{liveGroupMembers.length} located
            </span>
          ) : isCaregiverMode ? (
            <span className="map-header-sector-badge">
              {personLabel} · {patientStatus?.isConsented === false
                ? 'Consent Required · Tracking Paused'
                : isSafeZoneOnly
                ? 'Awaiting GPS — safe zones shown; patient location unknown.'
                : !activePosition
                ? riskTier === 'CRITICAL'
                  ? '🚨 Critical Risk (No Fix)'
                : riskTier === 'SUSPICIOUS'
                ? '⚠️ Unusual Movement (No Fix)'
                : isConnecting
                ? 'Connecting...'
                : isOffline
                ? 'Offline State'
                : 'Awaiting Satellite Fix'
              : isLocationUnverified
                ? effectiveSignalDegraded
                  ? '📡 GPS Degraded (Unverified)'
                  : '📡 Low GPS Accuracy (Unverified)'
              : isTelemetryStale
                ? effectiveGeofenceStatus === 'BREACH_ACTIVE'
                  ? `🚨 Outside Safe Zone (${telemetryAge || 'Stale'})`
                  : `Cached Fix (${telemetryAge || 'Stale'})`
              : isLive
                ? effectiveGeofenceStatus === 'BREACH_ACTIVE'
                  ? '🚨 Outside Safe Zone (Live GPS)'
                  : 'Active Live GPS'
                : hasHistoricalOnly
                ? 'Cached Fix (Historical)'
                : isConnecting
                ? 'Connecting...'
                : 'Offline State'}
            </span>
          ) : (
            activePosition ? (
              <span className="mono" style={{ fontSize: '11px', color: '#6b7280' }}>
                ({activePosition[0].toFixed(5)}, {activePosition[1].toFixed(5)})
              </span>
            ) : firstTimePickerView.active ? (
          <div className="map-corner-badge map-corner-badge-safezone-only" role="status" aria-label="Safe-zone draft picker active without patient GPS">
            <div className="map-corner-badge-item">
              <span className="map-corner-dot dot-stale" style={{ backgroundColor: '#f59e0b' }}></span>
              <span className="map-corner-text" style={{ fontWeight: 600 }}>
                {firstTimePickerView.hasDraftCenter
                  ? 'Draft safe-zone preview — no patient GPS on file.'
                  : 'Click map to pick safe-zone coordinates — no patient GPS on file.'}
              </span>
            </div>
          </div>
        ) : isSafeZoneOnly ? (
              <span className="map-header-sector-badge" style={{ color: '#d97706', borderColor: '#f59e0b' }}>
                Awaiting GPS — safe zones shown; patient location unknown.
              </span>
            ) : (
              <span className="map-header-sector-badge" style={{ color: '#94a3b8', borderColor: '#475569' }}>
                No recorded location data for this patient{patientStatus && !patientStatus.exists ? ' (Unknown ID)' : ''}
              </span>
            )
          )}
        </div>

        <div className="map-header-toolbar">
          {/* Explicit Mode Toggle: Single Patient vs Real Multi-Patient View */}
          <div className="map-mode-toggle-group" role="group" aria-label="Monitoring Mode">
            <button
              type="button"
              className={`map-mode-toggle-btn ${!isMultiPatientView ? 'active' : ''}`}
              onClick={() => handleToggleMultiPatientView(false)}
              aria-pressed={!isMultiPatientView}
            >
              Single Patient
            </button>
            <button
              type="button"
              className={`map-mode-toggle-btn ${isMultiPatientView ? 'active' : ''}`}
              onClick={() => handleToggleMultiPatientView(true)}
              aria-pressed={isMultiPatientView}
            >
              👥 Multi-Patient View
            </button>
          </div>

          {isMultiPatientView ? (
            <button
              type="button"
              className="map-header-btn map-header-fit-group-btn"
              onClick={() => multiPatientBounds && setViewTarget({ bounds: multiPatientBounds, mode: 'fitBounds', key: Date.now() })}
              disabled={!multiPatientBounds}
              title="Fit map bounds so all compared patient trajectories are visible"
              aria-label="Fit all patient trajectories"
            >
              <span>🗺️</span>
              <span>Fit All Patients</span>
            </button>
          ) : isShowingLiveGroup ? (
            <>
              <button
                type="button"
                className="map-header-btn map-header-fit-group-btn"
                onClick={() => liveGroupBounds && setViewTarget({ bounds: liveGroupBounds, mode: 'fitBounds', key: Date.now() })}
                disabled={!liveGroupBounds}
                title="Fit map bounds to all located members in this group"
                aria-label="Fit live group members"
              >
                <span>🗺️</span>
                <span>Fit Group</span>
              </button>
              {typeof onExitLiveGroup === 'function' && (
                <button
                  type="button"
                  className="map-header-btn"
                  onClick={onExitLiveGroup}
                  aria-label="Exit Live Group Map"
                >
                  <span>✕</span>
                  <span>Exit Live Group</span>
                </button>
              )}
            </>
          ) : isCaregiverMode ? (
            <>
              <button
                type="button"
                className="map-header-btn map-header-recenter-btn"
                onClick={handleRecenter}
                disabled={!activePosition && !safeZoneCenter}
                title={
                  isSafeZoneOnly
                    ? 'Recenter map on configured safe zone'
                    : !activePosition
                    ? 'No coordinates available'
                    : isLive
                    ? 'Recenter map on active live position'
                    : 'Recenter map on last known position'
                }
                aria-label={isSafeZoneOnly ? 'Recenter safe zone' : isLive ? 'Recenter on live person' : 'Recenter on last known location'}
              >
                <span>🎯</span>
                <span>Recenter</span>
              </button>
              <button
                type="button"
                className="map-header-btn map-header-focus-btn"
                onClick={handleFocusTrail}
                disabled={!activePosition && (!locationHistory || locationHistory.length === 0)}
                title={
                  !activePosition && (!locationHistory || locationHistory.length === 0)
                    ? 'No coordinates available'
                    : 'Fit map to complete walking trail'
                }
                aria-label="Focus trail bounds"
              >
                <span>🗺️</span>
                <span>Focus Trail</span>
              </button>
            </>
          ) : null}

          <span className="badge-count tabular-nums">
            {isMultiPatientView
              ? `${multiPatientIds.length} patients (${allMultiPatientCoords.length} pts)`
              : isShowingLiveGroup
              ? `${locatedLiveGroupMembers.length}/${liveGroupMembers.length} live members`
              : isCaregiverMode
              ? isLive && activePosition
                ? `${locationHistory.length} trail point${locationHistory.length === 1 ? '' : 's'}`
                : `${locationHistory.length} point${locationHistory.length === 1 ? '' : 's'}${isTelemetryStale ? ' (stale)' : hasHistoricalOnly ? ' (cached)' : ' (historical)'}`
              : `${locationHistory.length} trail point${locationHistory.length === 1 ? '' : 's'}`}
          </span>
        </div>
      </div>

      {/* Real Multi-Patient Trajectory Comparison Dashboard Strip */}
      {isMultiPatientView && (
        <div className="multi-patient-dashboard-strip" role="region" aria-label="Multi-Patient Comparison Controls">
          <div className="multi-patient-controls-row">
            <form onSubmit={handleAddMultiPatient} className="multi-patient-add-form">
              <label htmlFor="multi-patient-input" className="sr-only">Add Patient ID:</label>
              <input
                id="multi-patient-input"
                type="text"
                className="multi-patient-input"
                placeholder="Add patient ID to compare (e.g. test_user_2)..."
                value={newPatientInput}
                onChange={(e) => setNewPatientInput(e.target.value)}
              />
              <button type="submit" className="multi-patient-add-btn">
                + Add Patient
              </button>
            </form>
            <div className="multi-patient-actions">
              <button
                type="button"
                className="map-header-btn map-header-fit-group-btn"
                onClick={() => multiPatientBounds && setViewTarget({ bounds: multiPatientBounds, mode: 'fitBounds', key: Date.now() })}
                disabled={!multiPatientBounds}
                title="Fit map to all displayed patient trajectories"
              >
                <span>🗺️</span>
                <span>Fit All Patients</span>
              </button>
            </div>
          </div>

          {/* Active Patients Chips */}
          <div className="multi-patient-chips-row">
            {multiPatientIds.map((pid, idx) => {
              const p = multiPatientData[pid]
              const color = p?.color || MULTI_PATIENT_PALETTE[idx % MULTI_PATIENT_PALETTE.length].color
              return (
                <div key={pid} className="multi-patient-chip" style={{ borderColor: color }}>
                  <span className="chip-dot" style={{ backgroundColor: color }} />
                  <span className="chip-label">{pid}</span>
                  <span className="chip-status">
                    {multiPatientLoading && !p
                      ? 'Loading...'
                      : p?.hasData
                      ? `${p.coords.length} pts`
                      : p?.exists
                      ? '0 pts (No data)'
                      : 'Unknown ID'}
                  </span>
                  <button
                    type="button"
                    className="chip-remove-btn"
                    onClick={() => handleRemoveMultiPatient(pid)}
                    aria-label={`Remove patient ${pid}`}
                    title={`Remove ${pid} from comparison`}
                  >
                    ✕
                  </button>
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* Map Canvas Wrapper */}
      <div className="map-wrapper">
        {isShowingLiveGroup ? (
          liveGroupCoords.length === 0 && !safeZoneCenter ? (
            <div className="map-empty-telemetry-container" role="status" aria-label="Awaiting live group member coordinates">
              <div className="map-radar-graphic">
                <div className="radar-circle radar-circle-outer"></div>
                <div className="radar-circle radar-circle-mid"></div>
                <div className="radar-circle radar-circle-inner"></div>
                <div className="radar-scanner"></div>
                <div className="radar-center-beacon">
                  <span className="beacon-icon">👥</span>
                </div>
              </div>
              <div className="map-empty-telemetry-content">
                <span className="map-empty-pill">Live Group Map · {liveGroupSnapshot.name || 'Care Group'}</span>
                <h3 className="map-empty-title">Awaiting live group member coordinates</h3>
                <p className="map-empty-desc">
                  No group members currently have live GPS or linked companion coordinates, and no safe zone is configured.
                  Live group tracking only displays real current member locations — never historical trajectories.
                </p>
              </div>
            </div>
          ) : (
            <MapContainer
              center={liveGroupCoords[0] || safeZoneCenter}
              zoom={16}
              scrollWheelZoom={true}
              style={{ height: '100%', width: '100%' }}
            >
              <TileLayer
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
              />
              <MapViewController viewTarget={viewTarget} />
              <MapMultiPatientBoundsController
                isMultiPatientView={isShowingLiveGroup}
                bounds={liveGroupBounds}
              />

              {/* Saved Places / Safe Zones as geographic context */}
              {renderSavedZonesLayers()}

              {/* Cohesion lines between primary monitored patient and group members */}
              {liveGroupPrimaryPatient && locatedLiveGroupMembers.map((member) => {
                if (member.member_id === liveGroupPrimaryPatient.member_id) return null
                const isSeparated = member.cohesion_status === 'SEPARATED'
                const isTogether = member.cohesion_status === 'TOGETHER'
                return (
                  <Polyline
                    key={`cohesion-${member.member_id}`}
                    positions={[
                      [liveGroupPrimaryPatient.lat, liveGroupPrimaryPatient.lng],
                      [member.lat, member.lng],
                    ]}
                    pathOptions={{
                      color: isSeparated ? '#f59e0b' : isTogether ? '#10b981' : '#94a3b8',
                      weight: 2.5,
                      dashArray: isSeparated ? '6, 6' : '4, 6',
                      opacity: 0.85,
                    }}
                  />
                )
              })}

              {/* Distinct live marker per located group member */}
              {locatedLiveGroupMembers.map((member) => (
                <Marker
                  key={`live-grp-member-${member.member_id}`}
                  position={[member.lat, member.lng]}
                  icon={createLiveGroupMemberIcon(member)}
                >
                  <Tooltip direction="top" offset={[0, -44]} opacity={0.95}>
                    <div style={{ fontWeight: 700, fontSize: '12px' }}>
                      {member.display_label || member.member_id}
                      <div style={{ fontSize: '10px', color: '#64748b' }}>
                        Role: {member.member_role} · {member.cohesion_status || 'UNVERIFIED'}
                        {member.distance_from_primary_m != null ? ` (${Math.round(member.distance_from_primary_m)}m)` : ''}
                      </div>
                    </div>
                  </Tooltip>
                  <Popup>
                    <div style={{ fontSize: '12px', lineHeight: 1.5, minWidth: '200px' }}>
                      <strong style={{ fontSize: '13px' }}>{member.display_label || member.member_id}</strong>
                      <div style={{ fontSize: '11px', color: '#64748b' }}>
                        Member ID: {member.member_id} · Role: {member.member_role}
                      </div>
                      <div style={{ marginTop: '4px' }}>
                        <strong>Cohesion:</strong> {member.cohesion_status || 'UNVERIFIED'}
                      </div>
                      {member.distance_from_primary_m != null && (
                        <div>
                          <strong>Distance from Patient:</strong> {Math.round(member.distance_from_primary_m)}m (Threshold: 50m)
                        </div>
                      )}
                      <div>
                        <strong>Location Status:</strong>{' '}
                        {member.location_status === 'STALE'
                          ? '⚠️ Stale (>60s)'
                          : member.location_status === 'LIVE'
                          ? '🟢 Fresh Live Telemetry'
                          : member.location_status || 'UNVERIFIED'}
                      </div>
                      {member.last_seen_at && (
                        <div style={{ fontSize: '11px', color: '#64748b', marginTop: '2px' }}>
                          Last Seen: {formatTimestamp(member.last_seen_at)}
                        </div>
                      )}
                    </div>
                  </Popup>
                </Marker>
              ))}
            </MapContainer>
          )
        ) : isMultiPatientView && !hasComparisonSelection ? (
          <div className="map-empty-telemetry-container" role="status" aria-label="No comparison patient selected">
            <div className="map-radar-graphic">
              <div className="radar-circle radar-circle-outer"></div>
              <div className="radar-circle radar-circle-mid"></div>
              <div className="radar-circle radar-circle-inner"></div>
              <div className="radar-scanner"></div>
              <div className="radar-center-beacon">
                <span className="beacon-icon">👥</span>
              </div>
            </div>
            <div className="map-empty-telemetry-content">
              <span className="map-empty-pill">Multi-Patient Tracking</span>
              <h3 className="map-empty-title">No comparison patient selected</h3>
              <p className="map-empty-desc">
                Enter a comparison patient ID (e.g. test_user_2) in the bar above and click "+ Add Patient" to track and compare trajectories side-by-side.
              </p>
            </div>
          </div>
        ) : isMultiPatientView && allMultiPatientCoords.length === 0 ? (
          <div className="map-empty-telemetry-container" role="status" aria-label="No recorded location data for selected patients">
            <div className="map-radar-graphic">
              <div className="radar-circle radar-circle-outer"></div>
              <div className="radar-circle radar-circle-mid"></div>
              <div className="radar-circle radar-circle-inner"></div>
              <div className="radar-scanner"></div>
              <div className="radar-center-beacon">
                <span className="beacon-icon">👥</span>
              </div>
            </div>
            <div className="map-empty-telemetry-content">
              <span className="map-empty-pill">Multi-Patient Tracking</span>
              <h3 className="map-empty-title">No recorded location data for selected patients</h3>
              <p className="map-empty-desc">
                None of the selected patients ({multiPatientIds.join(', ') || 'none selected'}) have recorded location points in the database.
                Enter patient IDs with saved history (e.g. test_user_000, test_user_2) to view and compare trajectories.
              </p>
              <div className="map-empty-tags">
                {multiPatientIds.map((pid) => (
                  <span key={pid} className="empty-tag">
                    {pid}: <strong>{multiPatientData[pid]?.exists ? '0 points' : 'Unknown ID'}</strong>
                  </span>
                ))}
              </div>
            </div>
          </div>
        ) : firstTimePickerView.active ? (
          <MapContainer
            key={firstTimePickerView.hasDraftCenter ? 'first-time-draft-picker' : 'first-time-world-picker'}
            center={firstTimePickerView.center}
            zoom={firstTimePickerView.zoom}
            scrollWheelZoom={true}
            style={{ height: '100%', width: '100%' }}
          >
            <TileLayer
              attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
              url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
            />
            <MapViewController viewTarget={viewTarget} />
            <MapClickPickerController
              activeMode={zonePickerMode}
              onPick={onMapPickLocation}
            />
            {renderDraftZoneLayers()}
          </MapContainer>
        ) : !isMultiPatientView && isCaregiverMode && !activePosition && !safeZoneCenter ? (
          <div className={`map-empty-telemetry-container ${
            riskTier === 'CRITICAL' && isCaregiverMode
              ? 'map-empty-critical'
              : riskTier === 'SUSPICIOUS' && isCaregiverMode
              ? 'map-empty-suspicious'
              : ''
          }`}>
            <div className="map-radar-graphic">
              <div className="radar-circle radar-circle-outer"></div>
              <div className="radar-circle radar-circle-mid"></div>
              <div className="radar-circle radar-circle-inner"></div>
              <div className="radar-scanner"></div>
              <div className="radar-center-beacon">
                <span className="beacon-icon">
                  {riskTier === 'CRITICAL' && isCaregiverMode ? '🚨' : riskTier === 'SUSPICIOUS' && isCaregiverMode ? '⚠️' : '📍'}
                </span>
              </div>
            </div>
            <div className="map-empty-telemetry-content">
              {riskTier === 'CRITICAL' && isCaregiverMode ? (
                <>
                  <span className="map-empty-pill">🚨 Critical Movement Risk · Location Unavailable</span>
                  <h3 className="map-empty-title">Satellite Coordinates Unavailable</h3>
                  <p className="map-empty-desc">
                    Movement telemetry reports high-risk motion (Tier 3), but satellite GPS coordinates are currently unavailable. Do not wait for a map fix — check on {personLabel} directly.
                  </p>
                  <div className="map-empty-tags">
                    <span className="empty-tag">User: <strong>{personLabel}</strong></span>
                    <span className="empty-tag">Risk: <strong style={{ color: '#ba1a1a' }}>CRITICAL (Tier 3)</strong></span>
                    <span className="empty-tag">GPS: <strong>Fix Unavailable</strong></span>
                  </div>
                </>
              ) : riskTier === 'SUSPICIOUS' && isCaregiverMode ? (
                <>
                  <span className="map-empty-pill">⚠️ Unusual Movement Flagged · Location Unavailable</span>
                  <h3 className="map-empty-title">Satellite Coordinates Unavailable</h3>
                  <p className="map-empty-desc">
                    Movement telemetry reports unusual motion patterns (Tier 2), but satellite GPS coordinates are currently unavailable. Continue monitoring closely and verify {personLabel}&apos;s safety.
                  </p>
                  <div className="map-empty-tags">
                    <span className="empty-tag">User: <strong>{personLabel}</strong></span>
                    <span className="empty-tag">Risk: <strong style={{ color: '#b45309' }}>SUSPICIOUS (Tier 2)</strong></span>
                    <span className="empty-tag">GPS: <strong>Fix Unavailable</strong></span>
                  </div>
                </>
              ) : (
                <>
                  <span className="map-empty-pill">
                    Patient: {userId || 'Unspecified'}
                    {patientStatus && !patientStatus.exists ? ' · Unknown ID' : ''}
                  </span>
                  <h3 className="map-empty-title">No recorded location data for this patient</h3>
                  <p className="map-empty-desc">
                    {patientStatus && !patientStatus.exists
                      ? `Unknown patient ID (${userId || 'unspecified'}). No registered patient record or consent is on file in the database.`
                      : `No recorded location data for this patient (${userId || 'unspecified'}). Replay or stream patient telemetry to view location history and map trajectory.`}
                  </p>
                  <div className="map-empty-tags">
                    <span className="empty-tag">Patient ID: <strong>{userId || 'None'}</strong></span>
                    <span className="empty-tag">Status: <strong>{patientStatus && !patientStatus.exists ? 'Unknown Patient ID (Unregistered)' : 'No recorded location data for this patient'}</strong></span>
                    <span className="empty-tag">Trail: <strong>0 points</strong></span>
                  </div>
                </>
              )}
            </div>
          </div>
        ) : !isMultiPatientView && !activePosition && !safeZoneCenter ? (
          <div className="map-empty-telemetry-container" role="status" aria-label="No recorded location data">
            <div className="map-radar-graphic">
              <div className="radar-circle radar-circle-outer"></div>
              <div className="radar-circle radar-circle-mid"></div>
              <div className="radar-circle radar-circle-inner"></div>
              <div className="radar-scanner"></div>
              <div className="radar-center-beacon">
                <span className="beacon-icon">📍</span>
              </div>
            </div>
            <div className="map-empty-telemetry-content">
              <span className="map-empty-pill">
                Patient: {userId || 'Unspecified'}
                {patientStatus && !patientStatus.exists ? ' · Unknown ID' : ''}
              </span>
              <h3 className="map-empty-title">No recorded location data for this patient</h3>
              <p className="map-empty-desc">
                {patientStatus && !patientStatus.exists
                  ? `Unknown patient ID (${userId || 'unspecified'}). No registered patient record or consent is on file in the database.`
                  : `No recorded location data for this patient (${userId || 'unspecified'}). Replay or stream patient telemetry to view location history and map trajectory.`}
              </p>
              <div className="map-empty-tags">
                <span className="empty-tag">Patient ID: <strong>{userId || 'None'}</strong></span>
                <span className="empty-tag">Status: <strong>{patientStatus && !patientStatus.exists ? 'Unknown Patient ID (Unregistered)' : 'No recorded location data for this patient'}</strong></span>
                <span className="empty-tag">Trail: <strong>0 points</strong></span>
                <span className="empty-tag">
                  Safe Zone: <strong>{validSafeZones.length > 0 ? `${validSafeZones[0].name} (${validSafeZones[0].radius_m ? `${validSafeZones[0].radius_m}m` : 'Polygon'})${validSafeZones.length > 1 ? ` +${validSafeZones.length - 1}` : ''}` : 'No Safe Zone Configured'}</strong>
                </span>
              </div>
            </div>
          </div>
        ) : (
          <MapContainer
            center={center}
            zoom={16}
            scrollWheelZoom={true}
            style={{ height: '100%', width: '100%' }}
          >
            <TileLayer
              attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
              url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
            />

            <MapViewController viewTarget={viewTarget} />
            <MapClickPickerController
              activeMode={zonePickerMode}
              onPick={onMapPickLocation}
            />
            <MapLiveFollowController
              lat={isMultiPatientView ? null : activePosLat}
              lng={isMultiPatientView ? null : activePosLng}
              isPaused={liveFollowPaused}
            />
            <MapMultiPatientBoundsController
              isMultiPatientView={isMultiPatientView}
              bounds={multiPatientBounds}
            />

            {/* When Multi-Patient View active: render real trajectory for each added patient */}
            {isMultiPatientView ? (
              <>
                {Object.values(multiPatientData).map((p) => {
                  if (!p.coords || p.coords.length === 0) return null
                  const latestCoord = p.coords[p.coords.length - 1]
                  const pIcon = createMultiPatientMarkerIcon(p.id, p.color, p.badge, p.coords.length)

                  return (
                    <React.Fragment key={p.id}>
                      {/* Distinct Polyline Trail */}
                      {p.coords.length > 1 && (
                        <Polyline
                          positions={p.coords}
                          pathOptions={{
                            color: p.color,
                            weight: 4,
                            opacity: 0.85,
                            dashArray: p.dashArray || undefined,
                            lineJoin: 'round',
                          }}
                        />
                      )}

                      {/* Waypoint CircleMarkers */}
                      {p.coords.map((pt, pIdx) => {
                        const isEnd = pIdx === p.coords.length - 1
                        const meta = p.trailMetadata[pIdx] || {}
                        return (
                          <CircleMarker
                            key={`${p.id}-pt-${pIdx}`}
                            center={pt}
                            radius={isEnd ? 7 : 4.5}
                            pathOptions={{
                              fillColor: p.color,
                              fillOpacity: isEnd ? 1 : 0.7,
                              color: '#ffffff',
                              weight: isEnd ? 2 : 1,
                            }}
                          >
                            <Tooltip direction="top" offset={[0, -6]} opacity={0.95}>
                              <div style={{ fontSize: '11px', fontWeight: 600 }}>
                                Patient: {p.id} · Point #{pIdx + 1}
                                {isEnd ? ' (Latest Recorded)' : ''}
                                <br />
                                {formatTimestamp(meta.timestamp)}
                                <br />
                                <span style={{ fontSize: '10px', color: '#64748b' }}>
                                  {pt[0].toFixed(5)}, {pt[1].toFixed(5)}
                                </span>
                              </div>
                            </Tooltip>
                          </CircleMarker>
                        )
                      })}

                      {/* Prominent Marker with real Patient ID */}
                      <Marker position={latestCoord} icon={pIcon}>
                        <Tooltip direction="top" offset={[0, -44]} opacity={0.95}>
                          <div style={{ fontWeight: 700, fontSize: '12px' }}>
                            👤 Patient: {p.id}
                            <div style={{ fontSize: '10px', color: '#64748b' }}>
                              {p.coords.length} recorded points
                            </div>
                          </div>
                        </Tooltip>
                        <Popup>
                          <div style={{ fontSize: '12px', lineHeight: 1.5, minWidth: '190px' }}>
                            <strong style={{ color: p.color, fontSize: '13px' }}>Patient: {p.id}</strong>
                            <div style={{ marginTop: '4px' }}>
                              <strong>Recorded Points:</strong> {p.coords.length}
                            </div>
                            <div>
                              <strong>Latest Lat/Lng:</strong> {latestCoord[0].toFixed(5)}, {latestCoord[1].toFixed(5)}
                            </div>
                            {p.trailMetadata.length > 0 && p.trailMetadata[p.trailMetadata.length - 1]?.timestamp && (
                              <div>
                                <strong>Latest Recorded:</strong> {formatTimestamp(p.trailMetadata[p.trailMetadata.length - 1].timestamp)}
                              </div>
                            )}
                            <div style={{ marginTop: '6px', fontSize: '10px', color: '#64748b', fontStyle: 'italic' }}>
                              Historical recorded trajectory · Not live GPS
                            </div>
                          </div>
                        </Popup>
                      </Marker>
                    </React.Fragment>
                  )
                })}
              </>
            ) : (
              <>
                {/* Configured Patient Safe Zone Boundary fallback (only when no DB safe zones are active) */}
                {validSafeZones.length === 0 && configuredSafeZone && configuredSafeZone.configured && configuredSafeZone.center && configuredFallbackZoneValid && (
                  <Circle
                    center={configuredSafeZone.center}
                    radius={configuredSafeZone.radius_m}
                    pathOptions={configuredFallbackPathOptions}
                  >
                    <Tooltip direction="top" opacity={0.95}>
                      <div style={{ fontSize: '11px', fontWeight: 600 }}>
                        🛡️ {configuredSafeZone.name || 'Configured Patient Safe Zone'}
                        <br />
                        <span style={{ fontSize: '10px', color: '#64748b' }}>
                          Radius: {configuredSafeZone.radius_m}m · Configured Safe Boundary
                        </span>
                      </div>
                    </Tooltip>
                  </Circle>
                )}

                {/* Patient Persistent Database Safe Zones (Circular & Polygonal from /api/safe-zones) */}
                {renderSavedZonesLayers()}

                {/* Unsaved Draft Safe-Zone / Saved-Place Preview during Creation or Edit */}
                {renderDraftZoneLayers()}

                {/* Trail Polyline(s) - Segmented to prevent cross-continent straight lines */}
                {trajectorySegments.map((segment, segIdx) => (
                  segment.length > 1 && (
                    <Polyline
                      key={`trail-seg-${segIdx}`}
                      positions={segment}
                      pathOptions={{
                        color: isCaregiverMode ? '#244a38' : trailColor,
                        weight: isCaregiverMode ? 3.5 : 4,
                        opacity: 0.85,
                        dashArray: isCaregiverMode ? '4, 6' : '3, 6',
                        lineJoin: 'round',
                      }}
                    />
                  )
                ))}

                {/* Selectable Trail CircleMarkers */}
                {locationHistory.map((coords, idx) => {
                  const meta = trailMetadata[idx] || {}
                  const isSelected = selectedPointIndex === idx
                  const isLatest = idx === locationHistory.length - 1
                  let dotColor = '#52634f'
                  if (meta.riskTier === 'QUIESCENT') dotColor = '#3b82f6'
                  else if (meta.riskTier === 'NORMAL_TRANSIT') dotColor = '#244a38'
                  else if (meta.riskTier === 'SUSPICIOUS') dotColor = '#d97736'
                  else if (meta.riskTier === 'CRITICAL') dotColor = '#ba1a1a'

                  return (
                    <CircleMarker
                      key={`trail-marker-${idx}`}
                      center={coords}
                      radius={isSelected ? 10 : 6}
                      pathOptions={{
                        fillColor: dotColor,
                        fillOpacity: isSelected ? 1 : 0.85,
                        color: isSelected ? '#ffffff' : '#244a38',
                        weight: isSelected ? 3 : 1.5,
                      }}
                      eventHandlers={{
                        click: () => handleSelectPoint(idx),
                      }}
                    >
                      <Tooltip direction="top" offset={[0, -6]} opacity={0.95}>
                        <div style={{ fontSize: '11px', fontWeight: 600 }}>
                          Point #{idx + 1} {isLatest ? '(Latest)' : ''}
                          <br />
                          {formatTimestamp(meta.timestamp)}
                        </div>
                      </Tooltip>
                    </CircleMarker>
                  )
                })}

                {/* Active / Last Known Position GPS Uncertainty Halo when GPS is degraded or >25m */}
                {activePosition && isLocationUnverified && (
                  <Circle
                    center={activePosition}
                    radius={Math.min(Math.max(effectiveGpsAccuracy || 25, 25), 500)}
                    pathOptions={{
                      color: '#d97706',
                      fillColor: '#f59e0b',
                      fillOpacity: 0.14,
                      dashArray: '4, 6',
                      weight: 2,
                    }}
                  >
                    <Tooltip direction="top" opacity={0.95}>
                      <div style={{ fontSize: '11px', fontWeight: 600 }}>
                        ⚠️ Location Unverified (±{effectiveGpsAccuracy != null ? effectiveGpsAccuracy.toFixed(1) : '>25'}m)
                      </div>
                    </Tooltip>
                  </Circle>
                )}

                {/* Active / Last Known Position Prominent Marker */}
                {activePosition && (
                  <Marker position={activePosition} icon={markerIcon}>
                    <Popup>
                      {isCaregiverMode ? (
                        <div style={{ fontSize: '13px', lineHeight: 1.5 }}>
                          <strong>{personLabel}</strong>
                          <br />
                          <span>
                            {isLocationUnverified
                              ? 'Unverified GPS Fix'
                              : isLive
                              ? 'Active Live Position'
                              : 'Last Known Position'}
                          </span>
                          <br />
                          <span>
                            Status:{' '}
                            {isTelemetryStale
                              ? `Telemetry Delayed (${telemetryAge || 'stale'})`
                              : isLive || isLocationUnverified
                              ? caregiverStatusText
                              : 'Monitoring Interrupted (Offline)'}
                          </span>
                          {effectiveGpsAccuracy != null && (
                            <>
                              <br />
                              <span>Accuracy: ±{effectiveGpsAccuracy.toFixed(1)}m</span>
                            </>
                          )}
                        </div>
                      ) : (
                        <div style={{ fontSize: '12px', lineHeight: 1.4 }}>
                          <strong>User:</strong> {userId}
                          <br />
                          <strong>Risk Tier:</strong> {riskTier}
                          <br />
                          <strong>Score:</strong>{' '}
                          {currentRiskScore != null ? Number(currentRiskScore).toFixed(1) : '-'}
                          <br />
                          <strong>Lat/Lng:</strong> {activePosition[0].toFixed(5)},{' '}
                          {activePosition[1].toFixed(5)}
                        </div>
                      )}
                    </Popup>
                  </Marker>
                )}

                {/* Trusted Companion / Associated Family Member Marker & Connecting Line */}
                {activeCompanion && activeCompanion.status === 'ACTIVE' && activeCompanion.last_companion_lat != null && activeCompanion.last_companion_lng != null && (
                  <>
                    {activePosition && (
                      <Polyline
                        positions={[activePosition, [activeCompanion.last_companion_lat, activeCompanion.last_companion_lng]]}
                        pathOptions={{
                          color: activeCompanion.is_location_stale
                            ? '#94a3b8'
                            : activeCompanion.accompaniment_status === 'Separated'
                            ? '#f59e0b'
                            : activeCompanion.relationship === 'family'
                            ? '#2563eb'
                            : '#8b5cf6',
                          weight: 2.5,
                          dashArray: activeCompanion.accompaniment_status === 'Separated' ? '6, 6' : '5, 8',
                          opacity: 0.85,
                        }}
                      />
                    )}
                    <Marker
                      position={[activeCompanion.last_companion_lat, activeCompanion.last_companion_lng]}
                      icon={createCompanionMarkerIcon(activeCompanion.is_location_stale, activeCompanion.relationship)}
                    >
                      <Tooltip direction="top" offset={[0, -44]} opacity={0.95}>
                        <div style={{ fontWeight: 700, fontSize: '12px' }}>
                          {activeCompanion.relationship === 'family' ? '👤 ' : '🤝 '}
                          {activeCompanion.companion_alias || (activeCompanion.companion_user_id ? `Family (${activeCompanion.companion_user_id})` : 'Trusted Companion')}
                          <div style={{ fontSize: '10px', color: '#64748b' }}>
                            {activeCompanion.relationship === 'family' ? 'Associated Family Member' : 'Temporary Companion · Personal ID Protected'}
                          </div>
                        </div>
                      </Tooltip>
                      <Popup>
                        <div style={{ fontSize: '12px', lineHeight: 1.5, minWidth: '200px' }}>
                          <strong style={{ color: activeCompanion.relationship === 'family' ? '#2563eb' : '#8b5cf6', fontSize: '13px' }}>
                            {activeCompanion.relationship === 'family' ? '👤 ' : '🤝 '}
                            {activeCompanion.companion_alias || (activeCompanion.companion_user_id ? `Family Member (${activeCompanion.companion_user_id})` : 'Trusted Companion')}
                          </strong>
                          <div style={{ fontSize: '11px', color: '#64748b' }}>
                            {activeCompanion.relationship === 'family' ? 'Authorized Family Member' : 'Temporary Accompaniment Session'}
                          </div>
                          <div style={{ marginTop: '6px' }}>
                            <strong>Accompaniment:</strong>{' '}
                            <span style={{
                              fontWeight: 700,
                              color: activeCompanion.accompaniment_status === 'With Companion'
                                ? '#059669'
                                : activeCompanion.accompaniment_status === 'Separated'
                                ? '#d97706'
                                : '#64748b',
                            }}>
                              {activeCompanion.accompaniment_status || 'Accompaniment Unverified'}
                            </span>
                          </div>
                          {activeCompanion.separation_distance_m != null && (
                            <div>
                              <strong>Distance to Patient:</strong> {Math.round(activeCompanion.separation_distance_m)}m (Threshold: 50m)
                            </div>
                          )}
                          <div>
                            <strong>Telemetry:</strong>{' '}
                            {activeCompanion.is_location_stale ? '⚠️ Stale Telemetry (>60s)' : '🟢 Fresh Live Fix'}
                          </div>
                          {activeCompanion.last_companion_timestamp && (
                            <div style={{ fontSize: '11px', color: '#64748b', marginTop: '2px' }}>
                              Timestamp: {formatTimestamp(activeCompanion.last_companion_timestamp)}
                            </div>
                          )}
                          {activeCompanion.safe_zone_departure_accompanied && (
                            <div style={{ fontSize: '10.5px', color: '#2563eb', marginTop: '4px', background: '#eff6ff', padding: '3px 6px', borderRadius: '4px' }}>
                              🛡️ Accompanied Safe Zone Departure (Together with patient — no family separation)
                            </div>
                          )}
                        </div>
                      </Popup>
                    </Marker>
                  </>
                )}
              </>
            )}
          </MapContainer>
        )}

        {/* Truthful Corner Calibration Badge */}
        {isMultiPatientView ? (
          <div className="map-corner-badge">
            <div className="map-corner-badge-item">
              <span className="map-corner-dot dot-multi"></span>
              <span className="map-corner-text" style={{ fontWeight: 700 }}>
                Multi-Patient Trajectory Comparison (Historical Data)
              </span>
              <span className="map-corner-divider">|</span>
              <span className="map-corner-text">
                {multiPatientIds.length} Patients Configured ({allMultiPatientCoords.length} pts)
              </span>
            </div>
          </div>
        ) : isShowingLiveGroup ? (
          <div className="map-corner-badge" role="status" aria-label="Live Group Map status">
            <div className="map-corner-badge-item">
              <span className={`map-corner-dot ${liveGroupSnapshot.overall_cohesion_status === 'SEPARATED' ? 'dot-breach' : liveGroupSnapshot.overall_cohesion_status === 'TOGETHER' ? 'dot-live' : 'dot-stale'}`}></span>
              <span className="map-corner-text" style={{ fontWeight: 700 }}>
                Live Group Map: {liveGroupSnapshot.name} ({liveGroupSnapshot.overall_cohesion_status || 'UNVERIFIED'})
              </span>
              <span className="map-corner-divider">|</span>
              <span className="map-corner-text">
                {locatedLiveGroupMembers.length}/{liveGroupMembers.length} members located
              </span>
            </div>
          </div>
        ) : firstTimePickerView.active ? (
          <div className="map-corner-badge map-corner-badge-safezone-only" role="status" aria-label="Safe-zone draft picker active without patient GPS">
            <div className="map-corner-badge-item">
              <span className="map-corner-dot dot-stale" style={{ backgroundColor: '#f59e0b' }}></span>
              <span className="map-corner-text" style={{ fontWeight: 600 }}>
                {firstTimePickerView.hasDraftCenter
                  ? 'Draft safe-zone preview — no patient GPS on file.'
                  : 'Click map to pick safe-zone coordinates — no patient GPS on file.'}
              </span>
            </div>
          </div>
        ) : isSafeZoneOnly ? (
          <div className="map-corner-badge map-corner-badge-safezone-only" role="status" aria-label="Awaiting GPS — safe zones shown; patient location unknown.">
            <div className="map-corner-badge-item">
              <span className="map-corner-dot dot-stale" style={{ backgroundColor: '#f59e0b' }}></span>
              <span className="map-corner-text" style={{ fontWeight: 600 }}>
                Awaiting GPS — safe zones shown; patient location unknown.
              </span>
            </div>
          </div>
        ) : isCaregiverMode && activePosition && (
          <div className="map-corner-badge">
            <div className="map-corner-badge-item">
              <span className={`map-corner-dot ${
                isLocationUnverified || isTelemetryStale
                  ? 'dot-stale'
                  : effectiveGeofenceStatus === 'BREACH_ACTIVE'
                  ? 'dot-breach'
                  : isLive
                  ? 'dot-live'
                  : 'dot-offline'
              }`}></span>
              <span className="map-corner-text">
                {patientStatus?.isConsented === false
                  ? 'Consent Required · Tracking Paused'
                  : isLocationUnverified
                  ? effectiveSignalDegraded
                    ? 'GPS Degraded · Location Unverified'
                    : `Low GPS Accuracy (±${effectiveGpsAccuracy != null ? effectiveGpsAccuracy.toFixed(0) : '>25'}m) · Unverified`
                  : isTelemetryStale
                  ? effectiveGeofenceStatus === 'BREACH_ACTIVE'
                    ? `Outside Safe Zone · Stale (${telemetryAge || '>45s'})`
                    : `Last Known Fix (${telemetryAge || 'Stale'})`
                  : isLive
                  ? effectiveGeofenceStatus === 'BREACH_ACTIVE'
                    ? 'Outside Safe Zone (Live GPS)'
                    : 'Live GPS Stream'
                  : hasHistoricalOnly
                  ? 'Cached Location'
                  : 'Last Known Fix'}
              </span>
            </div>
            {locationHistory.length > 0 && (
              <span className="map-corner-trail-info">
                <span className="map-corner-divider">|</span>
                <span className="map-corner-badge-item">
                  <span className="map-corner-trail-dash"></span>
                  <span className="map-corner-text">
                    {isLive
                      ? `${locationHistory.length} Trail Points`
                      : isTelemetryStale
                      ? `Trail paused · ${telemetryAge || 'stale'}`
                      : `${locationHistory.length} Trail Points (paused)`}
                  </span>
                </span>
              </span>
            )}
          </div>
        )}

        {/* Map Legend Overlay */}
        <div className="map-legend-overlay" aria-label="Map Legend">
          <div className="map-legend-header">Map Legend</div>
          <div className="map-legend-item">
            <span className="legend-symbol">🔴</span>
            <span className="legend-label">
              Patient Position ({isLocationUnverified ? 'Unverified GPS' : isLive ? 'Live GPS' : isTelemetryStale ? 'Stale Last Known' : 'Last Known'})
            </span>
          </div>
          <div className="map-legend-item">
            <span className="legend-symbol" style={{ color: '#10b981', fontWeight: 900 }}>━━━</span>
            <span className="legend-label">Live Trajectory Trail ({locationHistory.length} pts)</span>
          </div>
          <div className="map-legend-item">
            <span className="legend-symbol">🛡️</span>
            <span className="legend-label">
              {validSafeZones.length > 0
                ? `Safe Zone: ${validSafeZones[0].name} (${validSafeZones[0].radius_m ? `${validSafeZones[0].radius_m}m` : 'Polygon'})${validSafeZones.length > 1 ? ` +${validSafeZones.length - 1} more` : ''}`
                : configuredSafeZone && configuredSafeZone.configured
                ? `Safe Zone: ${configuredSafeZone.name || 'Active'}`
                : 'No Safe Zone Configured'}
            </span>
          </div>
          {activeCompanion && (
            <div className="map-legend-item">
              <span className="legend-symbol">🤝</span>
              <span className="legend-label">Trusted Companion ({activeCompanion.status || 'Active'})</span>
            </div>
          )}
        </div>

        {/* Floating Controls Overlay */}
        {isMultiPatientView ? (
          multiPatientBounds && (
            <div className="map-floating-controls">
              <button
                type="button"
                className="map-floating-recenter-btn map-floating-focus-btn"
                onClick={() => setViewTarget({ bounds: multiPatientBounds, mode: 'fitBounds', key: Date.now() })}
                aria-label="Fit all patient trajectories"
                title="Fit map bounds to all compared patient trajectories"
              >
                <span className="recenter-icon">🗺️</span>
                <span className="recenter-text">
                  <span className="recenter-text-full">Fit All Patients</span>
                  <span className="recenter-text-mobile">Fit All</span>
                </span>
              </button>
            </div>
          )
        ) : isShowingLiveGroup ? (
          liveGroupBounds && (
            <div className="map-floating-controls">
              <button
                type="button"
                className="map-floating-recenter-btn map-floating-focus-btn"
                onClick={() => setViewTarget({ bounds: liveGroupBounds, mode: 'fitBounds', key: Date.now() })}
                aria-label="Fit live group members"
                title="Fit map bounds to all live group members"
              >
                <span className="recenter-icon">👥</span>
                <span className="recenter-text">
                  <span className="recenter-text-full">Fit Group</span>
                  <span className="recenter-text-mobile">Fit</span>
                </span>
              </button>
            </div>
          )
        ) : (isCaregiverMode || isSafeZoneOnly) && (activePosition || safeZoneCenter) && (
          <div className="map-floating-controls">
            <button
              type="button"
              className="map-floating-recenter-btn"
              onClick={handleRecenter}
              disabled={!activePosition && !safeZoneCenter}
              aria-label={
                isSafeZoneOnly
                  ? 'Recenter map on configured safe zone'
                  : isLive
                  ? 'Recenter map on live person location'
                  : 'Recenter map on last known person location'
              }
              title={
                isSafeZoneOnly
                  ? 'Recenter map on configured safe zone'
                  : !activePosition
                  ? 'No coordinates available'
                  : isLive
                  ? 'Recenter map on active live position'
                  : 'Recenter map on last known position'
              }
            >
              <span className="recenter-icon">🎯</span>
              <span className="recenter-text">
                <span className="recenter-text-full">
                  {isSafeZoneOnly ? 'Recenter Safe Zone' : `Recenter (${isLive ? 'Live' : 'Last Known'})`}
                </span>
                <span className="recenter-text-mobile">Recenter</span>
              </span>
            </button>
            {locationHistory.length > 1 && (
              <button
                type="button"
                className="map-floating-recenter-btn map-floating-focus-btn"
                onClick={handleFocusTrail}
                aria-label="Focus full walking trail"
                title="Fit map viewport to full trajectory trail"
              >
                <span className="recenter-icon">🗺️</span>
                <span className="recenter-text">
                  <span className="recenter-text-full">Focus Trail</span>
                  <span className="recenter-text-mobile">Trail</span>
                </span>
              </button>
            )}
          </div>
        )}

        {/* Contextual Point-Inspector Card */}
        {!isMultiPatientView && isCaregiverMode && selectedCoords && (
          <div
            className="map-point-inspector"
            role="region"
            aria-label="Selected trail point details"
          >
            <div className="inspector-drag-handle" aria-hidden="true" />
            <div className="inspector-header">
              <div className="inspector-title-wrap">
                <div className="inspector-icon-disc">
                  <span>📍</span>
                </div>
                <div className="inspector-title-col">
                  <div className="inspector-title-row">
                    <span className="inspector-title-text">
                      Waypoint #{selectedPointIndex + 1}
                    </span>
                    {selectedPointIndex === locationHistory.length - 1 && (
                      <span className="inspector-latest-tag">
                        {isLive ? '● Live Current' : '● Last Known'}
                      </span>
                    )}
                  </div>
                  <span className="inspector-subtext">
                    {formatTimestamp(selectedMeta.timestamp)}
                    {formatRelativeTime(selectedMeta.timestamp, now) && (
                      <span> · {formatRelativeTime(selectedMeta.timestamp, now)}</span>
                    )}
                  </span>
                </div>
              </div>
              <button
                type="button"
                className="inspector-close-btn"
                onClick={handleCloseInspector}
                aria-label="Close point inspector"
                title="Close inspector"
              >
                ✕
              </button>
            </div>

            <div className="inspector-metrics-grid">
              <div className="inspector-metric-col">
                <span className="inspector-metric-label">Status</span>
                <span
                  className="inspector-tier-pill"
                  style={{
                    backgroundColor: `${TIER_COLORS[selectedMeta.riskTier] || '#64748b'}25`,
                    color: TIER_COLORS[selectedMeta.riskTier] || '#334155',
                    borderColor: TIER_COLORS[selectedMeta.riskTier] || '#94a3b8',
                  }}
                >
                  {TIER_LABELS[selectedMeta.riskTier] || 'Unclassified'}
                </span>
              </div>

              <div className="inspector-metric-col inspector-metric-divider">
                <span className="inspector-metric-label">Speed</span>
                <span className="inspector-metric-val tabular-nums">
                  {formatSpeed(selectedMeta.speed)}
                </span>
              </div>

              <div className="inspector-metric-col inspector-metric-divider">
                <span className="inspector-metric-label">Coordinates</span>
                <span className="inspector-metric-val mono tabular-nums">
                  {selectedCoords[0].toFixed(5)}, {selectedCoords[1].toFixed(5)}
                </span>
              </div>
            </div>

            <div className="inspector-footer">
              <button
                type="button"
                className="inspector-action-btn primary"
                onClick={() => {
                  setViewTarget({
                    coords: selectedCoords,
                    mode: 'fly',
                    key: Date.now(),
                  })
                }}
              >
                <span className="btn-text-full">🔍 Focus on Point</span>
                <span className="btn-text-mobile">🔍 Focus</span>
              </button>
              <button
                type="button"
                className="inspector-action-btn secondary"
                onClick={handleCloseInspector}
              >
                <span className="btn-text-full">Return to Person</span>
                <span className="btn-text-mobile">Return</span>
              </button>
            </div>
          </div>
        )}
      </div>

      {!activePosition && !isCaregiverMode && !isMultiPatientView && (
        <div className="map-overlay-notice">
          {safeZoneCenter
            ? 'Awaiting GPS — safe zones shown; patient location unknown.'
            : 'No recorded location data for this patient'}
        </div>
      )}

      {/* Timeline Section: Multi-Patient Overview OR Single Patient Journey Timeline */}
      {isMultiPatientView ? (
        <div className="movement-timeline-container" role="region" aria-label="Multi-Patient Trajectory Overview">
          <div className="timeline-header">
            <div className="timeline-title-wrap">
              <h3 className="timeline-title">👥 Multi-Patient Trajectory Comparison</h3>
              <span className="timeline-subtext">
                Comparing real recorded trajectories. Each user&apos;s data is fetched independently from their own backend history.
              </span>
            </div>
          </div>
          {!hasComparisonSelection ? (
            <div className="multi-patient-empty-notice" role="status" aria-label="Awaiting comparison patient selection" style={{ padding: '24px', textAlign: 'center', background: '#f8fafc', borderRadius: '10px', margin: '16px 0', border: '1px dashed #cbd5e1' }}>
              <div className="empty-notice-icon" style={{ fontSize: '32px', marginBottom: '8px' }}>👥</div>
              <div className="empty-notice-text">
                <h4 style={{ margin: '0 0 4px 0', fontSize: '15px', fontWeight: 600, color: '#334155' }}>No Comparison Patient Selected</h4>
                <p style={{ margin: 0, fontSize: '13px', color: '#64748b' }}>
                  Add at least one comparison patient ID in the controls bar above to view side-by-side trajectory metrics, distance deltas, and risk tiers.
                </p>
              </div>
            </div>
          ) : (
            <div className="multi-patient-summary-grid">
              {multiPatientIds.map((pid, idx) => {
              const p = multiPatientData[pid]
              const color = p?.color || MULTI_PATIENT_PALETTE[idx % MULTI_PATIENT_PALETTE.length].color
              return (
                <div key={pid} className="multi-patient-summary-card" style={{ borderLeft: `4px solid ${color}` }}>
                  <div className="summary-card-header">
                    <span className="summary-patient-id" style={{ color }}>👤 Patient: {pid}</span>
                    <span className={`summary-status-tag ${p?.hasData ? 'has-data' : p?.exists ? 'no-data' : 'unknown'}`}>
                      {p?.loading
                        ? 'Loading...'
                        : p?.hasData
                        ? `${p.coords.length} Points Recorded`
                        : p?.exists
                        ? 'No Recorded Location Data'
                        : 'Unknown Patient ID (Not Found)'}
                    </span>
                  </div>
                  {p?.hasData ? (
                    <div className="summary-card-body">
                      <div>
                        <strong>First Waypoint:</strong> {formatTimestamp(p.trailMetadata[0]?.timestamp)}
                      </div>
                      <div>
                        <strong>Latest Waypoint:</strong> {formatTimestamp(p.trailMetadata[p.trailMetadata.length - 1]?.timestamp)}
                      </div>
                      <div className="mono" style={{ fontSize: '11px', color: '#64748b' }}>
                        Latest Lat/Lng: {p.coords[p.coords.length - 1][0].toFixed(5)}, {p.coords[p.coords.length - 1][1].toFixed(5)}
                      </div>
                    </div>
                  ) : (
                    <div className="summary-card-body">
                      <p style={{ margin: 0, fontSize: '11px', color: '#94a3b8' }}>
                        {p?.exists
                          ? 'Patient exists in database with 0 recorded location points.'
                          : 'Patient ID was not found in the database.'}
                      </p>
                    </div>
                  )}
                </div>
              )
            })}
            </div>
          )}
        </div>
      ) : (
        (isCaregiverMode || locationHistory.length > 0) && (
          <div
            className="movement-timeline-container"
            role="region"
            aria-label="Walking movement trail timeline"
          >
            <div className="timeline-header">
              <div className="timeline-title-wrap">
                <h3 className="timeline-title">🚶 Walking Trail Timeline</h3>
                <span className="timeline-subtext">
                  Chronological breadcrumbs ({locationHistory.length} recorded waypoints). Select any point to inspect and focus map.
                </span>
              </div>
              {selectedPointIndex !== null && (
                <button
                  type="button"
                  className="timeline-clear-btn"
                  onClick={handleCloseInspector}
                >
                  Clear Selection (#{selectedPointIndex + 1})
                </button>
              )}
            </div>

            {locationHistory.length === 0 ? (
              <div className="timeline-empty-state">
                <span className="timeline-empty-icon">{patientStatus && !patientStatus.exists ? '❓' : '👣'}</span>
                <div className="timeline-empty-text">
                  <span className="timeline-empty-title">No recorded location data for this patient</span>
                  <span className="timeline-empty-desc">
                    {patientStatus && !patientStatus.exists
                      ? `Unknown patient ID "${userId || 'unspecified'}". No registered patient record or consent found in the database.`
                      : `No recorded location data for this patient (${userId || 'unspecified'}). Chronological breadcrumbs will appear here as telemetry is recorded.`}
                  </span>
                </div>
              </div>
            ) : (
              <div
                className="journey-feed-list"
                ref={timelineRef}
                tabIndex={0}
                role="list"
                aria-label="Chronological movement waypoints"
              >
                <div className="journey-hairline" />
                {locationHistory.map((coords, idx) => {
                  const meta = trailMetadata[idx] || {}
                  const isSelected = selectedPointIndex === idx
                  const isLatest = idx === locationHistory.length - 1
                  const tier = meta.riskTier || 'QUIESCENT'
                  const tierColor = TIER_COLORS[tier] || '#64748b'
                  const tierLabel = TIER_LABELS[tier] || 'Low Activity'
                  const timeDisplay = formatTimestamp(meta.timestamp)
                  const relTime = formatRelativeTime(meta.timestamp, now)

                  return (
                    <div
                      key={`journey-item-${idx}`}
                      data-waypoint-index={idx}
                      className={`journey-feed-item journey-item-${idx} ${
                        isSelected ? 'journey-item-selected' : ''
                      } ${isLatest ? 'journey-item-latest' : ''}`}
                      role="button"
                      tabIndex={0}
                      aria-selected={isSelected}
                      aria-label={`Waypoint ${idx + 1} of ${
                        locationHistory.length
                      }, recorded ${timeDisplay}, status ${tierLabel}`}
                      onClick={() => handleSelectPoint(idx)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault()
                          handleSelectPoint(idx)
                        }
                      }}
                    >
                      <div
                        className={`journey-node-disc ${
                          isSelected ? 'node-selected' : ''
                        } ${isLatest ? 'node-latest' : ''}`}
                        style={{ borderColor: tierColor }}
                      >
                        <span className="journey-node-number">{idx + 1}</span>
                      </div>

                      <div className="journey-card">
                        <div className="journey-card-header">
                          <div className="journey-card-title-group">
                            <span className="journey-waypoint-name">
                              Waypoint #{idx + 1}
                            </span>
                            {isLatest && (
                              <span className="journey-tag-latest">
                                {isLive ? '● Live Current' : '● Last Known'}
                              </span>
                            )}
                          </div>
                          <div className="journey-card-time tabular-nums">
                            <span>{timeDisplay}</span>
                            {relTime && (
                              <span className="journey-time-rel">
                                {' '}· {relTime}
                              </span>
                            )}
                          </div>
                        </div>

                        <div className="journey-card-details">
                          <span
                            className="journey-tier-pill"
                            style={{
                              backgroundColor: `${tierColor}18`,
                              color: tierColor,
                              borderColor: `${tierColor}40`,
                            }}
                          >
                            {tierLabel}
                          </span>
                          <span className="journey-metric-pill tabular-nums">
                            ⚡ {meta.speed != null && !isNaN(meta.speed)
                              ? `${(Number(meta.speed) * 3.6).toFixed(1)} km/h`
                              : 'Stationary'}
                          </span>
                          <span className="journey-coords-text mono tabular-nums">
                            📍 {coords[0].toFixed(5)}, {coords[1].toFixed(5)}
                          </span>
                        </div>
                      </div>
                    </div>
                  )
                })}
              </div>
            )}
          </div>
        )
      )}
    </div>
  )
}
