/**
 * Regression Tests for Priority 1–3 Hardening:
 * - Circle coordinate bounds, finite validation & positive radius enforcement (no || 200 fallback)
 * - Live-follow primitive dependency stabilization & pause/resume during focus/edit/picking
 * - First-time safe-zone draft/picker without existing GPS or saved zones
 * - Stale patient-ID closure prevention, companion 403 clearing, and consent-pending guards
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  isValidFiniteCoord,
  isValidCircleSafeZone,
  isValidPolygonSafeZone,
  filterValidSafeZones,
  isValidConfiguredFallbackZone,
  getDraftPreviewCenter,
  resolveFirstTimePickerView,
  shouldPauseLiveFollow,
} from '../src/components/caregiver/safeZoneMapUtils.js'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const mapPanelSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/MapPanel.jsx'),
  'utf8'
)
const dashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)
const savedPlacesSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/SavedPlacesPanel.jsx'),
  'utf8'
)
const teamPanelSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverTeamGroupsPanel.jsx'),
  'utf8'
)
const dailyPanelSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/DailySummaryPanel.jsx'),
  'utf8'
)
const companionPanelSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/companion/TrustedCompanionPanel.jsx'),
  'utf8'
)

test('isValidFiniteCoord and isValidCircleSafeZone enforce finite bounds and positive radius', () => {
  assert.equal(isValidFiniteCoord(37.7749, -122.4194), true)
  assert.equal(isValidFiniteCoord(90.0, 180.0), true)
  assert.equal(isValidFiniteCoord(-90.0, -180.0), true)
  assert.equal(isValidFiniteCoord(91, 0), false)
  assert.equal(isValidFiniteCoord(0, -181), false)
  assert.equal(isValidFiniteCoord(NaN, 0), false)
  assert.equal(isValidFiniteCoord(Infinity, 0), false)
  assert.equal(isValidFiniteCoord('37.7', -122.4), false)

  assert.equal(
    isValidCircleSafeZone({ geometry_type: 'circle', center_lat: 37.77, center_lng: -122.41, radius_m: 150, is_enabled: true }),
    true
  )
  assert.equal(
    isValidCircleSafeZone({ geometry_type: 'circle', center_lat: 37.77, center_lng: -122.41, radius_m: 0, is_enabled: true }),
    false
  )
  assert.equal(
    isValidCircleSafeZone({ geometry_type: 'circle', center_lat: 37.77, center_lng: -122.41, radius_m: null, is_enabled: true }),
    false
  )
  assert.equal(
    isValidCircleSafeZone({ geometry_type: 'circle', center_lat: 37.77, center_lng: -122.41, radius_m: -50, is_enabled: true }),
    false
  )
  assert.equal(
    isValidCircleSafeZone({ geometry_type: 'polygon', center_lat: 37.77, center_lng: -122.41, radius_m: 100, is_enabled: true }),
    false
  )
})

test('filterValidSafeZones and isValidConfiguredFallbackZone validate circles and polygons strictly', () => {
  const zones = [
    { zone_id: 'z_ok_circle', geometry_type: 'circle', center_lat: 37.77, center_lng: -122.41, radius_m: 250, is_enabled: true },
    { zone_id: 'z_zero_radius', geometry_type: 'circle', center_lat: 37.77, center_lng: -122.41, radius_m: 0, is_enabled: true },
    { zone_id: 'z_oob_lat', geometry_type: 'circle', center_lat: 120, center_lng: 10, radius_m: 100, is_enabled: true },
    { zone_id: 'z_disabled', geometry_type: 'circle', center_lat: 37.77, center_lng: -122.41, radius_m: 100, is_enabled: false },
    { zone_id: 'z_ok_poly', geometry_type: 'polygon', polygon_vertices: [[1, 1], [1, 2], [2, 2]], is_enabled: true },
    { zone_id: 'z_bad_poly', geometry_type: 'polygon', polygon_vertices: [[1, 1], [1, 2]], is_enabled: true },
  ]
  const valid = filterValidSafeZones(zones)
  assert.deepEqual(valid.map((z) => z.zone_id), ['z_ok_circle', 'z_ok_poly'])
  assert.equal(isValidPolygonSafeZone(zones[4]), true)
  assert.equal(isValidPolygonSafeZone(zones[5]), false)

  assert.equal(isValidConfiguredFallbackZone({ configured: true, center: [37.77, -122.41], radius_m: 200 }), true)
  assert.equal(isValidConfiguredFallbackZone({ configured: true, center: [37.77, -122.41], radius_m: 0 }), false)
})

test('resolveFirstTimePickerView supports draft and map picking without inventing patient GPS', () => {
  const inactive = resolveFirstTimePickerView({
    activePosition: null,
    safeZoneCenter: null,
    zoneDraft: null,
    zonePickerMode: null,
  })
  assert.equal(inactive.active, false)

  const withDraft = resolveFirstTimePickerView({
    activePosition: null,
    safeZoneCenter: null,
    zoneDraft: { geometry_type: 'circle', center_lat: 40.7128, center_lng: -74.006, radius_m: 180 },
    zonePickerMode: null,
  })
  assert.equal(withDraft.active, true)
  assert.equal(withDraft.hasDraftCenter, true)
  assert.deepEqual(withDraft.center, [40.7128, -74.006])
  assert.equal(withDraft.zoom, 16)

  const withPickerOnly = resolveFirstTimePickerView({
    activePosition: null,
    safeZoneCenter: null,
    zoneDraft: null,
    zonePickerMode: 'circle',
  })
  assert.equal(withPickerOnly.active, true)
  assert.equal(withPickerOnly.hasDraftCenter, false)
  assert.deepEqual(withPickerOnly.center, [0, 0])
  assert.equal(withPickerOnly.zoom, 2)

  assert.equal(
    getDraftPreviewCenter({ geometry_type: 'circle', center_lat: 40.7, center_lng: -74.0, radius_m: 0 }),
    null
  )
})

test('shouldPauseLiveFollow pauses during inspection, picking, editing, draft, or focusZone', () => {
  assert.equal(shouldPauseLiveFollow({}), false)
  assert.equal(shouldPauseLiveFollow({ isInspecting: true }), true)
  assert.equal(shouldPauseLiveFollow({ zonePickerMode: 'circle' }), true)
  assert.equal(shouldPauseLiveFollow({ isEditingZone: true }), true)
  assert.equal(shouldPauseLiveFollow({ hasZoneDraft: true }), true)
  assert.equal(shouldPauseLiveFollow({ isFocusedOnZone: true }), true)
})

test('MapPanel uses primitive coordinates for MapLiveFollowController and removes || 200 circle fallback', () => {
  assert.match(mapPanelSrc, /function MapLiveFollowController\(\{ lat, lng, isPaused \}\)/)
  assert.match(mapPanelSrc, /lat=\{isMultiPatientView \? null : activePosLat\}/)
  assert.match(mapPanelSrc, /isPaused=\{liveFollowPaused\}/)
  assert.match(mapPanelSrc, /if \(isMultiPatientView \|\| isLiveGroupMode \|\| liveFollowPaused\) return/)
  assert.doesNotMatch(mapPanelSrc, /radius=\{zone\.radius_m \|\| 200\}/)
  assert.doesNotMatch(mapPanelSrc, /radius=\{configuredSafeZone\.radius_m \|\| 200\}/)
  assert.doesNotMatch(mapPanelSrc, /radius=\{zoneDraft\.radius_m \|\| 250\}/)
  assert.match(mapPanelSrc, /firstTimePickerView\.active/)
  assert.match(mapPanelSrc, /setIsFocusedOnZone\(false\)\s*setSelectedPointIndex\(null\)\s*setViewTarget\(null\)/)
  assert.match(dashSrc, /onFormOpenChange=\{setIsEditingSafeZone\}/)
  assert.match(dashSrc, /isEditingZone=\{isEditingSafeZone\}/)
  assert.match(savedPlacesSrc, /onFormOpenChange/)
  assert.match(savedPlacesSrc, /min="1"\s*max="50000"\s*step="1"/)
})

test('Priority 3 hardening: pre-flight patient capture, companion 403 clearing, and consentPending guards', () => {
  // CaregiverTeamGroupsPanel captures trimmedPat before async mutation and separates refs
  assert.match(teamPanelSrc, /const caregiversUserRef = useRef/)
  assert.match(teamPanelSrc, /const groupsUserRef = useRef/)
  assert.doesNotMatch(teamPanelSrc, /await fetchGroups\(userId\)/)

  // TrustedCompanionPanel clears activeSession on 401/403/404 and respects consentPending
  assert.match(companionPanelSrc, /const consentPending = patientConsent === null/)
  assert.match(companionPanelSrc, /res\.status === 401 \|\| res\.status === 403 \|\| res\.status === 404/)

  // DailySummaryPanel & SavedPlacesPanel avoid premature fetches when patientConsent === null
  assert.match(dailyPanelSrc, /const consentPending = patientConsent === null/)
  assert.match(savedPlacesSrc, /const consentPending = patientConsent === null/)
})
