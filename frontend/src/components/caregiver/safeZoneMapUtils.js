/**
 * Pure map-geometry, circle validation, draft-picker, and live-follow helpers (Priority 1).
 */

export function isValidFiniteCoord(lat, lng) {
  return (
    typeof lat === 'number' &&
    Number.isFinite(lat) &&
    lat >= -90 &&
    lat <= 90 &&
    typeof lng === 'number' &&
    Number.isFinite(lng) &&
    lng >= -180 &&
    lng <= 180
  )
}

export function isValidCircleSafeZone(zone) {
  if (!zone || zone.is_enabled === false || zone.geometry_type === 'polygon') return false
  return (
    isValidFiniteCoord(zone.center_lat, zone.center_lng) &&
    typeof zone.radius_m === 'number' &&
    Number.isFinite(zone.radius_m) &&
    zone.radius_m > 0
  )
}

export function isValidPolygonSafeZone(zone) {
  if (!zone || zone.is_enabled === false || zone.geometry_type !== 'polygon') return false
  return (
    Array.isArray(zone.polygon_vertices) &&
    zone.polygon_vertices.length >= 3 &&
    zone.polygon_vertices.every(
      (v) => Array.isArray(v) && v.length >= 2 && isValidFiniteCoord(v[0], v[1])
    )
  )
}

export function filterValidSafeZones(patientSafeZones) {
  if (!Array.isArray(patientSafeZones)) return []
  return patientSafeZones.filter((zone) => {
    if (!zone || zone.is_enabled === false) return false
    if (zone.geometry_type === 'polygon') return isValidPolygonSafeZone(zone)
    return isValidCircleSafeZone(zone)
  })
}

export function isValidConfiguredFallbackZone(configuredSafeZone) {
  if (!configuredSafeZone || !configuredSafeZone.configured) return false
  if (!Array.isArray(configuredSafeZone.center) || configuredSafeZone.center.length < 2) return false
  return (
    isValidFiniteCoord(configuredSafeZone.center[0], configuredSafeZone.center[1]) &&
    typeof configuredSafeZone.radius_m === 'number' &&
    Number.isFinite(configuredSafeZone.radius_m) &&
    configuredSafeZone.radius_m > 0
  )
}

export function getDraftPreviewCenter(zoneDraft) {
  if (!zoneDraft || typeof zoneDraft !== 'object') return null
  if (zoneDraft.geometry_type === 'circle') {
    if (
      isValidFiniteCoord(zoneDraft.center_lat, zoneDraft.center_lng) &&
      typeof zoneDraft.radius_m === 'number' &&
      Number.isFinite(zoneDraft.radius_m) &&
      zoneDraft.radius_m > 0
    ) {
      return [zoneDraft.center_lat, zoneDraft.center_lng]
    }
    return null
  }
  if (zoneDraft.geometry_type === 'polygon' && Array.isArray(zoneDraft.polygon_vertices)) {
    const firstValid = zoneDraft.polygon_vertices.find(
      (pt) => Array.isArray(pt) && pt.length >= 2 && isValidFiniteCoord(pt[0], pt[1])
    )
    return firstValid ? [firstValid[0], firstValid[1]] : null
  }
  return null
}

export function resolveFirstTimePickerView({
  activePosition,
  safeZoneCenter,
  zoneDraft,
  zonePickerMode,
  isMultiPatientView = false,
  isLiveGroupMode = false,
}) {
  if (isMultiPatientView || isLiveGroupMode || activePosition || safeZoneCenter) {
    return { active: false, center: null, zoom: 16, hasDraftCenter: false }
  }
  const draftCenter = getDraftPreviewCenter(zoneDraft)
  if (draftCenter) {
    return { active: true, center: draftCenter, zoom: 16, hasDraftCenter: true }
  }
  if (zonePickerMode === 'circle' || zonePickerMode === 'polygon') {
    // Explicit global overview solely to let the caregiver pick initial coordinates;
    // zero patient location coordinates or markers are invented.
    return { active: true, center: [0, 0], zoom: 2, hasDraftCenter: false }
  }
  return { active: false, center: null, zoom: 16, hasDraftCenter: false }
}

export function shouldPauseLiveFollow({
  isInspecting = false,
  zonePickerMode = null,
  isEditingZone = false,
  hasZoneDraft = false,
  isFocusedOnZone = false,
}) {
  return Boolean(
    isInspecting ||
      zonePickerMode ||
      isEditingZone ||
      hasZoneDraft ||
      isFocusedOnZone
  )
}
