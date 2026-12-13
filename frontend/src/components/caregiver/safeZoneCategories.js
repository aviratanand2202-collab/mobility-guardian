/**
 * Shared Saved Place / Safe Zone category metadata and geometry helpers.
 */

export const SAFE_ZONE_CATEGORIES = [
  { value: 'home', label: 'Home', icon: '🏠', color: '#2563eb' },
  { value: 'school', label: 'School', icon: '🏫', color: '#7c3aed' },
  { value: 'hospital', label: 'Hospital', icon: '🏥', color: '#dc2626' },
  { value: 'relatives_home', label: "Relatives' Home", icon: '🏡', color: '#059669' },
  { value: 'custom', label: 'Custom', icon: '📍', color: '#0891b2' },
]

const CATEGORY_MAP = new Map(SAFE_ZONE_CATEGORIES.map((c) => [c.value, c]))

const CATEGORY_ALIASES = {
  home: 'home',
  school: 'school',
  hospital: 'hospital',
  relatives_home: 'relatives_home',
  'relatives home': 'relatives_home',
  "relatives' home": 'relatives_home',
  'relatives-home': 'relatives_home',
  relative_home: 'relatives_home',
  'relative home': 'relatives_home',
  custom: 'custom',
}

export function normalizeSafeZoneCategory(value) {
  if (typeof value !== 'string') return 'custom'
  const cleaned = value.trim().toLowerCase().replace(/\s+/g, ' ')
  return CATEGORY_ALIASES[cleaned] || 'custom'
}

export function getSafeZoneCategoryMeta(value) {
  const key = normalizeSafeZoneCategory(value)
  return CATEGORY_MAP.get(key) || CATEGORY_MAP.get('custom')
}

export function getSafeZoneRepresentativeCoord(zone) {
  if (!zone) return null
  if (
    zone.geometry_type !== 'polygon' &&
    typeof zone.center_lat === 'number' &&
    !isNaN(zone.center_lat) &&
    typeof zone.center_lng === 'number' &&
    !isNaN(zone.center_lng)
  ) {
    return [zone.center_lat, zone.center_lng]
  }
  if (zone.geometry_type === 'polygon' && Array.isArray(zone.polygon_vertices) && zone.polygon_vertices.length >= 3) {
    let latSum = 0
    let lngSum = 0
    let count = 0
    for (const pt of zone.polygon_vertices) {
      if (Array.isArray(pt) && pt.length === 2 && typeof pt[0] === 'number' && !isNaN(pt[0]) && typeof pt[1] === 'number' && !isNaN(pt[1])) {
        latSum += pt[0]
        lngSum += pt[1]
        count += 1
      }
    }
    if (count > 0) {
      return [latSum / count, lngSum / count]
    }
  }
  return null
}
