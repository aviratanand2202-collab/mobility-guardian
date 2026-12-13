/**
 * Batch A1 Regression Tests — Saved Places Categories, Caregiver CRUD UI,
 * Map Category Pins & Primary/Secondary RBAC Gating.
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

import {
  SAFE_ZONE_CATEGORIES,
  getSafeZoneCategoryMeta,
  getSafeZoneRepresentativeCoord,
  normalizeSafeZoneCategory,
} from '../src/components/caregiver/safeZoneCategories.js'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const savedPlacesSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/SavedPlacesPanel.jsx'),
  'utf8'
)
const caregiverDashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)
const mapPanelSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/MapPanel.jsx'),
  'utf8'
)
const schemaJson = JSON.parse(
  fs.readFileSync(path.resolve(__dirname, '../../shared/schema.json'), 'utf8')
)

test('safeZoneCategories exposes all 5 required categories and falls back safely to custom', () => {
  const values = SAFE_ZONE_CATEGORIES.map((c) => c.value)
  assert.deepEqual(values, ['home', 'school', 'hospital', 'relatives_home', 'custom'])

  assert.equal(normalizeSafeZoneCategory(undefined), 'custom')
  assert.equal(normalizeSafeZoneCategory(null), 'custom')
  assert.equal(normalizeSafeZoneCategory(''), 'custom')
  assert.equal(normalizeSafeZoneCategory('unknown_legacy'), 'custom')
  assert.equal(normalizeSafeZoneCategory("Relatives' Home"), 'relatives_home')
  assert.equal(normalizeSafeZoneCategory('HOSPITAL'), 'hospital')

  assert.equal(getSafeZoneCategoryMeta('hospital').label, 'Hospital')
  assert.equal(getSafeZoneCategoryMeta(null).value, 'custom')

  assert.deepEqual(
    getSafeZoneRepresentativeCoord({
      geometry_type: 'circle',
      center_lat: 37.77,
      center_lng: -122.41,
    }),
    [37.77, -122.41]
  )
  assert.deepEqual(
    getSafeZoneRepresentativeCoord({
      geometry_type: 'polygon',
      polygon_vertices: [
        [0, 0],
        [0, 4],
        [4, 4],
        [4, 0],
      ],
    }),
    [2, 2]
  )
})

test('shared/schema.json SafeZoneRecord aligns with the 5 saved-place categories', () => {
  const catSchema = schemaJson.definitions.SafeZoneRecord.properties.category
  assert.deepEqual(catSchema.enum, ['home', 'school', 'hospital', 'relatives_home', 'custom'])
  assert.equal(catSchema.default, 'custom')
})

test('CaregiverDashboard restricts SavedPlacesPanel mutations to primary_guardian and wires map picking', () => {
  assert.match(caregiverDashSrc, /canManageSafety = userRole === 'legacy_dev' \|\| canManageConsent/)
  assert.match(caregiverDashSrc, /<SavedPlacesPanel[\s\S]*canManageSafety=\{canManageSafety\}/)
  assert.match(caregiverDashSrc, /onMapPickLocation=\{\(coords\) => setPickedLocation\(\{ coords, key: Date\.now\(\) \}\)\}/)
})

test('SavedPlacesPanel implements Create, Edit, Enable/Disable, Delete, Map Pick & Read-Only Guard', () => {
  assert.match(savedPlacesSrc, /\/api\/safe-zones\/\$\{encodeURIComponent\(trimmedUser\)\}/)
  assert.match(savedPlacesSrc, /method = editingZoneId \? 'PUT' : 'POST'/)
  assert.match(savedPlacesSrc, /\?permanent=true/)
  assert.match(savedPlacesSrc, /canManageSafety && !formOpen/)
  assert.match(savedPlacesSrc, /!canManageSafety && \(\s*<div className="saved-places-readonly-note">/)
  assert.match(savedPlacesSrc, /Pick on Map/)
  assert.match(savedPlacesSrc, /Pick Vertices on Map/)
  assert.match(savedPlacesSrc, /type="range"/)
})

test('MapPanel renders saved-place category pins, handles map clicks via useMapEvents, and previews drafts', () => {
  assert.match(mapPanelSrc, /useMapEvents/)
  assert.match(mapPanelSrc, /MapClickPickerController/)
  assert.match(mapPanelSrc, /createSavedPlaceMarkerIcon/)
  assert.match(mapPanelSrc, /getSafeZoneCategoryMeta\(zone\.category\)/)
  assert.match(mapPanelSrc, /zoneDraft && zoneDraft\.geometry_type === 'circle'/)
  assert.match(mapPanelSrc, /zoneDraft && zoneDraft\.geometry_type === 'polygon'/)
})
