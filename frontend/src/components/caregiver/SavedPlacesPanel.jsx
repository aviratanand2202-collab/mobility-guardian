import React, { useState, useEffect, useRef } from 'react'
import {
  SAFE_ZONE_CATEGORIES,
  getSafeZoneCategoryMeta,
  getSafeZoneRepresentativeCoord,
  normalizeSafeZoneCategory,
} from './safeZoneCategories.js'

const EMPTY_FORM = {
  name: '',
  category: 'home',
  description: '',
  geometry_type: 'circle',
  center_lat: '',
  center_lng: '',
  radius_m: '250',
  polygon_vertices: [],
  is_enabled: true,
}

export default function SavedPlacesPanel({
  userId,
  safeZones = [],
  refreshSafeZones,
  currentLocation = null,
  patientConsent = null,
  onOpenConsentModal = null,
  canManageSafety = false,
  hasMountedMap = false,
  zonePickerMode = null,
  setZonePickerMode = null,
  onDraftChange = null,
  pickedLocation = null,
  onClearPickedLocation = null,
  onFocusZone = null,
  onFormOpenChange = null,
}) {
  const [formOpen, setFormOpen] = useState(false)
  const [editingZoneId, setEditingZoneId] = useState(null)
  const [formState, setFormState] = useState(EMPTY_FORM)
  const [submitting, setSubmitting] = useState(false)
  const [busyZoneIds, setBusyZoneIds] = useState(new Set())
  const [confirmDeleteId, setConfirmDeleteId] = useState(null)
  const [errorMsg, setErrorMsg] = useState(null)
  const [statusMsg, setStatusMsg] = useState(null)
  const prevUserRef = useRef((userId || '').trim())

  const consentPending = patientConsent === null
  const isConsented = patientConsent === undefined ? true : patientConsent?.isConsented === true

  useEffect(() => {
    if (typeof onFormOpenChange === 'function') {
      onFormOpenChange(Boolean(formOpen && canManageSafety))
    }
  }, [formOpen, canManageSafety, onFormOpenChange])

  // Reset form/picker cleanly when switching patients
  useEffect(() => {
    const trimmed = (userId || '').trim()
    if (prevUserRef.current !== trimmed) {
      prevUserRef.current = trimmed
      setFormOpen(false)
      setEditingZoneId(null)
      setFormState(EMPTY_FORM)
      setConfirmDeleteId(null)
      setErrorMsg(null)
      setStatusMsg(null)
      if (setZonePickerMode) setZonePickerMode(null)
      if (onDraftChange) onDraftChange(null)
    }
  }, [userId])

  // Broadcast live preview draft to MapPanel while form is open
  useEffect(() => {
    if (!onDraftChange) return
    if (!formOpen || !canManageSafety) {
      onDraftChange(null)
      return
    }
    const latNum = Number(formState.center_lat)
    const lngNum = Number(formState.center_lng)
    const radNum = Number(formState.radius_m)
    if (formState.geometry_type === 'circle') {
      if (
        formState.center_lat !== '' &&
        formState.center_lng !== '' &&
        Number.isFinite(latNum) &&
        Number.isFinite(lngNum) &&
        Number.isFinite(radNum) &&
        radNum > 0
      ) {
        onDraftChange({
          name: formState.name || 'New Safe Zone',
          category: formState.category,
          geometry_type: 'circle',
          center_lat: latNum,
          center_lng: lngNum,
          radius_m: radNum,
        })
      } else {
        onDraftChange(null)
      }
    } else {
      onDraftChange({
        name: formState.name || 'New Polygon Zone',
        category: formState.category,
        geometry_type: 'polygon',
        polygon_vertices: Array.isArray(formState.polygon_vertices) ? formState.polygon_vertices : [],
      })
    }
  }, [formOpen, formState, canManageSafety])

  // Apply picked map coordinates into active circle or polygon form
  useEffect(() => {
    if (!pickedLocation || !Array.isArray(pickedLocation.coords) || !formOpen || !canManageSafety) {
      return
    }
    const [lat, lng] = pickedLocation.coords
    if (!Number.isFinite(lat) || !Number.isFinite(lng)) return

    if (formState.geometry_type === 'polygon') {
      setFormState((prev) => ({
        ...prev,
        polygon_vertices: [...(prev.polygon_vertices || []), [lat, lng]],
      }))
    } else {
      setFormState((prev) => ({
        ...prev,
        center_lat: String(lat),
        center_lng: String(lng),
      }))
      if (setZonePickerMode) setZonePickerMode(null)
    }
    if (onClearPickedLocation) onClearPickedLocation()
  }, [pickedLocation])

  const closeForm = () => {
    setFormOpen(false)
    setEditingZoneId(null)
    setFormState(EMPTY_FORM)
    if (setZonePickerMode) setZonePickerMode(null)
    if (onDraftChange) onDraftChange(null)
  }

  const openCreateForm = () => {
    if (!canManageSafety) return
    setErrorMsg(null)
    setStatusMsg(null)
    setConfirmDeleteId(null)
    setEditingZoneId(null)
    setFormState({
      ...EMPTY_FORM,
      center_lat: currentLocation?.lat != null ? String(Number(currentLocation.lat).toFixed(6)) : '',
      center_lng: currentLocation?.lng != null ? String(Number(currentLocation.lng).toFixed(6)) : '',
    })
    setFormOpen(true)
  }

  const openEditForm = (zone) => {
    if (!canManageSafety || !zone) return
    setErrorMsg(null)
    setStatusMsg(null)
    setConfirmDeleteId(null)
    setEditingZoneId(zone.zone_id)
    setFormState({
      name: zone.name || '',
      category: normalizeSafeZoneCategory(zone.category),
      description: zone.description || '',
      geometry_type: zone.geometry_type === 'polygon' ? 'polygon' : 'circle',
      center_lat: zone.center_lat != null ? String(zone.center_lat) : '',
      center_lng: zone.center_lng != null ? String(zone.center_lng) : '',
      radius_m: zone.radius_m != null ? String(zone.radius_m) : '250',
      polygon_vertices: Array.isArray(zone.polygon_vertices) ? zone.polygon_vertices : [],
      is_enabled: zone.is_enabled !== false,
    })
    setFormOpen(true)
    const coord = getSafeZoneRepresentativeCoord(zone)
    if (coord && onFocusZone) {
      onFocusZone(coord)
    }
  }

  const handleUsePatientGps = () => {
    if (currentLocation?.lat == null || currentLocation?.lng == null) return
    const lat = Number(Number(currentLocation.lat).toFixed(6))
    const lng = Number(Number(currentLocation.lng).toFixed(6))
    if (formState.geometry_type === 'polygon') {
      setFormState((prev) => ({
        ...prev,
        polygon_vertices: [...(prev.polygon_vertices || []), [lat, lng]],
      }))
    } else {
      setFormState((prev) => ({
        ...prev,
        center_lat: String(lat),
        center_lng: String(lng),
      }))
    }
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!canManageSafety || submitting) return
    const trimmedUser = (userId || '').trim()
    if (!trimmedUser) return

    const cleanName = formState.name.trim()
    if (!cleanName) {
      setErrorMsg('Please enter a name for this saved place.')
      return
    }

    const payload = {
      name: cleanName,
      category: formState.category,
      description: formState.description.trim() || null,
      geometry_type: formState.geometry_type,
      is_enabled: Boolean(formState.is_enabled),
    }

    if (formState.geometry_type === 'circle') {
      const lat = Number(formState.center_lat)
      const lng = Number(formState.center_lng)
      const radius = Number(formState.radius_m)
      if (!Number.isFinite(lat) || lat < -90 || lat > 90 || formState.center_lat === '') {
        setErrorMsg('Valid latitude between -90 and 90 is required.')
        return
      }
      if (!Number.isFinite(lng) || lng < -180 || lng > 180 || formState.center_lng === '') {
        setErrorMsg('Valid longitude between -180 and 180 is required.')
        return
      }
      if (!Number.isFinite(radius) || radius <= 0 || radius > 50000) {
        setErrorMsg('Radius must be between 1 and 50,000 meters.')
        return
      }
      payload.center_lat = lat
      payload.center_lng = lng
      payload.radius_m = radius
    } else {
      if (!Array.isArray(formState.polygon_vertices) || formState.polygon_vertices.length < 3) {
        setErrorMsg('Polygon safe zones require at least 3 map vertices.')
        return
      }
      payload.polygon_vertices = formState.polygon_vertices
    }

    setSubmitting(true)
    setErrorMsg(null)
    setStatusMsg(null)

    try {
      const url = editingZoneId
        ? `/api/safe-zones/${encodeURIComponent(trimmedUser)}/${encodeURIComponent(editingZoneId)}`
        : `/api/safe-zones/${encodeURIComponent(trimmedUser)}`
      const method = editingZoneId ? 'PUT' : 'POST'
      const res = await fetch(url, {
        method,
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}: ${res.statusText}`)
      }
      const savedMsg = editingZoneId ? `Updated "${data.name}".` : `Saved "${data.name}".`
      closeForm()
      setStatusMsg(savedMsg)
      if (refreshSafeZones) {
        await refreshSafeZones(trimmedUser)
      }
    } catch (err) {
      setErrorMsg(`Unable to save place: ${err.message}`)
    } finally {
      setSubmitting(false)
    }
  }

  const handleToggleEnabled = async (zone) => {
    if (!canManageSafety || !zone?.zone_id || busyZoneIds.has(zone.zone_id)) return
    const trimmedUser = (userId || '').trim()
    if (!trimmedUser) return

    setBusyZoneIds((prev) => new Set(prev).add(zone.zone_id))
    setErrorMsg(null)
    setStatusMsg(null)
    try {
      let res
      if (zone.is_enabled) {
        res = await fetch(
          `/api/safe-zones/${encodeURIComponent(trimmedUser)}/${encodeURIComponent(zone.zone_id)}`,
          { method: 'DELETE' }
        )
      } else {
        res = await fetch(
          `/api/safe-zones/${encodeURIComponent(trimmedUser)}/${encodeURIComponent(zone.zone_id)}`,
          {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ is_enabled: true }),
          }
        )
      }
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`)
      }
      setStatusMsg(zone.is_enabled ? `Paused "${zone.name}".` : `Enabled "${zone.name}".`)
      if (refreshSafeZones) {
        await refreshSafeZones(trimmedUser)
      }
    } catch (err) {
      setErrorMsg(`Unable to update zone status: ${err.message}`)
    } finally {
      setBusyZoneIds((prev) => {
        const next = new Set(prev)
        next.delete(zone.zone_id)
        return next
      })
    }
  }

  const handlePermanentDelete = async (zone) => {
    if (!canManageSafety || !zone?.zone_id || busyZoneIds.has(zone.zone_id)) return
    const trimmedUser = (userId || '').trim()
    if (!trimmedUser) return

    setBusyZoneIds((prev) => new Set(prev).add(zone.zone_id))
    setErrorMsg(null)
    setStatusMsg(null)
    try {
      const res = await fetch(
        `/api/safe-zones/${encodeURIComponent(trimmedUser)}/${encodeURIComponent(zone.zone_id)}?permanent=true`,
        { method: 'DELETE' }
      )
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`)
      }
      setConfirmDeleteId(null)
      if (editingZoneId === zone.zone_id) {
        closeForm()
      }
      setStatusMsg(`Deleted "${zone.name}".`)
      if (refreshSafeZones) {
        await refreshSafeZones(trimmedUser)
      }
    } catch (err) {
      setErrorMsg(`Unable to delete saved place: ${err.message}`)
    } finally {
      setBusyZoneIds((prev) => {
        const next = new Set(prev)
        next.delete(zone.zone_id)
        return next
      })
    }
  }

  const safeZoneList = Array.isArray(safeZones) ? safeZones : []
  const enabledCount = safeZoneList.filter((z) => z.is_enabled !== false).length

  return (
    <div className="panel saved-places-card" role="region" aria-label="Saved Places and Safe Zones">
      <div className="panel-header">
        <div className="saved-places-header-left">
          <h2 className="panel-title">🛡️ Saved Places &amp; Safe Zones</h2>
          <span className="badge-count">
            {enabledCount} active / {safeZoneList.length} total
          </span>
        </div>
        {canManageSafety && !formOpen && (
          <button
            type="button"
            className="btn-saved-place-add"
            disabled={!isConsented}
            onClick={openCreateForm}
          >
            + Add Place
          </button>
        )}
      </div>

      {!canManageSafety && (
        <div className="saved-places-readonly-note">
          View-only access: only a primary guardian can create, edit, enable, or delete saved places.
        </div>
      )}

      {consentPending ? (
        <div className="saved-places-readonly-note">Checking patient consent status...</div>
      ) : !isConsented && (
        <div className="saved-places-readonly-note">
          Patient consent is required before configuring or viewing saved places.{' '}
          {typeof onOpenConsentModal === 'function' && (
            <button type="button" className="btn-link-inline" onClick={onOpenConsentModal}>
              Manage Consent
            </button>
          )}
        </div>
      )}

      {errorMsg && <div className="alert-error-banner">{errorMsg}</div>}
      {statusMsg && <div className="saved-places-success-banner">{statusMsg}</div>}

      {/* Create / Edit Saved Place Form (Primary Guardian Only) */}
      {formOpen && canManageSafety && (
        <form className="saved-place-form" onSubmit={handleSubmit}>
          <div className="saved-place-form-header">
            <strong>{editingZoneId ? 'Edit Saved Place' : 'New Saved Place'}</strong>
            <button type="button" className="btn-saved-place-cancel" onClick={closeForm}>
              Cancel
            </button>
          </div>

          <div className="saved-place-form-grid">
            <label className="saved-place-field">
              <span>Place Name</span>
              <input
                type="text"
                maxLength={100}
                placeholder="e.g. Home Residence"
                value={formState.name}
                onChange={(e) => setFormState((prev) => ({ ...prev, name: e.target.value }))}
                required
              />
            </label>

            <label className="saved-place-field">
              <span>Category</span>
              <select
                value={formState.category}
                onChange={(e) => setFormState((prev) => ({ ...prev, category: e.target.value }))}
              >
                {SAFE_ZONE_CATEGORIES.map((cat) => (
                  <option key={cat.value} value={cat.value}>
                    {cat.icon} {cat.label}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <label className="saved-place-field">
            <span>Notes (Optional)</span>
            <input
              type="text"
              maxLength={500}
              placeholder="Entrance instructions or context"
              value={formState.description}
              onChange={(e) => setFormState((prev) => ({ ...prev, description: e.target.value }))}
            />
          </label>

          <div className="saved-place-geometry-row">
            <span className="saved-place-field-label">Boundary Shape:</span>
            <div className="saved-place-shape-tabs" role="group" aria-label="Safe zone boundary type">
              <button
                type="button"
                className={`saved-place-shape-btn ${formState.geometry_type === 'circle' ? 'active' : ''}`}
                onClick={() => {
                  setFormState((prev) => ({ ...prev, geometry_type: 'circle' }))
                  if (setZonePickerMode && zonePickerMode === 'polygon') setZonePickerMode('circle')
                }}
              >
                Circle
              </button>
              <button
                type="button"
                className={`saved-place-shape-btn ${formState.geometry_type === 'polygon' ? 'active' : ''}`}
                onClick={() => {
                  setFormState((prev) => ({ ...prev, geometry_type: 'polygon' }))
                  if (setZonePickerMode && zonePickerMode === 'circle') setZonePickerMode('polygon')
                }}
              >
                Polygon
              </button>
            </div>
          </div>

          {formState.geometry_type === 'circle' ? (
            <div className="saved-place-circle-fields">
              <div className="saved-place-form-grid">
                <label className="saved-place-field">
                  <span>Latitude</span>
                  <input
                    type="number"
                    step="0.000001"
                    min="-90"
                    max="90"
                    placeholder="e.g. 37.7749"
                    value={formState.center_lat}
                    onChange={(e) => setFormState((prev) => ({ ...prev, center_lat: e.target.value }))}
                    required
                  />
                </label>
                <label className="saved-place-field">
                  <span>Longitude</span>
                  <input
                    type="number"
                    step="0.000001"
                    min="-180"
                    max="180"
                    placeholder="e.g. -122.4194"
                    value={formState.center_lng}
                    onChange={(e) => setFormState((prev) => ({ ...prev, center_lng: e.target.value }))}
                    required
                  />
                </label>
              </div>

              <div className="saved-place-pick-actions">
                {hasMountedMap && setZonePickerMode && (
                  <button
                    type="button"
                    className={`saved-place-pick-btn ${zonePickerMode === 'circle' ? 'picking-active' : ''}`}
                    onClick={() => setZonePickerMode(zonePickerMode === 'circle' ? null : 'circle')}
                  >
                    {zonePickerMode === 'circle' ? 'Click Map to Set Center...' : '📌 Pick on Map'}
                  </button>
                )}
                {currentLocation?.lat != null && currentLocation?.lng != null && (
                  <button type="button" className="saved-place-pick-btn" onClick={handleUsePatientGps}>
                    🛰️ Use Current GPS
                  </button>
                )}
              </div>

              <label className="saved-place-field">
                <span>Safe Radius: {formState.radius_m || 0}m</span>
                <div className="saved-place-radius-row">
                  <input
                    type="range"
                    min="50"
                    max="2000"
                    step="25"
                    value={Math.min(2000, Math.max(50, Number(formState.radius_m) || 250))}
                    onChange={(e) => setFormState((prev) => ({ ...prev, radius_m: e.target.value }))}
                  />
                  <input
                    type="number"
                    min="1"
                    max="50000"
                    step="1"
                    className="saved-place-radius-num"
                    value={formState.radius_m}
                    onChange={(e) => setFormState((prev) => ({ ...prev, radius_m: e.target.value }))}
                  />
                </div>
              </label>
            </div>
          ) : (
            <div className="saved-place-polygon-fields">
              <div className="saved-place-pick-actions">
                {hasMountedMap && setZonePickerMode && (
                  <button
                    type="button"
                    className={`saved-place-pick-btn ${zonePickerMode === 'polygon' ? 'picking-active' : ''}`}
                    onClick={() => setZonePickerMode(zonePickerMode === 'polygon' ? null : 'polygon')}
                  >
                    {zonePickerMode === 'polygon' ? 'Click Map to Add Vertex...' : '📌 Pick Vertices on Map'}
                  </button>
                )}
                {currentLocation?.lat != null && currentLocation?.lng != null && (
                  <button type="button" className="saved-place-pick-btn" onClick={handleUsePatientGps}>
                    + Patient GPS Vertex
                  </button>
                )}
                <button
                  type="button"
                  className="saved-place-pick-btn"
                  disabled={formState.polygon_vertices.length === 0}
                  onClick={() =>
                    setFormState((prev) => ({
                      ...prev,
                      polygon_vertices: prev.polygon_vertices.slice(0, -1),
                    }))
                  }
                >
                  Undo Point
                </button>
                <button
                  type="button"
                  className="saved-place-pick-btn"
                  disabled={formState.polygon_vertices.length === 0}
                  onClick={() => setFormState((prev) => ({ ...prev, polygon_vertices: [] }))}
                >
                  Clear
                </button>
              </div>
              <div className="saved-place-vertex-summary">
                Vertices: <strong>{formState.polygon_vertices.length}</strong> (minimum 3)
                {formState.polygon_vertices.length > 0 && (
                  <div className="saved-place-vertex-list">
                    {formState.polygon_vertices.map((pt, idx) => (
                      <span key={idx} className="saved-place-vertex-chip">
                        #{idx + 1}: {Number(pt[0]).toFixed(5)}, {Number(pt[1]).toFixed(5)}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}

          <div className="saved-place-form-footer">
            <label className="saved-place-checkbox">
              <input
                type="checkbox"
                checked={Boolean(formState.is_enabled)}
                onChange={(e) => setFormState((prev) => ({ ...prev, is_enabled: e.target.checked }))}
              />
              <span>Monitoring enabled</span>
            </label>
            <button type="submit" className="btn btn-primary btn-sm" disabled={submitting}>
              {submitting ? 'Saving...' : editingZoneId ? 'Save Changes' : 'Create Safe Zone'}
            </button>
          </div>
        </form>
      )}

      {/* List of Saved Places */}
      {safeZoneList.length === 0 ? (
        <div className="saved-places-empty">
          No saved places configured yet for this patient.
        </div>
      ) : (
        <div className="saved-places-list">
          {safeZoneList.map((zone) => {
            const catMeta = getSafeZoneCategoryMeta(zone.category)
            const isEnabled = zone.is_enabled !== false
            const isBusy = busyZoneIds.has(zone.zone_id)
            const repCoord = getSafeZoneRepresentativeCoord(zone)
            const isConfirmingDel = confirmDeleteId === zone.zone_id

            return (
              <div
                key={zone.zone_id}
                className={`saved-place-item ${!isEnabled ? 'saved-place-disabled' : ''}`}
              >
                <div className="saved-place-item-top">
                  <div className="saved-place-title-wrap">
                    <span
                      className="saved-place-category-pill"
                      style={{
                        borderColor: `${catMeta.color}44`,
                        backgroundColor: `${catMeta.color}14`,
                        color: catMeta.color,
                      }}
                    >
                      {catMeta.icon} {catMeta.label}
                    </span>
                    <strong className="saved-place-name">{zone.name}</strong>
                  </div>
                  <span className={`saved-place-status-pill ${isEnabled ? 'status-active' : 'status-paused'}`}>
                    {isEnabled ? 'Active' : 'Paused'}
                  </span>
                </div>

                {zone.description && <div className="saved-place-desc">{zone.description}</div>}

                <div className="saved-place-meta-row">
                  <span>
                    {zone.geometry_type === 'polygon'
                      ? `Polygon · ${Array.isArray(zone.polygon_vertices) ? zone.polygon_vertices.length : 0} vertices`
                      : `Circle · ${zone.radius_m || 200}m radius`}
                  </span>
                  {repCoord && (
                    <span className="mono">
                      {repCoord[0].toFixed(4)}, {repCoord[1].toFixed(4)}
                    </span>
                  )}
                </div>

                <div className="saved-place-item-actions">
                  {repCoord && onFocusZone && (
                    <button
                      type="button"
                      className="saved-place-action-btn"
                      onClick={() => onFocusZone(repCoord)}
                    >
                      📍 Locate
                    </button>
                  )}

                  {canManageSafety && (
                    <>
                      <button
                        type="button"
                        className="saved-place-action-btn"
                        disabled={isBusy}
                        onClick={() => openEditForm(zone)}
                      >
                        Edit
                      </button>
                      <button
                        type="button"
                        className="saved-place-action-btn"
                        disabled={isBusy}
                        onClick={() => handleToggleEnabled(zone)}
                      >
                        {isEnabled ? 'Disable' : 'Enable'}
                      </button>
                      {isConfirmingDel ? (
                        <>
                          <button
                            type="button"
                            className="saved-place-action-btn btn-danger-confirm"
                            disabled={isBusy}
                            onClick={() => handlePermanentDelete(zone)}
                          >
                            Confirm Delete
                          </button>
                          <button
                            type="button"
                            className="saved-place-action-btn"
                            disabled={isBusy}
                            onClick={() => setConfirmDeleteId(null)}
                          >
                            Cancel
                          </button>
                        </>
                      ) : (
                        <button
                          type="button"
                          className="saved-place-action-btn btn-danger-subtle"
                          disabled={isBusy}
                          onClick={() => setConfirmDeleteId(zone.zone_id)}
                        >
                          Delete
                        </button>
                      )}
                    </>
                  )}
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
