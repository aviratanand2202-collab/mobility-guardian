import React, { useEffect, useState } from 'react'
import PatientCareProfilePanel from './PatientCareProfilePanel'
import MedicationCarePanel from './MedicationCarePanel'
import DischargeTasksPanel from './DischargeTasksPanel'
import DailyCareLogPanel from './DailyCareLogPanel'

export default function ClinicianDashboard({
  userId,
  setUserId,
  assignedPatients = [],
}) {
  const [fhirDownloading, setFhirDownloading] = useState(false)
  const [fhirError, setFhirError] = useState(null)
  const [fhirSuccess, setFhirSuccess] = useState(null)

  const trimmedUser = (userId || '').trim()
  const activeAssignment =
    assignedPatients.find((p) => p.patient_id === trimmedUser) || assignedPatients[0] || null

  useEffect(() => {
    if (!trimmedUser && activeAssignment?.patient_id && typeof setUserId === 'function') {
      setUserId(activeAssignment.patient_id)
    }
  }, [trimmedUser, activeAssignment, setUserId])

  const canWriteClinical = Boolean(activeAssignment?.can_write_clinical)
  const canAuthorPlans = Boolean(activeAssignment?.can_author_plans)

  const handleExportFhir = async () => {
    if (!trimmedUser || fhirDownloading) return
    setFhirDownloading(true)
    setFhirError(null)
    setFhirSuccess(null)
    try {
      const res = await fetch(`/api/care/fhir/export/${encodeURIComponent(trimmedUser)}`)
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(data.detail || `HTTP ${res.status}`)
      }
      setFhirSuccess(
        `FHIR R4 Bundle generated (${Array.isArray(data.entry) ? data.entry.length : 0} resources).`
      )
    } catch (err) {
      setFhirError(`Unable to export FHIR bundle: ${err.message}`)
    } finally {
      setFhirDownloading(false)
    }
  }

  return (
    <div className="clinician-dashboard" role="main" aria-label="Clinician Patient Care Workspace">
      <div className="panel" style={{ marginBottom: '14px' }}>
        <div className="panel-header">
          <div>
            <h1 className="panel-title">🩺 Clinician Care Workspace</h1>
            <p className="panel-subtitle" style={{ margin: 0, fontSize: '12px', color: '#64748b' }}>
              Scoped clinical records, care plans, discharge instructions, and medication reconciliation.
              Family administration, device provisioning, and consent controls remain restricted to guardians.
            </p>
          </div>
          {trimmedUser && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              disabled={fhirDownloading}
              onClick={handleExportFhir}
            >
              {fhirDownloading ? 'Exporting...' : 'Export FHIR R4 Bundle'}
            </button>
          )}
        </div>

        {fhirSuccess && <div className="saved-places-success-banner">{fhirSuccess}</div>}
        {fhirError && <div className="alert-error-banner" role="alert">{fhirError}</div>}

        {assignedPatients.length === 0 ? (
          <div className="daily-empty-sub" style={{ marginTop: '8px' }}>
            No patients are currently assigned to this clinician account. Ask a primary guardian or administrator to grant clinician access.
          </div>
        ) : (
          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', marginTop: '10px', alignItems: 'center' }}>
            <strong style={{ fontSize: '13px' }}>Assigned Patient:</strong>
            <select
              aria-label="Select assigned patient"
              value={trimmedUser}
              onChange={(e) => setUserId(e.target.value)}
            >
              {assignedPatients.map((p) => (
                <option key={p.patient_id} value={p.patient_id}>
                  {p.display_name || p.patient_id} ({p.patient_id})
                </option>
              ))}
            </select>
            <span style={{ fontSize: '12px', color: '#475569' }}>
              Permissions: {activeAssignment?.can_read_medical ? 'Read Medical' : ''}
              {canWriteClinical ? ' · Write Clinical' : ''}
              {canAuthorPlans ? ' · Author Plans' : ''}
              {activeAssignment?.can_read_emergency ? ' · Read Emergency' : ''}
            </span>
          </div>
        )}
      </div>

      {trimmedUser && (
        <div style={{ display: 'grid', gap: '14px' }}>
          <PatientCareProfilePanel
            userId={trimmedUser}
            userRole="clinician"
            canManageSafety={canWriteClinical}
          />
          <MedicationCarePanel
            userId={trimmedUser}
            userRole="clinician"
            canManageSafety={canAuthorPlans}
          />
          <DischargeTasksPanel
            userId={trimmedUser}
            userRole="clinician"
            canManageSafety={canAuthorPlans}
          />
          <DailyCareLogPanel
            userId={trimmedUser}
            userRole="clinician"
          />
        </div>
      )}
    </div>
  )
}
