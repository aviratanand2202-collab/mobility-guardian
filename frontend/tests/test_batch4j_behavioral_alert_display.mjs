/**
 * Batch 4J Regression Tests: Frontend Behavioral Escalation & Auto-Resolution Display Integrity.
 *
 * Run with: node frontend/tests/test_batch4j_behavioral_alert_display.mjs
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)

const appSrc = fs.readFileSync(path.resolve(__dirname, '../src/App.jsx'), 'utf8')
const panelSrc = fs.readFileSync(path.resolve(__dirname, '../src/components/AlertPanel.jsx'), 'utf8')
const dashSrc = fs.readFileSync(
  path.resolve(__dirname, '../src/components/caregiver/CaregiverDashboard.jsx'),
  'utf8'
)

test('AlertPanel renders accurate Auto-Resolved label per alert zone_id without conflating behavioral with group separation', () => {
  assert.match(panelSrc, /Auto-Resolved \(Movement Normalized\)/)
  assert.match(panelSrc, /Auto-Resolved \(Looping Resolved\)/)
  assert.match(panelSrc, /Auto-Resolved \(Safe Zone Re-entered\)/)
  assert.match(panelSrc, /Auto-Resolved \(Group Reunited\)/)
})

test('CaregiverDashboard handles AUTO_RESOLVED status pill and behavioral recovery footer text', () => {
  assert.match(dashSrc, /const isAutoResolved = alert\.status === 'AUTO_RESOLVED'/)
  assert.match(dashSrc, /isAutoResolved\s*\?\s*'✓ Auto-Resolved'/)
  assert.match(dashSrc, /Auto-Resolved \(Movement Normalized\)/)
})

test('App.jsx fetchAlerts merge lets persisted AUTO_RESOLVED / DISMISSED_SAFE supersede stale PENDING entries', () => {
  assert.match(appSrc, /existing\.isOptimistic \|\| \(existingNewer && persisted\.status === 'PENDING'\)/)

  // Verify behavioral equivalence of the updated merge rule
  function mergeAlerts(prev, data) {
    const alertMap = new Map()
    for (const alert of data) alertMap.set(alert.alert_id, alert)
    for (const existing of prev) {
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
            ...persisted,
          })
        }
      } else {
        alertMap.set(existing.alert_id, existing)
      }
    }
    return Array.from(alertMap.values()).sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp))
  }

  // Case 1: Server transitioned PENDING -> AUTO_RESOLVED while prev still had stale PENDING
  const res1 = mergeAlerts(
    [{ alert_id: 'a1', status: 'PENDING', zone_id: 'behavioral_escalation', timestamp: '2026-11-01T10:02:00Z' }],
    [{ alert_id: 'a1', status: 'AUTO_RESOLVED', zone_id: 'behavioral_escalation', timestamp: '2026-11-01T10:04:00Z' }]
  )
  assert.equal(res1[0].status, 'AUTO_RESOLVED')

  // Case 2: Both PENDING, WS had newer timestamp
  const res2 = mergeAlerts(
    [{ alert_id: 'a1', status: 'PENDING', timestamp: '2026-11-01T10:00:05Z' }],
    [{ alert_id: 'a1', status: 'PENDING', timestamp: '2026-11-01T10:00:00Z' }]
  )
  assert.equal(res2[0].timestamp, '2026-11-01T10:00:05Z')

  // Case 3: In-flight optimistic dismiss preserved until dismiss call completes
  const res3 = mergeAlerts(
    [{ alert_id: 'a1', status: 'DISMISSED_SAFE', isOptimistic: true, timestamp: '2026-11-01T10:00:00Z' }],
    [{ alert_id: 'a1', status: 'PENDING', timestamp: '2026-11-01T10:00:00Z' }]
  )
  assert.equal(res3[0].status, 'DISMISSED_SAFE')
})
