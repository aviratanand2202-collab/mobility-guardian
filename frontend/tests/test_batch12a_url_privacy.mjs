/**
 * Batch 12A Frontend Privacy Guardrail Tests
 *
 * Ensures no frontend source file passes GPS coordinates (patient_lat, patient_lng,
 * lat, lng) in URL query strings, and verifies TrustedCompanionPanel polls
 * /api/companion/sessions/active/{patientId} without coordinate parameters.
 */
import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const __filename = fileURLToPath(import.meta.url)
const __dirname = path.dirname(__filename)
const srcDir = path.resolve(__dirname, '../src')

function collectSourceFiles(dir) {
  const files = []
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) {
      files.push(...collectSourceFiles(full))
    } else if (/\.(jsx?|tsx?)$/.test(entry.name)) {
      files.push(full)
    }
  }
  return files
}

test('No frontend source file sends patient_lat or patient_lng in URLs or query strings', () => {
  const files = collectSourceFiles(srcDir)
  assert.ok(files.length > 0, 'Expected frontend source files to inspect')

  for (const file of files) {
    const code = fs.readFileSync(file, 'utf8')
    const rel = path.relative(srcDir, file)
    assert.doesNotMatch(
      code,
      /[?&](patient_lat|patient_lng)=/,
      `${rel} must never append patient_lat/patient_lng as URL query parameters`,
    )
    assert.doesNotMatch(
      code,
      /\/api\/[^\n`'"]*[?&](lat|lng)=/,
      `${rel} must never append raw lat/lng query parameters to /api/ URLs`,
    )
  }
})

test('TrustedCompanionPanel polls active companion session using path patient ID only', () => {
  const panelPath = path.resolve(srcDir, 'components/companion/TrustedCompanionPanel.jsx')
  const code = fs.readFileSync(panelPath, 'utf8')

  assert.match(
    code,
    /const url = `\/api\/companion\/sessions\/active\/\$\{encodeURIComponent\(trimmed\)\}`/,
    'TrustedCompanionPanel must poll /api/companion/sessions/active/{patientId} without query parameters',
  )
  assert.doesNotMatch(
    code,
    /patient_lat|patient_lng/,
    'TrustedCompanionPanel must not reference patient_lat or patient_lng query params',
  )
})
