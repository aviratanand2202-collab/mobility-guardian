/**
 * Pure formatting and local-date/timezone helpers for Daily Movement Summary UI.
 */

export const COMMON_TIMEZONES = [
  'UTC',
  'America/New_York',
  'America/Chicago',
  'America/Denver',
  'America/Los_Angeles',
  'Europe/London',
  'Asia/Kolkata',
]

export function getDefaultLocalDate(tzName) {
  try {
    const parts = new Intl.DateTimeFormat('en-CA', {
      timeZone: tzName || 'UTC',
      year: 'numeric',
      month: '2-digit',
      day: '2-digit',
    }).formatToParts(new Date())
    const y = parts.find((p) => p.type === 'year')?.value
    const m = parts.find((p) => p.type === 'month')?.value
    const d = parts.find((p) => p.type === 'day')?.value
    if (y && m && d) return `${y}-${m}-${d}`
  } catch {
    // Fall back safely to UTC ISO date
  }
  return new Date().toISOString().slice(0, 10)
}

export function getDefaultBrowserTimezone() {
  try {
    const tz = Intl.DateTimeFormat().resolvedOptions().timeZone
    if (tz && typeof tz === 'string') return tz
  } catch {
    // Ignore Intl unavailability
  }
  return 'UTC'
}

export function formatSummaryDistance(meters) {
  if (meters == null || !Number.isFinite(Number(meters))) return 'Unavailable'
  const m = Number(meters)
  if (m >= 1000) return `${(m / 1000).toFixed(2)} km`
  return `${Math.round(m)} m`
}

export function formatSummaryDuration(seconds) {
  if (seconds == null || !Number.isFinite(Number(seconds))) return 'Unverified'
  const totalSec = Math.max(0, Math.round(Number(seconds)))
  if (totalSec < 60) return `${totalSec}s`
  const mins = Math.floor(totalSec / 60)
  if (mins < 60) return `${mins}m`
  const hrs = Math.floor(mins / 60)
  const remMins = mins % 60
  return remMins > 0 ? `${hrs}h ${remMins}m` : `${hrs}h`
}
