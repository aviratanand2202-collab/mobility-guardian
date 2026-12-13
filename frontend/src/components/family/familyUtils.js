export const FAMILY_RELATIONSHIPS = [
  { value: 'mother', label: 'Mother' },
  { value: 'father', label: 'Father' },
  { value: 'parent', label: 'Parent' },
  { value: 'spouse', label: 'Spouse / Partner' },
  { value: 'child', label: 'Child' },
  { value: 'grandparent', label: 'Grandparent' },
  { value: 'sibling', label: 'Sibling' },
  { value: 'relative', label: 'Relative' },
  { value: 'family_member', label: 'Family Member' },
  { value: 'care_recipient', label: 'Care Recipient' },
  { value: 'other', label: 'Other' },
]

export function formatRelationshipLabel(relationship) {
  if (!relationship) return 'Family Member'
  const match = FAMILY_RELATIONSHIPS.find((r) => r.value === relationship)
  if (match) return match.label
  return String(relationship)
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase())
}

export function getRelationshipIcon(relationship) {
  const norm = (relationship || '').toLowerCase()
  if (norm.includes('mother')) return '👩'
  if (norm.includes('father')) return '👨'
  if (norm.includes('grandparent')) return '👵'
  if (norm.includes('spouse')) return '💑'
  if (norm.includes('child')) return '🧒'
  if (norm.includes('sibling')) return '🧑'
  if (norm.includes('relative')) return '🤝'
  return '❤️'
}

export function formatAccessRoleLabel(accessLevel) {
  return accessLevel === 'primary_guardian' ? 'Primary Guardian' : 'Secondary Caregiver'
}

export function formatRelativeActivity(timestamp, nowMs = Date.now()) {
  if (!timestamp) return 'No activity recorded'
  try {
    const parsed = new Date(timestamp).getTime()
    if (!Number.isFinite(parsed)) return 'No activity recorded'
    const diffSec = Math.max(0, Math.floor((nowMs - parsed) / 1000))
    if (diffSec < 60) return 'Just now'
    const diffMin = Math.floor(diffSec / 60)
    if (diffMin < 60) return `${diffMin}m ago`
    const diffHours = Math.floor(diffMin / 60)
    if (diffHours < 48) return `${diffHours}h ago`
    const diffDays = Math.floor(diffHours / 24)
    return `${diffDays}d ago`
  } catch {
    return 'No activity recorded'
  }
}

export function formatMonitoringStatus(member) {
  const status = member?.monitoring_status || 'NO_TELEMETRY'
  switch (status) {
    case 'CONSENT_REQUIRED':
      return {
        tone: 'consent',
        label:
          member?.consent_status === 'PENDING_END_USER'
            ? 'Awaiting Member Approval'
            : 'Consent Required',
        detail:
          member?.consent_status === 'PENDING_END_USER'
            ? 'Waiting for this family member to finish approving safety monitoring.'
            : 'Health, location, and alert details stay private until consent is set up.',
      }
    case 'LIVE':
      return {
        tone: 'live',
        label: 'Online Now',
        detail: 'Recent live check-in received within the active monitoring window.',
      }
    case 'SIGNAL_DELAYED':
      return {
        tone: 'stale',
        label: 'Signal Delayed',
        detail: 'Device has not checked in recently — showing last confirmed reading.',
      }
    case 'HISTORICAL_ONLY':
      return {
        tone: 'historical',
        label: 'Offline · Saved History',
        detail: 'Not streaming live right now. Latest check-in comes from saved records.',
      }
    case 'NO_TELEMETRY':
    default:
      return {
        tone: 'empty',
        label: 'No Readings Yet',
        detail: 'Consent is complete. Connect a wearable or start monitoring to receive updates.',
      }
  }
}

export function formatProvenanceTag(provenance) {
  switch (provenance) {
    case 'REAL_DEVICE':
      return { label: 'Live Device Signal', tone: 'device' }
    case 'SIMULATED':
      return { label: 'Practice Simulation', tone: 'sim' }
    case 'HISTORICAL_SAMPLE':
      return { label: 'Saved Sample Record', tone: 'sample' }
    default:
      return null
  }
}

export function formatPlainRiskSummary(member) {
  if (!member || member.protected_data_withheld) {
    return {
      tone: 'muted',
      label: 'Private Until Consented',
      detail: 'Protected by privacy consent controls.',
    }
  }
  const raw = String(member.risk_tier ?? '').trim().toUpperCase()
  if (raw === '3' || raw === 'RED' || raw === 'HIGH') {
    return {
      tone: 'high',
      label: 'Needs Immediate Check-In',
      detail: 'Elevated movement concern or safety alert detected.',
    }
  }
  if (raw === '2' || raw === 'YELLOW' || raw === 'AMBER' || raw === 'MEDIUM') {
    return {
      tone: 'elevated',
      label: 'Worth Checking In',
      detail: 'Unusual pace or route variation observed recently.',
    }
  }
  if (raw === '1' || raw === 'GREEN' || raw === 'LOW') {
    return {
      tone: 'calm',
      label: 'Looking Steady',
      detail: 'Recent movement looks consistent with usual patterns.',
    }
  }
  return {
    tone: 'muted',
    label: 'Awaiting First Update',
    detail: 'No movement check-ins recorded yet.',
  }
}

export function formatPlainAlertCopy(alert) {
  const zoneId = alert?.zone_id || ''
  if (zoneId === 'sos_emergency') {
    return {
      title: 'Emergency SOS Requested',
      description: 'Immediate direct check-in with this family member is recommended.',
      urgency: 'Urgent',
    }
  }
  if (zoneId.startsWith('zone_')) {
    return {
      title: 'Left a Designated Safe Place',
      description: 'Crossed outside one of their saved safe boundaries.',
      urgency: 'High Priority',
    }
  }
  if (zoneId === 'telemetry_silence') {
    return {
      title: 'Signal Connection Lost',
      description: 'No recent wearable updates arrived during active monitoring.',
      urgency: 'Attention Needed',
    }
  }
  if (zoneId === 'gps_degradation') {
    return {
      title: 'Location Signal Unclear',
      description: 'GPS reception is weak, so outdoor location may be approximate.',
      urgency: 'Check Signal',
    }
  }
  if (zoneId === 'group_separation') {
    return {
      title: 'Separated from Care Group',
      description: 'Stepped beyond the companion group proximity range.',
      urgency: 'Attention Needed',
    }
  }
  if (Number(alert?.alert_tier) === 3) {
    return {
      title: 'Unusual Movement Alert',
      description: 'Recent movement pattern changed noticeably from their typical routine.',
      urgency: 'High Priority',
    }
  }
  return {
    title: 'Safety Check Recommended',
    description: 'Elevated variation noticed in recent activity.',
    urgency: 'Heads Up',
  }
}
