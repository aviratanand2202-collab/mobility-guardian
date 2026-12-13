/**
 * Shared constants and role descriptions for Caregiver Roles & Multi-Member Groups (Batch A3).
 */

export const CARE_GROUP_TYPES = [
  { value: 'family', label: 'Family', icon: '👨‍👩‍👧‍👦' },
  { value: 'school_trip', label: 'School Trip', icon: '🚌' },
  { value: 'care_group', label: 'Care Group', icon: '👥' },
]

export const GROUP_MEMBER_ROLES = [
  { value: 'secondary_companion', label: 'Secondary Companion' },
  { value: 'primary_caregiver', label: 'Primary Caregiver' },
  { value: 'patient', label: 'Monitored Patient' },
]

export const CAREGIVER_ACCESS_DESCRIPTIONS = {
  primary_guardian:
    'Primary Guardian: Full safety management (safe zones, groups, caregiver assignments, consent, SOS & escalations).',
  secondary_caregiver:
    'Secondary Caregiver (Restricted): Read-only on saved places, groups, consent & roles; can acknowledge/dismiss alerts and receive escalations.',
  patient:
    'Monitored Patient (Self View): Read-only access to own telemetry, saved places, groups, and consent status; can trigger SOS.',
}

export function getCareGroupTypeMeta(groupType) {
  return CARE_GROUP_TYPES.find((t) => t.value === groupType) || CARE_GROUP_TYPES[2]
}
