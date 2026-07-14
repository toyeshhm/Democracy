import { describe, expect, it, vi } from 'vitest'
import type { AppEvent } from './types'
import {
  isBackendCameraId,
  loadPersistedState,
  mergeObservationEvents,
  observationDisplayLabel,
} from './store'

function observation(
  timestamp: string,
  phase: 'started' | 'updated' | 'ended',
  labels: Record<string, number> = { hand: 1 },
): AppEvent {
  return {
    event_id: `${phase}-${timestamp}`,
    event_type: 'movement_detected',
    timestamp,
    confidence: 0.9,
    location: 'local_camera',
    payload: {
      observation_only: true,
      observation_key: 'obs-camera-movement',
      phase,
      labels,
    },
  }
}

describe('isBackendCameraId', () => {
  it('identifies ephemeral backend camera IDs without matching seeded cameras', () => {
    expect(isBackendCameraId('cam_08f7452f')).toBe(true)
    expect(isBackendCameraId('cam_lobby')).toBe(false)
    expect(isBackendCameraId('cam_local_custom')).toBe(false)
  })
})

describe('live event persistence', () => {
  it('does not hydrate stale event rows from browser storage', () => {
    const values = new Map<string, string>()
    vi.stubGlobal('localStorage', {
      getItem: (key: string) => values.get(key) ?? null,
      setItem: (key: string, value: string) => values.set(key, value),
      clear: () => values.clear(),
      removeItem: (key: string) => values.delete(key),
    })
    localStorage.setItem('democracy.state.v2', JSON.stringify({
      events: [{
        event_id: 'evt_seeded',
        event_type: 'item_removed_from_shelf',
        timestamp: '2026-07-13T10:00:00Z',
        confidence: 0.99,
        location: 'local_camera',
        payload: { detail: 'seeded browser row' },
      }],
    }))

    expect(loadPersistedState().events).toEqual([])
    vi.unstubAllGlobals()
  })
})

describe('observation lifecycle', () => {
  it('updates one keyed row and removes it when a newer ended phase arrives', () => {
    const started = observation('2026-07-13T10:00:00Z', 'started')
    const updated = observation('2026-07-13T10:00:02Z', 'updated', { hand: 1, 'cell_phone': 1 })
    const olderEnd = observation('2026-07-13T10:00:01Z', 'ended')
    const ended = observation('2026-07-13T10:00:03Z', 'ended')

    expect(mergeObservationEvents([started], [updated, olderEnd])).toEqual([updated])
    expect(mergeObservationEvents([updated], [ended])).toEqual([])
  })

  it('creates concise object-aware labels', () => {
    expect(observationDisplayLabel(observation(
      '2026-07-13T10:00:00Z',
      'started',
      { person: 2 },
    ))).toBe('2 people moving')
    expect(observationDisplayLabel(observation(
      '2026-07-13T10:00:00Z',
      'updated',
      { motion: 1 },
    ))).toBe('Movement detected')
  })
})
