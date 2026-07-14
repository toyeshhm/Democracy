import { describe, expect, it } from 'vitest'
import type { TrackedObject } from '../types'
import {
  LIVE_TRACK_DISPLAY_OPTIONS,
  tracksToDetectionBoxes,
} from './DetectionOverlay'

function track(overrides: Partial<TrackedObject> = {}): TrackedObject {
  return {
    track_id: 'trk_1',
    label: 'person',
    confidence: 0.9,
    box: [0.1, 0.1, 0.5, 0.8],
    source: 'yolo',
    moving: true,
    speed: 0.1,
    direction: 'right',
    trail: [[0.2, 0.3], [0.3, 0.3]],
    ...overrides,
  }
}

describe('tracksToDetectionBoxes live focus', () => {
  it('keeps stationary people but hides stationary non-person objects', () => {
    const boxes = tracksToDetectionBoxes([
      track({ track_id: 'static', moving: false }),
      track({ track_id: 'static-bottle', label: 'bottle', moving: false, box: [0.6, 0.2, 0.8, 0.7] }),
      track({ track_id: 'moving', label: 'cell phone', box: [0.7, 0.2, 0.82, 0.5] }),
    ], LIVE_TRACK_DISPLAY_OPTIONS)

    expect(boxes.map((box) => box.trackId)).toEqual(['static', 'moving'])
    expect(boxes.every((box) => box.trail?.length === 0)).toBe(true)
  })

  it('keeps a stationary person and its moving hand as separate meaningful boxes', () => {
    const boxes = tracksToDetectionBoxes([
      track({ track_id: 'person', moving: false, box: [0.1, 0.05, 0.8, 0.95] }),
      track({
        track_id: 'hand',
        label: 'hand',
        source: 'pose',
        confidence: 0.41,
        box: [0.55, 0.25, 0.7, 0.45],
      }),
    ], LIVE_TRACK_DISPLAY_OPTIONS)

    expect(boxes).toHaveLength(2)
    expect(boxes.map((box) => box.label)).toEqual(['person', 'hand'])
  })

  it('prefers a similarly sized semantic box over its motion duplicate', () => {
    const boxes = tracksToDetectionBoxes([
      track({ track_id: 'bottle', label: 'bottle', box: [0.2, 0.2, 0.35, 0.6] }),
      track({
        track_id: 'bottle-motion',
        label: 'motion',
        source: 'motion',
        confidence: 0.75,
        box: [0.18, 0.18, 0.37, 0.62],
      }),
    ], LIVE_TRACK_DISPLAY_OPTIONS)

    expect(boxes).toHaveLength(1)
    expect(boxes[0].trackId).toBe('bottle')
    expect(boxes[0].label).toBe('bottle')
  })

  it('reserves person boxes before capping independent movement regions', () => {
    const tracks = Array.from({ length: 7 }, (_, index) => track({
      track_id: `motion-${index}`,
      label: 'motion',
      source: 'motion',
      confidence: 0.9 - index * 0.05,
      box: [index * 0.13, 0.1, index * 0.13 + 0.08, 0.2],
    }))

    tracks.push(track({
      track_id: 'stationary-person',
      moving: false,
      box: [0.82, 0.2, 0.98, 0.9],
    }))
    const boxes = tracksToDetectionBoxes(tracks, LIVE_TRACK_DISPLAY_OPTIONS)

    expect(boxes).toHaveLength(4)
    expect(boxes.map((box) => box.trackId)).toEqual([
      'stationary-person', 'motion-0', 'motion-1', 'motion-2',
    ])
  })

  it('uses provider-neutral hand metadata without requiring a YOLO source', () => {
    const boxes = tracksToDetectionBoxes([
      track({
        track_id: 'mediapipe-hand',
        label: 'hand',
        source: undefined,
        kind: 'hand',
        provider: 'mediapipe',
        state: 'confirmed',
        confidence: 0.41,
      }),
    ], LIVE_TRACK_DISPLAY_OPTIONS)

    expect(boxes).toHaveLength(1)
    expect(boxes[0]).toMatchObject({
      trackId: 'mediapipe-hand',
      kind: 'hand',
      provider: 'mediapipe',
      state: 'confirmed',
      moving: true,
    })
  })

  it('keeps a lost box for visual grace but no longer marks it as moving', () => {
    const boxes = tracksToDetectionBoxes([
      track({
        track_id: 'lost-phone',
        label: 'cell phone',
        source: undefined,
        kind: 'semantic',
        provider: 'rfdetr',
        state: 'lost',
        moving: true,
      }),
      track({
        track_id: 'tentative-phone',
        label: 'cell phone',
        state: 'tentative',
      }),
    ], LIVE_TRACK_DISPLAY_OPTIONS)

    expect(boxes).toHaveLength(1)
    expect(boxes[0]).toMatchObject({
      trackId: 'lost-phone',
      state: 'lost',
      moving: false,
    })
  })
})
