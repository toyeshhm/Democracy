import { describe, expect, it } from 'vitest'
import type { NormalizedLandmark } from '@mediapipe/tasks-vision'
import { handLandmarksToDetections } from './handLandmarker'

const point = (x: number, y: number): NormalizedLandmark => ({
  x,
  y,
  z: 0,
  visibility: 1,
})

describe('handLandmarksToDetections', () => {
  it('builds one padded normalized box from 21 landmarks', () => {
    const landmarks = Array.from({ length: 21 }, (_, index) =>
      point(0.4 + (index % 5) * 0.02, 0.3 + Math.floor(index / 5) * 0.025),
    )

    const detections = handLandmarksToDetections({
      landmarks: [landmarks],
      handedness: [[{ score: 0.93, categoryName: 'Right', displayName: '', index: 0 }]],
    })

    expect(detections).toHaveLength(1)
    expect(detections[0].label).toBe('hand')
    expect(detections[0].confidence).toBe(0.93)
    expect(detections[0].box[0]).toBeLessThan(0.4)
    expect(detections[0].box[2]).toBeGreaterThan(0.48)
    expect(detections[0].box.every((value) => value >= 0 && value <= 1)).toBe(true)
  })

  it('drops incomplete landmark groups instead of inventing a hand box', () => {
    expect(handLandmarksToDetections({
      landmarks: [[point(0.5, 0.5)]],
      handedness: [[]],
    })).toEqual([])
  })
})
