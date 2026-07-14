import type {
  HandLandmarker,
  HandLandmarkerResult,
  NormalizedLandmark,
} from '@mediapipe/tasks-vision'

export interface ClientHandDetection {
  label: 'hand'
  confidence: number
  box: [number, number, number, number]
}

const DEFAULT_WASM_URL =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm'
const DEFAULT_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'

let landmarkerPromise: Promise<HandLandmarker> | null = null
let landmarkerInstance: HandLandmarker | null = null
let lastTimestamp = 0

const clamp = (value: number) => Math.min(1, Math.max(0, value))

function landmarksToBox(
  landmarks: NormalizedLandmark[],
): [number, number, number, number] | null {
  const points = landmarks.filter(
    (point) => Number.isFinite(point.x) && Number.isFinite(point.y),
  )
  if (points.length < 12) return null
  const xs = points.map((point) => point.x)
  const ys = points.map((point) => point.y)
  const x1 = Math.min(...xs)
  const y1 = Math.min(...ys)
  const x2 = Math.max(...xs)
  const y2 = Math.max(...ys)
  const size = Math.max(x2 - x1, y2 - y1)
  if (!Number.isFinite(size) || size <= 0.002) return null
  const padding = Math.max(0.012, size * 0.16)
  const box: [number, number, number, number] = [
    clamp(x1 - padding),
    clamp(y1 - padding),
    clamp(x2 + padding),
    clamp(y2 + padding),
  ]
  if (box[2] <= box[0] || box[3] <= box[1]) return null
  return box.map((value) => Math.round(value * 10000) / 10000) as typeof box
}

export function handLandmarksToDetections(
  result: Pick<HandLandmarkerResult, 'landmarks' | 'handedness'>,
): ClientHandDetection[] {
  return result.landmarks.slice(0, 2).flatMap((landmarks, index) => {
    const box = landmarksToBox(landmarks)
    if (!box) return []
    const rawScore = result.handedness[index]?.[0]?.score
    const confidence = Number.isFinite(rawScore)
      ? clamp(rawScore as number)
      : 0.8
    return [{
      label: 'hand' as const,
      confidence: Math.round(confidence * 1000) / 1000,
      box,
    }]
  })
}

async function getHandLandmarker(): Promise<HandLandmarker> {
  if (!landmarkerPromise) {
    const wasmUrl = import.meta.env.VITE_MEDIAPIPE_WASM_URL || DEFAULT_WASM_URL
    const modelUrl = import.meta.env.VITE_HAND_LANDMARKER_MODEL_URL || DEFAULT_MODEL_URL
    landmarkerPromise = import('@mediapipe/tasks-vision')
      .then(async ({ FilesetResolver, HandLandmarker }) => {
        const vision = await FilesetResolver.forVisionTasks(wasmUrl)
        return HandLandmarker.createFromOptions(vision, {
        baseOptions: { modelAssetPath: modelUrl },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
        })
      })
      .then((landmarker) => {
        landmarkerInstance = landmarker
        return landmarker
      })
      .catch((error) => {
        landmarkerPromise = null
        landmarkerInstance = null
        throw error
      })
  }
  return landmarkerPromise
}

/**
 * Run true 21-landmark hand localization on a live browser video frame.
 * Failure is non-fatal: the server-side pose detector remains the fallback.
 */
export async function detectBrowserHands(
  video: HTMLVideoElement,
): Promise<ClientHandDetection[]> {
  if (video.readyState < 2 || !video.videoWidth || !video.videoHeight) return []
  // Model/WASM startup can take a moment on the first camera open. Start that
  // work in the background so the core server tracking loop never waits for an
  // optional client capability.
  if (!landmarkerInstance) {
    void getHandLandmarker().catch(() => undefined)
    return []
  }
  try {
    const now = typeof performance === 'undefined' ? Date.now() : performance.now()
    const timestamp = Math.max(now, lastTimestamp + 0.01)
    lastTimestamp = timestamp
    return handLandmarksToDetections(landmarkerInstance.detectForVideo(video, timestamp))
  } catch {
    return []
  }
}
