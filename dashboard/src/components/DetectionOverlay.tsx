import { useEffect, useState, type RefObject } from 'react'
import type { TrackedObject, TrackKind, TrackState } from '../types'

export interface DetectionBox {
  box: [number, number, number, number]
  label: string
  confidence: number
  trackId?: string
  moving?: boolean
  kind?: TrackKind
  provider?: string
  state?: TrackState
  /** Legacy detector source, retained for non-tracking callers. */
  source?: string
  speed?: number
  direction?: string
  trail?: Array<[number, number]>
}

export interface TrackDisplayOptions {
  maxBoxes?: number
  maxPeople?: number
  maxMoving?: number
  maxLost?: number
  minConfidence?: number
  minHandConfidence?: number
  /** @deprecated Use minHandConfidence. */
  minPoseConfidence?: number
  includeTrails?: boolean
  includeTentative?: boolean
  stationaryLabels?: string[]
}

export const LIVE_TRACK_DISPLAY_OPTIONS: TrackDisplayOptions = {
  maxBoxes: 6,
  maxPeople: 4,
  maxMoving: 3,
  maxLost: 2,
  minConfidence: 0.5,
  minHandConfidence: 0.35,
  includeTrails: false,
  includeTentative: false,
  stationaryLabels: ['person'],
}

type MediaElement = HTMLImageElement | HTMLVideoElement

const percent = (value: number) => `${Math.round(value * 10000) / 100}%`

const boxArea = ([x1, y1, x2, y2]: DetectionBox['box']) =>
  Math.max(0, x2 - x1) * Math.max(0, y2 - y1)

const boxIou = (a: DetectionBox['box'], b: DetectionBox['box']) => {
  const x1 = Math.max(a[0], b[0])
  const y1 = Math.max(a[1], b[1])
  const x2 = Math.min(a[2], b[2])
  const y2 = Math.min(a[3], b[3])
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1)
  if (!intersection) return 0
  return intersection / Math.max(boxArea(a) + boxArea(b) - intersection, Number.EPSILON)
}

const containsCenter = (outer: DetectionBox['box'], inner: DetectionBox['box']) => {
  const x = (inner[0] + inner[2]) / 2
  const y = (inner[1] + inner[3]) / 2
  return x >= outer[0] && x <= outer[2] && y >= outer[1] && y <= outer[3]
}

/** Normalize legacy detector names into the provider-neutral display contract. */
export function trackKind(track: Pick<TrackedObject, 'kind' | 'source' | 'label'>): TrackKind {
  if (track.kind === 'semantic' || track.kind === 'hand' || track.kind === 'motion') {
    return track.kind
  }
  const source = (track.source ?? '').trim().toLowerCase()
  const label = track.label.trim().toLowerCase()
  if (source === 'motion' || label === 'motion') return 'motion'
  if (source === 'pose' || source === 'mediapipe' || label === 'hand') return 'hand'
  return 'semantic'
}

const trackState = (track: Pick<TrackedObject, 'state'>): TrackState =>
  track.state === 'tentative' || track.state === 'lost' ? track.state : 'confirmed'

const sameDisplayTarget = (a: DetectionBox, b: DetectionBox) => {
  // Ultralytics already de-duplicates semantic detections. This fallback only
  // merges an older backend's raw motion box with the named non-person object
  // that explains it. A hand nested inside a person is meaningful part/whole
  // information and must remain two boxes.
  if (a.kind === b.kind) return false
  const motion = a.kind === 'motion' ? a : b.kind === 'motion' ? b : null
  const semantic = motion === a ? b : motion === b ? a : null
  if (!motion || !semantic || semantic.label === 'person') return false
  return boxIou(motion.box, semantic.box) >= 0.08 ||
    containsCenter(motion.box, semantic.box) ||
    containsCenter(semantic.box, motion.box)
}

function preferredBox(a: DetectionBox, b: DetectionBox): DetectionBox {
  if (a.kind === 'motion') return b
  if (b.kind === 'motion') return a
  return b.confidence > a.confidence ? b : a
}

export function tracksToDetectionBoxes(
  tracks: TrackedObject[],
  {
    maxBoxes = Number.POSITIVE_INFINITY,
    maxPeople = Number.POSITIVE_INFINITY,
    maxMoving = Number.POSITIVE_INFINITY,
    maxLost = Number.POSITIVE_INFINITY,
    minConfidence = 0,
    minHandConfidence,
    minPoseConfidence,
    includeTrails = true,
    includeTentative = false,
    stationaryLabels = [],
  }: TrackDisplayOptions = {},
): DetectionBox[] {
  const visibleWhileStill = new Set(stationaryLabels.map((label) => label.toLowerCase()))
  const normalized = tracks.flatMap((track) => {
    const normalizedLabel = track.label.trim().toLowerCase()
    const kind = trackKind(track)
    const state = trackState(track)
    if (state === 'tentative' && !includeTentative) return []
    // A tracker may return a lost track for a short grace period so its box does
    // not flicker. Lost tracks are visual continuity only, never active motion.
    const moving = state !== 'lost' && track.moving
    if (state !== 'lost' && !moving && !visibleWhileStill.has(normalizedLabel)) return []
    const handConfidence = minHandConfidence ?? minPoseConfidence ?? minConfidence
    const requiredConfidence = kind === 'hand' ? handConfidence : minConfidence
    if (!Number.isFinite(track.confidence) || track.confidence < requiredConfidence) return []
    if (
      track.box.length !== 4 ||
      !track.box.every(Number.isFinite)
    ) {
      return []
    }
    const box = track.box.map((value) => Math.min(1, Math.max(0, value))) as DetectionBox['box']
    if (box[2] <= box[0] || box[3] <= box[1]) return []
    const trail = (track.trail ?? [])
      .filter(
        (point): point is [number, number] =>
          point.length === 2 && point.every(Number.isFinite),
      )
      .map(([x, y]) => [
        Math.min(1, Math.max(0, x)),
        Math.min(1, Math.max(0, y)),
      ] as [number, number])
    return [{
      box,
      label: kind === 'motion' ? 'object' : normalizedLabel,
      confidence: Math.min(1, Math.max(0, track.confidence)),
      trackId: track.track_id,
      moving,
      kind,
      provider: track.provider ?? track.source,
      state,
      source: track.source,
      speed: track.speed,
      direction: track.direction,
      trail: includeTrails ? trail : [],
    }]
  })

  const selected: DetectionBox[] = []
  for (const candidate of normalized.sort((a, b) => {
    if (a.moving !== b.moving) return a.moving ? -1 : 1
    return b.confidence - a.confidence
  })) {
    const duplicateIndex = selected.findIndex((existing) => sameDisplayTarget(existing, candidate))
    if (duplicateIndex >= 0) {
      selected[duplicateIndex] = preferredBox(selected[duplicateIndex], candidate)
    } else {
      selected.push(candidate)
    }
  }
  const totalLimit = Math.max(0, maxBoxes)
  const people = selected
    .filter((box) => box.label === 'person')
    .sort((a, b) => {
      if ((a.state === 'lost') !== (b.state === 'lost')) return a.state === 'lost' ? 1 : -1
      return b.confidence - a.confidence
    })
    .slice(0, Math.min(maxPeople, totalLimit))
  const remaining = Math.max(0, totalLimit - people.length)
  const moving = selected
    .filter((box) => box.label !== 'person' && box.state !== 'lost' && box.moving)
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, Math.min(maxMoving, remaining))
  const lostRemaining = Math.max(0, remaining - moving.length)
  const lost = selected
    .filter((box) => box.label !== 'person' && box.state === 'lost')
    .sort((a, b) => b.confidence - a.confidence)
    .slice(0, Math.min(maxLost, lostRemaining))
  return [...people, ...moving, ...lost]
}

const displayLabel = (box: DetectionBox) => {
  const name = box.label === 'object'
    ? 'object'
    : box.label.replace(/_/g, ' ')
  const title = name.replace(/\b\w/g, (character) => character.toUpperCase())
  return box.moving ? `Moving ${title.toLowerCase()}` : title
}

export function DetectionOverlay({
  mediaRef,
  boxes,
  compact = false,
}: {
  mediaRef: RefObject<MediaElement | null>
  boxes: DetectionBox[]
  compact?: boolean
}) {
  const [rect, setRect] = useState({ left: 0, top: 0, width: 0, height: 0 })

  useEffect(() => {
    const media = mediaRef.current
    if (!media) return

    const measure = () => {
      const intrinsicWidth = media instanceof HTMLVideoElement ? media.videoWidth : media.naturalWidth
      const intrinsicHeight = media instanceof HTMLVideoElement ? media.videoHeight : media.naturalHeight
      if (!intrinsicWidth || !intrinsicHeight || !media.clientWidth || !media.clientHeight) return
      const scale = Math.min(media.clientWidth / intrinsicWidth, media.clientHeight / intrinsicHeight)
      const width = intrinsicWidth * scale
      const height = intrinsicHeight * scale
      setRect({
        left: media.offsetLeft + (media.clientWidth - width) / 2,
        top: media.offsetTop + (media.clientHeight - height) / 2,
        width,
        height,
      })
    }

    measure()
    media.addEventListener('load', measure)
    media.addEventListener('loadedmetadata', measure)
    media.addEventListener('resize', measure)
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure)
    observer?.observe(media)
    return () => {
      observer?.disconnect()
      media.removeEventListener('load', measure)
      media.removeEventListener('loadedmetadata', measure)
      media.removeEventListener('resize', measure)
    }
  }, [mediaRef])

  if (!boxes.length || rect.width <= 0) return null

  return (
    <div
      className="pointer-events-none absolute"
      style={rect}
      data-testid="live-detection-overlay"
      aria-hidden="true"
    >
      <svg
        className="pointer-events-none absolute inset-0 h-full w-full"
        viewBox="0 0 100 100"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        {boxes.map(({ trail, kind, state, trackId, label }, index) =>
          !compact && trail && trail.length > 1 ? (
            <polyline
              key={`trail-${trackId ?? `${label}-${index}`}`}
              points={trail.map(([x, y]) => `${x * 100},${y * 100}`).join(' ')}
              fill="none"
              stroke={state === 'lost' ? '#94a3b8' : kind === 'motion' ? '#fb923c' : '#22d3ee'}
              strokeWidth="0.8"
              strokeLinecap="round"
              strokeLinejoin="round"
              vectorEffect="non-scaling-stroke"
            />
          ) : null,
        )}
      </svg>
      {boxes.map(({ box: [x1, y1, x2, y2], label, confidence, trackId }, index) => (
        <div
          key={trackId ?? `${label}-${index}`}
          className={`absolute border-2 shadow-[0_0_0_1px_rgba(0,0,0,0.7)] ${
            boxes[index].state === 'lost'
              ? 'border-dashed border-slate-400 opacity-60'
              : boxes[index].kind === 'motion'
              ? 'border-orange-400'
              : boxes[index].moving
                ? 'border-cyan-400'
                : 'border-emerald-400'
          }`}
          style={{
            left: percent(x1),
            top: percent(y1),
            width: percent(x2 - x1),
            height: percent(y2 - y1),
          }}
          data-track-state={boxes[index].state ?? 'confirmed'}
        >
          <span className={`absolute -top-px left-0 -translate-y-full whitespace-nowrap rounded-t-sm px-1.5 py-0.5 text-[10px] font-semibold leading-none shadow-sm ${
            boxes[index].state === 'lost'
              ? 'bg-slate-400 text-slate-950'
              : boxes[index].kind === 'motion'
              ? 'bg-orange-400 text-orange-950'
              : boxes[index].moving
                ? 'bg-cyan-400 text-cyan-950'
                : 'bg-emerald-500 text-emerald-950'
          }`}>
            {compact ? displayLabel(boxes[index]) : (
              <>
                {label}{boxes[index].trackId ? ` ${boxes[index].trackId}` : ''}{' '}
                {Math.round(confidence * 100)}%
                {boxes[index].moving
                  ? ` · ${boxes[index].direction && boxes[index].direction !== 'stationary'
                    ? boxes[index].direction
                    : 'moving'}`
                  : ''}
                {boxes[index].moving && typeof boxes[index].speed === 'number'
                  ? ` · ${boxes[index].speed.toFixed(2)}/s`
                  : ''}
              </>
            )}
          </span>
        </div>
      ))}
    </div>
  )
}
