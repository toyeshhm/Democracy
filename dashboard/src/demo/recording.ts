// The shape of public/recording/recording.json, written by scripts/record_demo.py,
// and the answers our two services gave while it was recorded.
import type { BackendStatus } from '../api'
import type { AppEvent, CameraState, Run, TrackedObject, Workflow } from '../types'

export interface Claim {
  event_type: string
  confidence: number
  detail: string | null
}

export interface RecordedClip {
  camera: CameraState
  video: string
  poster: string
  width: number
  height: number
  credit: { title: string; author: string; source_url: string; licence: string; licence_url: string }
  /** Tracker output on clip time, a few times a second. */
  frames: { t: number; tracks: TrackedObject[] }[]
  /** One per question to the vision model: what it claimed and what was kept. */
  checks: { t: number; claims: Claim[]; readable: boolean; kept: string[] }[]
  /** Event id to clip time. */
  event_times: Record<string, number>
}

export interface Recording {
  recorded_at: string
  mock: boolean
  reasoner: string
  detector: string
  requests: number
  clips: RecordedClip[]
  events: AppEvent[]
  runs: Run[]
  workflows: Workflow[]
  inventory: { sku: string; name: string; quantity: number }[]
  status: BackendStatus
}

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } })

/** Answer a request the way the services did. Anything that writes is refused. */
export function answerFrom(recording: Recording) {
  const reads: Record<string, unknown> = {
    '/health': { ok: true },
    '/status': recording.status,
    '/events': recording.events,
    '/runs': recording.runs,
    '/workflows': recording.workflows,
    '/inventory': recording.inventory,
    // Without the total, the console counts today's events itself. A recorded
    // total would read as "today" for ever.
    '/cameras': recording.clips.map(({ camera }) => ({ ...camera, events_emitted: undefined })),
  }
  return (path: string, method: string): Response => {
    const { pathname } = new URL(path, 'http://recording')
    if (method !== 'GET') return json({ detail: 'This is off in the recording.' }, 403)
    if (pathname in reads) return json(reads[pathname])
    const run = recording.runs.find(({ id }) => pathname === `/runs/${id}`)
    return run ? json(run) : json({ detail: 'This is not in the recording.' }, 404)
  }
}
