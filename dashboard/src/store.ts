import { useCallback, useEffect, useRef, useState } from 'react'
import type {
  AppEvent,
  Camera,
  CameraPayload,
  CameraSource,
  CameraState,
  EventType,
  Integration,
  Run,
  RunStep,
  Workflow,
  TestWorkflowInput,
} from './types'
import {
  api,
  createCamera,
  deleteCamera as apiDeleteCamera,
  ApiError,
  listCameras,
  pauseCamera as apiPauseCamera,
  resumeCamera as apiResumeCamera,
} from './api'
import { integrationCatalog } from './integrations'

const KEY = 'democracy.state.v2'
const TESTING_SESSION_KEY = 'democracy.testing.session.v1'

interface PersistedState {
  cameras: Camera[]
  integrations: Integration[]
  events: AppEvent[]
  workflows: Workflow[]
  testingRuns: Run[]
  testingRun: TestingRunState | null
}

interface TestingRunState {
  id: string
  running: boolean
  kind: 'image' | 'video'
  fileName: string
  startedAt: string
  zone?: string
  error?: string
}

type TestingResult = unknown
type TestingCompletion = {
  id?: string
  error?: string
  payload?: Record<string, unknown> | null
  detectedEvents?: AppEvent[]
  zone?: string
  runIds?: string[]
}

const LOCAL_RUN_KEEP_LIMIT = 20
const SAFE_TESTING_RUN_LIMIT = 50
const OBSERVATION_KEEP_LIMIT = 50

export function eventIdentity(event: AppEvent): string {
  return typeof event.payload?.observation_key === 'string' && event.payload.observation_key
    ? event.payload.observation_key
    : event.event_id
}

function eventTime(event: AppEvent): number {
  const parsed = Date.parse(event.timestamp)
  return Number.isNaN(parsed) ? 0 : parsed
}

/**
 * Merge ephemeral observation lifecycle updates. `ended` is a removal signal,
 * not a row to retain, and an older response must not rewind a newer row.
 */
export function mergeObservationEvents(
  current: AppEvent[],
  incoming: AppEvent[],
  limit = OBSERVATION_KEEP_LIMIT,
): AppEvent[] {
  const byKey = new Map<string, AppEvent>()
  for (const event of current) {
    if (event.payload?.phase !== 'ended') byKey.set(eventIdentity(event), event)
  }
  for (const event of incoming) {
    const key = eventIdentity(event)
    const previous = byKey.get(key)
    if (previous && eventTime(event) < eventTime(previous)) continue
    if (event.payload?.phase === 'ended') {
      byKey.delete(key)
    } else {
      byKey.set(key, event)
    }
  }
  return [...byKey.values()]
    .sort((a, b) => eventTime(b) - eventTime(a))
    .slice(0, Math.max(0, limit))
}

const pluralLabel = (label: string, count: number) => {
  const normalized = label.replace(/[_-]+/g, ' ').trim().toLowerCase()
  if (count === 1) return normalized
  if (normalized === 'person') return 'people'
  if (normalized.endsWith('s')) return normalized
  return `${normalized}s`
}

/** Concise object-aware copy for live observation rows and badges. */
export function observationDisplayLabel(event: AppEvent): string | null {
  const rawLabels = event.payload?.labels
  if (!rawLabels || typeof rawLabels !== 'object') return null
  const labels = Object.entries(rawLabels)
    .flatMap(([label, rawCount]) => {
      const count = Number(rawCount)
      return Number.isFinite(count) && count > 0
        ? [{ label: pluralLabel(label, count), count: Math.round(count) }]
        : []
    })
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label))
  if (!labels.length) return null
  if (
    event.event_type === 'movement_detected' &&
    labels.every(({ label }) => label === 'motion' || label === 'motions')
  ) {
    return 'Movement detected'
  }
  const parts = labels.slice(0, 2).map(({ label, count }) =>
    count === 1 ? label : `${count} ${label}`,
  )
  const extra = labels.length > 2 ? ` +${labels.length - 2}` : ''
  const subject = `${parts.join(' and ')}${extra}`
  const title = subject.charAt(0).toUpperCase() + subject.slice(1)
  if (event.event_type === 'movement_detected') return `${title} moving`
  if (event.event_type === 'objects_detected') return `${title} visible`
  return title
}

export function loadPersistedState(): PersistedState {
  try {
    const raw = localStorage.getItem(KEY)
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<PersistedState>
      const hydrated = { ...blank(), ...parsed } as PersistedState
      const testingRuns = normalizeTestingRuns(hydrated.testingRuns)
      const testingRun = normalizeTestingRun(hydrated.testingRun)
      return {
        ...hydrated,
        integrations: integrationCatalog,
        workflows: hydrated.workflows,
        testingRuns,
        testingRun,
        // The live event feed is backend-authoritative. Never resurrect event
        // rows from browser storage while the API is loading or offline.
        events: [],
        cameras: rebuildEventsToday(hydrated.cameras, []),
      }
    }
  } catch {
    /* ignore corrupt state */
  }
  return blank()
}

function blank(): PersistedState {
  return {
    cameras: [],
    integrations: integrationCatalog,
    events: [],
    workflows: [],
    testingRuns: [],
    testingRun: null,
  }
}

// Small non-crypto id. Suffix keeps ids unique within a render tick.
let seq = 0
const uid = (p: string) => `${p}_${Date.now().toString(36)}${(seq++).toString(36)}`
const DAY_MS = 24 * 60 * 60 * 1000

// CameraRegistry IDs are process-local and disappear whenever perception
// restarts. This exact shape identifies backend-managed camera records.
export function isBackendCameraId(id: string): boolean {
  return /^cam_[0-9a-f]{8}$/.test(id)
}

function rebuildEventsToday(cameras: Camera[], events: AppEvent[]) {
  const cutoff = Date.now() - DAY_MS
  const counts = new Map<string, number>()

  for (const e of events) {
    const ts = Date.parse(e.timestamp)
    if (Number.isNaN(ts) || ts < cutoff) continue
    counts.set(e.location, (counts.get(e.location) ?? 0) + 1)
  }

  return cameras.map((camera) =>
    // Backend-managed cameras get their count from mergeCameraStates (the
    // backend's events_emitted is the single source of truth); only recompute
    // for local/mock cameras.
    camera.events_emitted !== undefined
      ? camera
      : { ...camera, eventsToday: counts.get(camera.zone) ?? 0 },
  )
}

function normalizeTestingRun(input: unknown): TestingRunState | null {
  if (!input || typeof input !== 'object') return null
  const candidate = input as Partial<TestingRunState>
  if (
    typeof candidate.id !== 'string' ||
    typeof candidate.startedAt !== 'string' ||
    !candidate.id ||
    !candidate.startedAt
  ) {
    return null
  }
  if (candidate.running !== true && candidate.running !== false) return null
  if (candidate.kind !== 'image' && candidate.kind !== 'video') return null
  if (typeof candidate.fileName !== 'string' || !candidate.fileName) return null
  return {
    ...candidate,
    // A fresh page load can never have a genuinely in-flight request left
    // over from before — that JS context is gone. Without this, a reload
    // mid-request (or a dev-server HMR reload) permanently freezes the UI on
    // "calling the vision model…" since nothing will ever resolve it.
    running: false,
    zone: candidate.zone || '',
  } as TestingRunState
}

function normalizeRun(input: unknown): Run | null {
  if (!input || typeof input !== 'object') return null
  const candidate = input as Partial<Run>
  if (!candidate.event || typeof candidate.event !== 'object') return null
  const event = candidate.event as Partial<AppEvent>
  if (
    typeof candidate.id !== 'string' ||
    typeof candidate.workflow_id !== 'string' ||
    typeof candidate.status !== 'string' ||
    typeof event.event_id !== 'string' ||
    typeof event.event_type !== 'string' ||
    typeof event.timestamp !== 'string' ||
    typeof event.location !== 'string' ||
    typeof event.confidence !== 'number' ||
    !Array.isArray(candidate.steps)
  ) {
    return null
  }
  return candidate as Run
}

function normalizeTestingRuns(input: unknown): Run[] {
  if (!Array.isArray(input)) return []
  return input
    .map(normalizeRun)
    .filter((run): run is Run => run !== null)
    .sort((a, b) => {
      const ta = new Date(a.started_at ?? a.event.timestamp).getTime()
      const tb = new Date(b.started_at ?? b.event.timestamp).getTime()
      return tb - ta
    })
    .slice(0, SAFE_TESTING_RUN_LIMIT)
}

// What the "Connect camera" dialog collects, before an id/status is assigned.
export interface NewCamera {
  name: string
  zone: string
  source: CameraSource
  url?: string
  fps: number
  detects: EventType[]
  // Route through the go2rtc gateway (perception backend). Omitted → unchanged.
  use_gateway?: boolean
}

// The perception service samples rtsp/hls by URL. Webcam uses an optional
// device index; window/screen use their complete source spec via `url`.
function sourceString(c: NewCamera): string {
  return ((c.source === 'rtsp' || c.source === 'hls' || c.source === 'webcam' || c.source === 'screen' || c.source === 'window') && c.url)
    ? c.url
    : c.source
}

// Map a backend CameraState onto a dashboard Camera, preserving the UI-only
// `source`/`url` (the backend collapses these into one free-form string).
function backendToCamera(st: CameraState, source: CameraSource, url?: string): Camera {
  return {
    id: st.id,
    name: st.name,
    zone: st.zone,
    source,
    url,
    status: st.status,
    fps: st.fps,
    detects: st.events ?? [],
    eventsToday: st.events_emitted ?? 0,
    last_frame_at: st.last_frame_at ?? null,
    frames_sampled: st.frames_sampled,
    events_emitted: st.events_emitted,
    error: st.error ?? null,
    origin: st.origin ?? null,
  }
}

/** `persist: false` neither reads nor writes this browser's saved state. */
export function useStore({ persist = true }: { persist?: boolean } = {}) {
  const initialState = persist ? loadPersistedState() : blank()
  const [state, setState] = useState<PersistedState>(initialState)
  // null = unknown, true/false = last known backend reachability.
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null)
  const [testingRuns, setTestingRuns] = useState<Run[]>(() => initialState.testingRuns)
  const [runs, setRuns] = useState<Run[]>([])
  const [observations, setObservations] = useState<AppEvent[]>([])
  const [testingRun, setTestingRun] = useState<TestingRunState | null>(
    () => initialState.testingRun,
  )
  const [testingError, setTestingError] = useState<string | null>(null)
  const [testingResult, setTestingResult] = useState<TestingResult | null>(null)
  const [testingFile, setTestingFile] = useState<File | null>(null)
  const stateRef = useRef(state)
  stateRef.current = state
  const backendRef = useRef(backendOnline)
  backendRef.current = backendOnline

  useEffect(() => {
    if (!persist) return
    try {
      localStorage.setItem(
        KEY,
        JSON.stringify({
          ...state,
          // Events are durable in automation/data.db and are reloaded from
          // GET /events. Persisting a browser copy creates stale/seed-like rows.
          events: [],
          testingRuns,
          testingRun,
        }),
      )
    } catch {
      /* quota / private mode — non-fatal */
    }
  }, [persist, state, testingRuns, testingRun])

  const markBackend = useCallback((online: boolean) => {
    if (backendRef.current !== online) setBackendOnline(online)
  }, [])

  const mergeRuns = useCallback((backendRuns: Run[], localRuns: Run[]) => {
    const remoteIds = new Set(backendRuns.map((run) => run.id))
    const merged = [...backendRuns, ...localRuns.filter((r) => !remoteIds.has(r.id))]
    return merged
      .sort((a, b) => {
        const ta = new Date(a.started_at ?? a.event.timestamp).getTime()
        const tb = new Date(b.started_at ?? b.event.timestamp).getTime()
        return tb - ta
      })
      .slice(0, 50)
  }, [])

  const buildTestingRunCard = useCallback(
    ({
      runId,
      kind,
      fileName,
      zone,
    }: {
      runId: string
      kind: 'image' | 'video'
      fileName: string
      zone?: string
    }) => {
      const startedAt = new Date().toISOString()
      const eventType = 'testing_started'
      return {
        id: runId,
        workflow_id: 'perception_test',
        workflow_name: 'Perception test',
        event: {
          event_id: uid('evt'),
          event_type: eventType,
          timestamp: startedAt,
          confidence: 1,
          location: zone || '',
          payload: {
            file: fileName,
            kind,
          },
        },
        status: 'running' as const,
        started_at: startedAt,
        steps: [
          {
            id: uid('step'),
            type: 'mcp',
            status: 'running',
            started_at: startedAt,
            output: {
              tool: 'perception_test',
              result: `Analyzing ${fileName}...`,
            },
          } as RunStep,
        ],
      } as Run
    },
    [],
  )

  const upsertTestingRun = useCallback(
    (run: Run) => {
      setTestingRuns((prev) => {
        const updated = [...prev]
        const idx = updated.findIndex((r) => r.id === run.id)
        if (idx >= 0) {
          updated[idx] = run
        } else {
          updated.unshift(run)
        }
        const next = updated.slice(0, LOCAL_RUN_KEEP_LIMIT)
        setRuns((currentRuns) => {
          const backendOnly = currentRuns.filter((r) => !prev.some((local) => local.id === r.id))
          return mergeRuns(backendOnly, next)
        })
        return next
      })
    },
    [mergeRuns],
  )

  const hydrateRuns = useCallback((upstream: Run[]) => {
    setRuns(mergeRuns(upstream, testingRuns))
  }, [testingRuns, mergeRuns])

  const mergeEvents = useCallback((incoming: AppEvent[]) => {
    setState((s) => {
      const known = new Set(s.events.map((e) => e.event_id))
      const fresh = incoming.filter((event) => {
        if (known.has(event.event_id)) return false
        known.add(event.event_id)
        return true
      })
      if (fresh.length === 0) return s
      const nextEvents = [...fresh, ...s.events].slice(0, 200)
      const cameras = rebuildEventsToday(s.cameras, nextEvents)
      return {
        ...s,
        cameras,
        events: nextEvents,
      }
    })
  }, [])

  const replaceEvents = useCallback((events: AppEvent[]) => {
    setState((s) => ({
      ...s,
      events,
      cameras: rebuildEventsToday(s.cameras, events),
    }))
  }, [])

  const ingestEvents = useCallback((incoming: AppEvent[]) => {
    mergeEvents(incoming)
  }, [mergeEvents])

  const ingestObservations = useCallback((incoming: AppEvent[]) => {
    setObservations((current) => mergeObservationEvents(current, incoming))
  }, [])


  const refreshRuns = useCallback(async () => {
    if (!api.configured()) return []
    try {
      const latestRuns = await api.listRuns(30)
      markBackend(true)
      hydrateRuns(latestRuns)
      return latestRuns
    } catch {
      markBackend(false)
      return []
    }
  }, [hydrateRuns, markBackend])

  const startTestingRun = useCallback(
    (params: { kind: 'image' | 'video'; fileName: string; zone?: string }) => {
      const runId = uid('testrun')
      const nextRun = buildTestingRunCard({
        runId,
        kind: params.kind,
        fileName: params.fileName,
        zone: params.zone,
      })
      const startedAt = nextRun.started_at ?? new Date().toISOString()
      setTestingRun({
        id: runId,
        running: true,
        kind: params.kind,
        fileName: params.fileName,
        zone: params.zone,
        startedAt,
      })
      upsertTestingRun(nextRun)
      setTestingResult(null)
      setTestingError(null)
      return runId
    },
    [buildTestingRunCard, upsertTestingRun],
  )

  const finishTestingRun = useCallback(
    (params: TestingCompletion = {}) => {
      const runId = params.id ?? testingRun?.id
      const runError = params.error
      const payload = params.payload
      const detectedEvents = params.detectedEvents ?? []
      const file = typeof payload?.file === 'string' ? payload.file : testingRun?.fileName || 'upload'
      const zone = params.zone || testingRun?.zone || ''
      const kind = testingRun?.kind ?? 'image'
      const confidence = detectedEvents.length
        ? Math.max(...detectedEvents.map((event) => event.confidence))
        : 0.75
      const summaryLine: string[] = []
      summaryLine.push(`File: ${file}`)
      summaryLine.push(`Mode: ${kind}`)
      if (payload && typeof payload === 'object') {
        const p = payload as Record<string, unknown>
        if (typeof p.frames_analyzed === 'number') summaryLine.push(`Frames analyzed: ${p.frames_analyzed}`)
        if (typeof p.mock === 'boolean')
          summaryLine.push(`Model: ${p.mock ? 'mock' : typeof p.model === 'string' ? p.model : 'unknown'}`)
        if (typeof p.mode === 'string') summaryLine.push(`Detection mode: ${p.mode}`)
      }
      if (runError) {
        summaryLine.push(`Result: failed - ${runError}`)
      } else if (detectedEvents.length > 0) {
        summaryLine.push(`Detected ${detectedEvents.length} event(s).`)
        summaryLine.push(`Top events: ${detectedEvents.slice(0, 3).map((e) => e.event_type).join(', ')}`)
      } else {
        summaryLine.push('No actionable events detected.')
      }
      if (params.runIds?.length) {
        summaryLine.push(`Backend run IDs: ${params.runIds.join(', ')}`)
      }
      const runStatus: Run['status'] = runError ? 'failed' : 'done'

      if (runId) {
        const existing = testingRuns.find((run) => run.id === runId)
        if (existing) {
          const step: RunStep = {
            ...(existing.steps[0] ??
              ({
                id: uid('step'),
                type: 'mcp',
                status: 'running',
                started_at: new Date().toISOString(),
                output: {},
              } as RunStep)),
            status: runStatus,
            finished_at: new Date().toISOString(),
            output: {
              ...(existing.steps[0]?.output ?? {}),
              tool: 'perception_test',
              result: summaryLine.join('\n'),
              backend_runs: params.runIds ?? [],
              detected_events: detectedEvents.length,
            },
          }
          upsertTestingRun({
            ...existing,
            status: runStatus,
            finished_at: new Date().toISOString(),
            event: {
              ...existing.event,
              event_type: detectedEvents[0]?.event_type ?? existing.event.event_type,
              timestamp: new Date().toISOString(),
              confidence,
              location: zone,
              payload: {
                ...((existing.event.payload as Record<string, unknown>) ?? {}),
                file,
                kind,
                detected_events: detectedEvents.length,
                backend_runs: params.runIds ?? [],
              },
            },
            steps: [step],
          })
        }
      }

      setTestingRun((prev) =>
        prev
          ? {
              ...prev,
              running: false,
              error: runError,
            }
          : prev,
      )
      if (runError) setTestingError(runError)
      else setTestingError(null)
    },
    [testingRun, testingRuns, upsertTestingRun],
  )

  // Merge authoritative camera state from the perception service.
  const mergeCameraStates = useCallback((states: CameraState[]) => {
    if (states.length === 0) return
    setState((s) => {
      const byId = new Map(states.map((st) => [st.id, st]))
      const seen = new Set<string>()
      let touched = false
      const retained = s.cameras.filter((camera) => byId.has(camera.id))
      if (retained.length !== s.cameras.length) touched = true
      const cameras = retained.map((c) => {
        const st = byId.get(c.id)
        if (!st) return c
        seen.add(c.id)
        touched = true
        return {
          ...c,
          status: st.status,
          fps: st.fps,
          detects: st.events ?? c.detects,
          eventsToday: st.events_emitted ?? c.eventsToday,
          last_frame_at: st.last_frame_at ?? null,
          frames_sampled: st.frames_sampled,
          events_emitted: st.events_emitted,
          error: st.error ?? null,
        }
      })
      // Add cameras the backend returns that aren't in local state yet (created
      // elsewhere / in a prior session), without clobbering matched cameras.
      const added = states
        .filter((st) => !seen.has(st.id))
        .map((st) => backendToCamera(st, st.source.endsWith('.mp4') ? 'file' : 'rtsp'))
      if (added.length > 0) touched = true
      return touched ? { ...s, cameras: [...cameras, ...added] } : s
    })
  }, [])

  // On mount (and whenever the backend is configured), hydrate workflows from
  // the service so the builder edits real data. Also hydrate events/runs so
  // the dashboard starts from authoritative service data.
  useEffect(() => {
    if (!api.configured()) return
    let cancelled = false
    api
      .listWorkflows()
      .then((wfs) => {
        if (cancelled) return
        markBackend(true)
        setState((s) => ({ ...s, workflows: wfs }))
      })
      .catch(() => markBackend(false))
    api
      .listEvents(100)
      .then((events) => {
        if (cancelled) return
        replaceEvents(events)
      })
      .catch(() => markBackend(false))
    api
      .listRuns(30)
      .then((latestRuns) => {
        if (cancelled) return
        hydrateRuns(latestRuns)
      })
      .catch(() => markBackend(false))
    return () => {
      cancelled = true
    }
  }, [markBackend, hydrateRuns, replaceEvents])

  // Keep the event feed reconciled to real backend state even when camera
  // analysis is paused.
  useEffect(() => {
    let stopped = false

    async function tick() {
      if (!api.configured()) {
        markBackend(false)
        return
      }
      try {
        const [events, latestRuns] = await Promise.all([
          api.listEvents(100),
          api.listRuns(30),
        ])
        if (stopped) return
        markBackend(true)
        // Reconcile to the complete server snapshot so removed/test records
        // cannot linger in the browser indefinitely.
        replaceEvents(events)
        hydrateRuns(latestRuns)
      } catch {
        markBackend(false)
      }
    }

    tick()
    const t = setInterval(() => {
      if (!stopped) tick()
    }, 2500)
    return () => {
      stopped = true
      clearInterval(t)
    }
    }, [replaceEvents, markBackend, hydrateRuns])

  // Camera state comes from the perception service, which is independent of the
  // automation backend. The Cameras page is always
  // visible, so poll it on its own interval so a `connecting` camera can advance
  // to `live`.
  useEffect(() => {
    let stopped = false
    let inFlight = false

    async function pollCameras() {
      if (inFlight) return // don't stack overlapping polls behind a slow request
      inFlight = true
      try {
        const cams = await listCameras()
        if (!stopped) mergeCameraStates(cams)
      } catch {
        /* perception offline — keep local camera state */
      } finally {
        inFlight = false
      }
    }

    pollCameras()
    const t = setInterval(pollCameras, 2500)
    return () => {
      stopped = true
      clearInterval(t)
    }
  }, [mergeCameraStates])

  // --- camera mutations --------------------------------------------------

  // Connect a camera through the perception service. Fail closed when the
  // source cannot be persisted by the backend.
  const connectCamera = useCallback(
    async (input: NewCamera): Promise<{ online: boolean; error?: string }> => {
      const payload: CameraPayload = {
        name: input.name,
        zone: input.zone,
        source: sourceString(input),
        fps: input.fps,
        events: input.detects,
        ...(input.use_gateway !== undefined ? { use_gateway: input.use_gateway } : {}),
      }
      try {
        const st = await createCamera(payload)
        // NB: camera ops hit the perception service (:8008), NOT the automation
        // backend (:8000) — so don't touch `markBackend` here, or a perception
        // hiccup would wrongly mark automation offline and disable event sending.
        // Keep the server's redacted copy, not what was typed (it may hold a password).
        const camera = backendToCamera(st, input.source, input.url ? (st.origin ?? st.source) : undefined)
        setState((s) => ({ ...s, cameras: [...s.cameras, camera] }))
        return { online: true }
      } catch (err) {
        return { online: false, error: err instanceof Error ? err.message : String(err) }
      }
    },
    [markBackend],
  )

  const removeCamera = useCallback(
    async (id: string) => {
      // Capture the camera so a failed DELETE can be reverted — otherwise it
      // vanishes from the UI while it keeps running on the backend.
      const removed = stateRef.current.cameras.find((c) => c.id === id)
      setState((s) => ({ ...s, cameras: s.cameras.filter((c) => c.id !== id) }))
      try {
        await apiDeleteCamera(id)
      } catch (err) {
        // (perception service, not automation — see connectCamera note)
        // Restore it (keep it visible) so it doesn't orphan on the backend.
        // A 404 means the camera was already gone from perception, so keep it
        // removed locally instead of restoring it immediately.
        if (err instanceof ApiError && err.status === 404) return
        if (removed) {
          setState((s) =>
            s.cameras.some((c) => c.id === id)
              ? s
              : { ...s, cameras: [...s.cameras, removed] },
          )
        }
      }
    },
    [markBackend],
  )

  // Reconcile a camera against the state the backend returns while showing the
  // requested status optimistically during the request.
  const applyCameraMutation = useCallback(
    async (id: string, call: (id: string) => Promise<CameraState>, optimisticStatus: Camera['status']) => {
      // Remember the pre-mutation status so a failed call can be reverted
      // rather than left stuck on the optimistic value.
      const prevStatus = stateRef.current.cameras.find((c) => c.id === id)?.status
      setState((s) => ({
        ...s,
        cameras: s.cameras.map((c) => (c.id === id ? { ...c, status: optimisticStatus } : c)),
      }))
      try {
        const st = await call(id)
        setState((s) => ({
          ...s,
          cameras: s.cameras.map((c) =>
            c.id === id
              ? {
                  ...c,
                  status: st.status,
                  fps: st.fps,
                  eventsToday: st.events_emitted ?? c.eventsToday,
                  last_frame_at: st.last_frame_at ?? null,
                  frames_sampled: st.frames_sampled,
                  events_emitted: st.events_emitted,
                  error: st.error ?? null,
                }
              : c,
          ),
        }))
      } catch {
        // (perception service, not automation — see connectCamera note)
        // Revert the optimistic status so pause/resume doesn't stick on failure.
        if (prevStatus !== undefined) {
          setState((s) => ({
            ...s,
            cameras: s.cameras.map((c) => (c.id === id ? { ...c, status: prevStatus } : c)),
          }))
        }
      }
    },
    [markBackend],
  )

  const pauseCamera = useCallback(
    (id: string) => applyCameraMutation(id, apiPauseCamera, 'paused'),
    [applyCameraMutation],
  )

  const resumeCamera = useCallback(
    (id: string) => applyCameraMutation(id, apiResumeCamera, 'live'),
    [applyCameraMutation],
  )

  // --- workflow mutations (backend-authoritative) -------------------------

  const refreshWorkflows = useCallback(async () => {
    if (!api.configured()) return
    try {
      const wfs = await api.listWorkflows()
      markBackend(true)
      setState((s) => ({ ...s, workflows: wfs }))
    } catch {
      markBackend(false)
    }
  }, [markBackend])

  const saveWorkflow = useCallback(
    async (wf: Workflow, isNew: boolean) => {
      if (!api.configured()) throw new Error('VITE_AUTOMATION_URL is not configured')
      try {
        const saved = isNew
          ? await api.createWorkflow(wf)
          : await api.updateWorkflow(wf.id, wf)
        markBackend(true)
        setState((s) => ({
          ...s,
          workflows: isNew
            ? [...s.workflows, saved]
            : s.workflows.map((current) => (current.id === wf.id ? saved : current)),
        }))
      } catch {
        markBackend(false)
        throw new Error('Workflow was not saved because the automation backend is unavailable')
      }
    },
    [markBackend],
  )

  const removeWorkflow = useCallback(
    async (id: string) => {
      if (!api.configured()) throw new Error('VITE_AUTOMATION_URL is not configured')
      try {
        await api.deleteWorkflow(id)
        markBackend(true)
        setState((s) => ({ ...s, workflows: s.workflows.filter((w) => w.id !== id) }))
      } catch {
        markBackend(false)
        throw new Error('Workflow was not deleted because the automation backend is unavailable')
      }
    },
    [markBackend],
  )

  const toggleWorkflow = useCallback(
    (id: string) => {
      const wf = stateRef.current.workflows.find((w) => w.id === id)
      if (!wf) return
      void saveWorkflow({ ...wf, enabled: !wf.enabled }, false)
    },
    [saveWorkflow],
  )

  const testWorkflow = useCallback(
    async (id: string, input?: TestWorkflowInput): Promise<string | null> => {
      if (!api.configured()) return null
      try {
        const { run_id } = await api.testWorkflow(id, input)
        markBackend(true)
        // Pull the fresh run in immediately so the Runs view lights up.
        try {
          hydrateRuns(await api.listRuns(30))
        } catch {
          /* non-fatal */
        }
        return run_id
      } catch {
        markBackend(false)
        return null
      }
    },
    [markBackend, hydrateRuns],
  )

  const clearLocalState = useCallback(() => {
    localStorage.removeItem(KEY)
    localStorage.removeItem(TESTING_SESSION_KEY)
    setState(loadPersistedState())
    setRuns([])
    setObservations([])
    setTestingRuns([])
    setTestingRun(null)
    setTestingError(null)
    setTestingResult(null)
    setTestingFile(null)
  }, [])

  return {
    ...state,
    runs,
    backendOnline,
    connectCamera,
    removeCamera,
    pauseCamera,
    resumeCamera,
    ingestEvents,
    observations,
    ingestObservations,
    refreshWorkflows,
    saveWorkflow,
    removeWorkflow,
    toggleWorkflow,
    testWorkflow,
    testingFile,
    setTestingFile,
    refreshRuns,
    testingError,
    setTestingError,
    testingResult,
    setTestingResult,
    testingRun,
    startTestingRun,
    finishTestingRun,
    clearLocalState,
  }
}

export type Store = ReturnType<typeof useStore>
