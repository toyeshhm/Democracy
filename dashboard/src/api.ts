// Typed client for the automation/ service (PLAN.md §Data contracts).
// Backend failures are surfaced to callers; the UI never fabricates success.

import type {
  AppEvent,
  CameraPayload,
  CameraState,
  DiscoverResponse,
  DiscoveredCamera,
  ResolveCameraRequest,
  ResolveCameraResponse,
  Run,
  Workflow,
  TestWorkflowInput,
} from './types'

export let AUTOMATION_URL = import.meta.env.VITE_AUTOMATION_URL as
  | string
  | undefined

export let PERCEPTION_URL = import.meta.env.VITE_PERCEPTION_URL as
  | string
  | undefined

type Answer = (path: string, method: string) => Response

const RECORDED_URL = 'recording:'
let recorded: Answer | null = null

// The one seam behind /demo. Until the returned function is called, both
// services are `answer`: no request leaves the page and no token is read.
export function playRecording(answer: Answer): () => void {
  const real = { automation: AUTOMATION_URL, perception: PERCEPTION_URL }
  recorded = answer
  AUTOMATION_URL = PERCEPTION_URL = RECORDED_URL
  return () => {
    recorded = null
    AUTOMATION_URL = real.automation
    PERCEPTION_URL = real.perception
  }
}

const TIMEOUT_MS = 3000

export class ApiError extends Error {
  status?: number
  constructor(message: string, status?: number) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

// The API token lives for this browser tab only and is never part of the build.
const TOKEN_KEY = 'democracy.api-token'
export const TOKEN_REJECTED_EVENT = 'democracy:token-rejected'

export const getToken = () => window.sessionStorage.getItem(TOKEN_KEY) ?? ''
export const setToken = (token: string) => window.sessionStorage.setItem(TOKEN_KEY, token)
export const clearToken = () => window.sessionStorage.removeItem(TOKEN_KEY)

const isOurs = (url: string) =>
  [AUTOMATION_URL, PERCEPTION_URL].some((base) => base && url.startsWith(`${base}/`))

// fetch() for our two services. The token is added for them and nothing else.
export async function apiFetch(url: string, init: RequestInit = {}): Promise<Response> {
  if (recorded && isOurs(url)) {
    return recorded(url.slice(RECORDED_URL.length), init.method ?? 'GET')
  }
  const token = getToken()
  if (!token || !isOurs(url)) return fetch(url, init)
  const headers = new Headers(init.headers)
  headers.set('Authorization', `Bearer ${token}`)
  const res = await fetch(url, { ...init, headers })
  // Only automation decides: sign-in checks the token against it.
  if (res.status === 401 && url.startsWith(`${AUTOMATION_URL}/`) && getToken() === token) {
    clearToken()
    window.dispatchEvent(new Event(TOKEN_REJECTED_EVENT))
  }
  return res
}

// Why `token` cannot be used, or null if the automation service accepts it.
export async function tokenProblem(token: string): Promise<string | null> {
  if (!AUTOMATION_URL) return 'VITE_AUTOMATION_URL is not set for this build.'
  try {
    const res = await fetch(`${AUTOMATION_URL}/events?limit=1`, {
      headers: { Authorization: `Bearer ${token}` },
      signal: AbortSignal.timeout(TIMEOUT_MS),
    })
    if (res.ok) return null
    const body = (await res.json().catch(() => ({}))) as { detail?: unknown }
    return typeof body.detail === 'string' ? body.detail : `The server answered ${res.status}.`
  } catch {
    return `Could not reach the automation service at ${AUTOMATION_URL}. Check that it is running and that CORS_ORIGINS includes ${window.location.origin}.`
  }
}

async function req<T>(path: string, init?: RequestInit, timeoutMs = TIMEOUT_MS): Promise<T> {
  if (!AUTOMATION_URL) throw new ApiError('VITE_AUTOMATION_URL not set')
  return request<T>(AUTOMATION_URL, path, init, timeoutMs)
}

// Same best-effort/timeout style as `req`, but pointed at the perception base.
// `timeoutMs` overrides the default fetch timeout for slow calls (e.g. discovery).
async function preq<T>(path: string, init?: RequestInit, timeoutMs = TIMEOUT_MS): Promise<T> {
  if (!PERCEPTION_URL) throw new ApiError('VITE_PERCEPTION_URL not set')
  return request<T>(PERCEPTION_URL, path, init, timeoutMs)
}

async function request<T>(
  base: string,
  path: string,
  init?: RequestInit,
  timeoutMs = TIMEOUT_MS,
): Promise<T> {
  const res = await apiFetch(`${base}${path}`, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) },
    signal: AbortSignal.timeout(timeoutMs),
  })
  if (!res.ok) {
    const body = await res.text().catch(() => '')
    throw new ApiError(
      `${init?.method ?? 'GET'} ${path} → ${res.status} ${body.slice(0, 200)}`,
      res.status,
    )
  }
  if (res.status === 204) return undefined as T
  return (await res.json()) as T
}

export interface LiveCameraStatus {
  camera_id: string
  zone: string
  source: string
  fps: number
  mode: 'discover' | 'targeted'
  running: boolean
  started_at: string
  error: string | null
}

export interface BackendStatus {
  composio: {
    configured: boolean
    key_present: boolean
    execution_ready: boolean
    toolkits: { slack: boolean; googlesheets: boolean }
    reason: string | null
    checked_at: string
  }
  counts: { events: number; workflows: number; runs: number }
}

export interface ComposioTool {
  slug: string
  name: string
  description: string
  logo?: string | null
  categories: string[]
  tools_count: number
  no_auth: boolean
}

export const api = {
  configured: () => Boolean(AUTOMATION_URL),

  health: () => req<{ ok: boolean }>('/health'),
  status: (refresh = false) => req<BackendStatus>(`/status${refresh ? '?refresh=1' : ''}`),

  // Start a Composio OAuth link for a toolkit (slack | googlesheets | any slug).
  // Returns the URL the user opens to authorize; the account then shows in /status.
  connectComposio: (toolkit: string) =>
    req<{ toolkit: string; user_id: string; redirect_url: string; connection_id: string | null }>(
      `/integrations/composio/${toolkit}/connect`,
      { method: 'POST' },
      15_000,
    ),

  // The full Composio toolkit catalog for the Add-integration browser.
  composioCatalog: () =>
    req<{ toolkits: ComposioTool[] }>('/integrations/composio/catalog', undefined, 20_000),

  // events
  listEvents: (limit = 50) => req<AppEvent[]>(`/events?limit=${limit}`),
  postEvent: (event: AppEvent) =>
    req<{ accepted: boolean; runs_started: string[] }>('/events', {
      method: 'POST',
      body: JSON.stringify(event),
    }),

  // workflows
  listWorkflows: () => req<Workflow[]>('/workflows'),
  // NL → draft workflow (not saved). LLM call, so allow a long timeout.
  generateWorkflow: (description: string) =>
    req<Workflow & { _valid?: boolean; _validation_error?: string }>(
      '/generate_workflow',
      { method: 'POST', body: JSON.stringify({ description }) },
      90_000,
    ),
  createWorkflow: (wf: Omit<Workflow, 'id'> & { id?: string }) =>
    req<Workflow>('/workflows', { method: 'POST', body: JSON.stringify(wf) }),
  updateWorkflow: (id: string, wf: Workflow) =>
    req<Workflow>(`/workflows/${id}`, { method: 'PUT', body: JSON.stringify(wf) }),
  deleteWorkflow: (id: string) =>
    req<void>(`/workflows/${id}`, { method: 'DELETE' }),
  testWorkflow: (id: string, input?: TestWorkflowInput) =>
    req<{ accepted: boolean; run_id: string }>(`/workflows/${id}/test`, {
      method: 'POST',
      body: JSON.stringify(input ?? {}),
    }),

  // runs
  listRuns: (limit = 50) => req<Run[]>(`/runs?limit=${limit}`),
  getRun: (id: string) => req<Run>(`/runs/${id}`),

  // live cameras (perception service)
  perceptionConfigured: () => Boolean(PERCEPTION_URL),
  liveStart: (body: {
    camera_id: string
    source: string
    zone: string
    fps?: number
    events?: string
    min_confidence?: number
  }) =>
    preq<{ ok: boolean; grounding: boolean; live: LiveCameraStatus }>(
      '/live/start',
      { method: 'POST', body: JSON.stringify(body) },
    ),
  liveStop: (camera_id: string) =>
    preq<{ ok: boolean; live: LiveCameraStatus }>('/live/stop', {
      method: 'POST',
      body: JSON.stringify({ camera_id }),
    }),
  liveStatus: () =>
    preq<{ grounding: boolean; cameras: LiveCameraStatus[] }>('/live/status'),
}

// --- perception camera-control client (best-effort, base = PERCEPTION_URL) ---

export const listCameras = () => preq<CameraState[]>('/cameras')
export const createCamera = (payload: CameraPayload) =>
  // Routing through go2rtc means the server can spend up to ~6s on
  // gateway.available() + gateway.register(), so the client timeout must
  // comfortably exceed that budget or a phantom local camera gets added.
  preq<CameraState>('/cameras', { method: 'POST', body: JSON.stringify(payload) }, 10000)
export const getCamera = (id: string) => preq<CameraState>(`/cameras/${id}`)
export const pauseCamera = (id: string) =>
  preq<CameraState>(`/cameras/${id}/pause`, { method: 'POST' })
export const resumeCamera = (id: string) =>
  preq<CameraState>(`/cameras/${id}/resume`, { method: 'POST' })
export const deleteCamera = (id: string) =>
  preq<void>(`/cameras/${id}`, { method: 'DELETE' })

// URL of the latest sampled JPEG frame — used for the live camera preview.
export const cameraSnapshotUrl = (id: string) =>
  PERCEPTION_URL ? `${PERCEPTION_URL}/cameras/${id}/latest.jpg` : ''
export const cameraStreamUrl = (id: string) =>
  PERCEPTION_URL ? `${PERCEPTION_URL}/cameras/${id}/stream.mjpg` : ''

// An <img> cannot send the token, so perception images and streams are loaded
// through a short-lived signed URL. Any other URL is returned as it is.
export async function signedUrl(url: string): Promise<string> {
  if (!PERCEPTION_URL || !url.startsWith(`${PERCEPTION_URL}/`)) return url
  const { pathname } = new URL(url)
  const { path } = await preq<{ path: string }>('/sign', {
    method: 'POST',
    body: JSON.stringify({ path: pathname }),
  })
  return `${PERCEPTION_URL}${path}`
}

// --- ONVIF discovery (best-effort, base = PERCEPTION_URL) -------------------

// Scan the local network for ONVIF cameras. Best-effort like the other
// perception calls: on any failure (backend down, timeout) return [] so the
// manual add flow stays fully usable.
export const discoverCameras = async (timeoutSec = 4): Promise<DiscoveredCamera[]> => {
  try {
    // The backend blocks for ~timeoutSec running WS-Discovery, so the client
    // fetch timeout must exceed that window (scan + network/parse buffer).
    const res = await preq<DiscoverResponse>(
      `/discover?timeout=${timeoutSec}`,
      undefined,
      timeoutSec * 1000 + 4000,
    )
    return res.cameras ?? []
  } catch {
    return []
  }
}

// Resolve a discovered camera + credentials into a handle for createCamera. Unlike discovery
// this is allowed to throw (400 on bad creds / unreachable) so the dialog can
// surface the error to the user.
export const resolveCamera = (body: ResolveCameraRequest) =>
  preq<ResolveCameraResponse>('/discover/resolve', {
    method: 'POST',
    body: JSON.stringify(body),
  })
