import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { StrictMode } from 'react'
import { VideoCapture } from './VideoCapture'
import type { Store } from '../store'

const handMocks = vi.hoisted(() => ({
  detectBrowserHands: vi.fn().mockResolvedValue([]),
}))

vi.mock('../vision/handLandmarker', () => handMocks)

vi.mock('./LiveCameraStream', () => ({
  LiveCameraStream: ({ onFrame }: { onFrame: (blob: Blob) => void }) => (
    <img
      alt="mock live camera preview"
      onClick={() => onFrame(new Blob(['frame'], { type: 'image/jpeg' }))}
    />
  ),
}))

describe('VideoCapture live camera mode', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    handMocks.detectBrowserHands.mockReset().mockResolvedValue([])
  })

  it('displays MJPEG and continuously tracks sampled stream frames', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ model: 'test', mock: false, events: [] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    )
    const store = {
      cameras: [{
        id: 'cam_1', name: 'Night Owl', source: 'window:Night Owl', zone: 'shelf',
        fps: 1, events: [], mock: false, status: 'live', frames_sampled: 1,
        events_emitted: 0,
      }],
      ingestEvents: vi.fn(),
      refreshRuns: vi.fn(),
    } as unknown as Store
    const user = userEvent.setup()

    render(<VideoCapture store={store} onRunsStarted={vi.fn()} />)
    await user.click(screen.getByRole('button', { name: /start live/i }))
    expect(screen.getByRole('img', { name: /mock live camera preview/i })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('img', { name: /mock live camera preview/i }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalled())
    expect(fetchMock.mock.calls[0][0]).toContain('/track')
  })

  it('reports an upstream detection failure without claiming the service is offline', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = String(input)
      if (url.endsWith('/track')) {
        return new Response(JSON.stringify({
          model: 'test', tracks: [], observations: [],
          tracking: { active_tracks: 0, moving_tracks: 0, motion_regions: 0, labels: [] },
        }), { status: 200, headers: { 'Content-Type': 'application/json' } })
      }
      return new Response(JSON.stringify({ error: 'discover failed: upstream rejected request' }), {
        status: 502,
        headers: { 'Content-Type': 'application/json' },
      })
    })
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [{ stop: vi.fn() }] }) },
    })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: vi.fn() } as never)
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((callback) => {
      callback(new Blob(['webcam'], { type: 'image/jpeg' }))
    })
    Object.defineProperties(HTMLVideoElement.prototype, {
      readyState: { configurable: true, get: () => 4 },
      videoWidth: { configurable: true, get: () => 640 },
      videoHeight: { configurable: true, get: () => 480 },
    })
    const store = {
      cameras: [], ingestEvents: vi.fn(), ingestObservations: vi.fn(), refreshRuns: vi.fn(),
    } as unknown as Store

    render(<VideoCapture store={store} onRunsStarted={vi.fn()} />)
    await userEvent.click(screen.getByRole('button', { name: /use my camera/i }))

    expect(await screen.findByText(/upstream rejected request.*retrying/i)).toBeInTheDocument()
    expect(screen.queryByText(/could not reach the perception service/i)).not.toBeInTheDocument()
  })

  it('shows the browser webcam and begins analysis from one click', async () => {
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const isTrack = String(input).endsWith('/track')
      return new Response(JSON.stringify(isTrack ? {
        model: 'test', tracks: [], observations: [],
        tracking: { active_tracks: 0, moving_tracks: 0, motion_regions: 0, labels: [] },
      } : { model: 'test', mock: false, events: [] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    })
    const stop = vi.fn()
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [{ stop }] }) },
    })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      drawImage: vi.fn(),
    } as unknown as CanvasRenderingContext2D)
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((callback) => {
      callback(new Blob(['webcam'], { type: 'image/jpeg' }))
    })
    Object.defineProperties(HTMLVideoElement.prototype, {
      readyState: { configurable: true, get: () => 4 },
      videoWidth: { configurable: true, get: () => 640 },
      videoHeight: { configurable: true, get: () => 480 },
    })
    const store = {
      cameras: [], ingestEvents: vi.fn(), ingestObservations: vi.fn(), refreshRuns: vi.fn(),
    } as unknown as Store

    const { unmount } = render(
      <StrictMode>
        <VideoCapture store={store} onRunsStarted={vi.fn()} />
      </StrictMode>,
    )
    await userEvent.type(screen.getByLabelText(/location identifier/i), 'test_location')
    await userEvent.click(screen.getByRole('button', { name: /use my camera/i }))

    expect(await screen.findByTestId('browser-camera-preview')).toBeInTheDocument()
    expect(stop).not.toHaveBeenCalled()
    await waitFor(() => {
      const urls = fetchMock.mock.calls.map(([url]) => String(url))
      expect(urls.some((url) => url.endsWith('/track'))).toBe(true)
      expect(urls.some((url) => url.endsWith('/detect'))).toBe(true)
    })
    unmount()
    expect(stop).toHaveBeenCalledOnce()
  })

  it('starts browser-camera analysis without a manual location and uses local_camera', async () => {
    const getUserMedia = vi.fn().mockResolvedValue({ getTracks: () => [{ stop: vi.fn() }] })
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia },
    })
    const store = {
      cameras: [], ingestEvents: vi.fn(), ingestObservations: vi.fn(), refreshRuns: vi.fn(),
    } as unknown as Store
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: vi.fn() } as never)
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((callback) => {
      callback(new Blob(['webcam'], { type: 'image/jpeg' }))
    })
    Object.defineProperties(HTMLVideoElement.prototype, {
      readyState: { configurable: true, get: () => 4 },
      videoWidth: { configurable: true, get: () => 640 },
      videoHeight: { configurable: true, get: () => 480 },
    })
    const fetchMock = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({
        model: 'test', tracks: [], observations: [], events: [],
        tracking: { active_tracks: 0, moving_tracks: 0, motion_regions: 0, labels: [] },
      }), { status: 200, headers: { 'Content-Type': 'application/json' } }),
    )
    handMocks.detectBrowserHands.mockResolvedValue([{
      label: 'hand', confidence: 0.94, box: [0.2, 0.2, 0.4, 0.5],
    }])

    render(<VideoCapture store={store} onRunsStarted={vi.fn()} />)
    await userEvent.click(screen.getByRole('button', { name: /use my camera/i }))

    expect(getUserMedia).toHaveBeenCalledOnce()
    await waitFor(() => expect(fetchMock).toHaveBeenCalled())
    const cameraRequest = fetchMock.mock.calls.find(([url]) =>
      ['/track', '/detect'].some((path) => String(url).endsWith(path)),
    )
    expect(cameraRequest).toBeDefined()
    expect((cameraRequest?.[1]?.body as FormData).get('zone')).toBe('local_camera')
    const trackingRequest = fetchMock.mock.calls.find(([url]) => String(url).endsWith('/track'))
    expect(trackingRequest).toBeDefined()
    expect(JSON.parse(
      (trackingRequest?.[1]?.body as FormData).get('client_detections') as string,
    )).toEqual([{
      label: 'hand', confidence: 0.94, box: [0.2, 0.2, 0.4, 0.5],
    }])
  })

  it('overlays one compact moving-object box on the browser webcam', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const payload = String(input).endsWith('/track') ? {
        model: 'yolo11m.pt', observations: [],
        tracking: { active_tracks: 1, moving_tracks: 1, motion_regions: 0, labels: ['person'] },
        tracks: [{
          track_id: 'trk_7', label: 'person', confidence: 0.93,
          box: [0.1, 0.2, 0.7, 0.9], source: 'yolo', moving: true,
          speed: 0.1, direction: 'right', trail: [[0.2, 0.4], [0.3, 0.4]],
        }],
      } : { model: 'test', mock: false, events: [], verdicts: [], objects: [] }
      return new Response(JSON.stringify(payload), {
        status: 200, headers: { 'Content-Type': 'application/json' },
      })
    })
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [{ stop: vi.fn() }] }) },
    })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: vi.fn() } as never)
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((callback) => {
      callback(new Blob(['webcam'], { type: 'image/jpeg' }))
    })
    Object.defineProperties(HTMLVideoElement.prototype, {
      readyState: { configurable: true, get: () => 4 },
      videoWidth: { configurable: true, get: () => 640 },
      videoHeight: { configurable: true, get: () => 480 },
      clientWidth: { configurable: true, get: () => 640 },
      clientHeight: { configurable: true, get: () => 480 },
    })
    const store = {
      cameras: [], ingestEvents: vi.fn(), ingestObservations: vi.fn(), refreshRuns: vi.fn(),
    } as unknown as Store

    render(<VideoCapture store={store} onRunsStarted={vi.fn()} />)
    await userEvent.type(screen.getByLabelText(/location identifier/i), 'test_location')
    await userEvent.click(screen.getByRole('button', { name: /use my camera/i }))

    expect(await screen.findByText('Moving person')).toBeInTheDocument()
    expect(screen.queryByText(/trk_7|0\.10\/s/i)).not.toBeInTheDocument()
  })

  it('keeps one concise badge for repeated updates to the same observation', async () => {
    let trackingCalls = 0
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      if (String(input).endsWith('/track')) {
        trackingCalls += 1
        return new Response(JSON.stringify({
          model: 'test',
          tracks: [],
          tracking: { active_tracks: 0, moving_tracks: 0, motion_regions: 0, labels: [] },
          observations: [{
            event_id: `event-${trackingCalls}`,
            event_type: 'movement_detected',
            timestamp: `2026-07-13T10:00:0${Math.min(trackingCalls, 9)}Z`,
            confidence: 0.9,
            location: 'local_camera',
            payload: {
              observation_only: true,
              observation_key: 'obs-browser-hand',
              phase: trackingCalls === 1 ? 'started' : 'updated',
              labels: { hand: 1 },
            },
          }],
        }), { status: 200, headers: { 'Content-Type': 'application/json' } })
      }
      return new Response(JSON.stringify({ model: 'test', mock: false, events: [] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      })
    })
    Object.defineProperty(navigator, 'mediaDevices', {
      configurable: true,
      value: { getUserMedia: vi.fn().mockResolvedValue({ getTracks: () => [{ stop: vi.fn() }] }) },
    })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ drawImage: vi.fn() } as never)
    vi.spyOn(HTMLCanvasElement.prototype, 'toBlob').mockImplementation((callback) => {
      callback(new Blob(['webcam'], { type: 'image/jpeg' }))
    })
    Object.defineProperties(HTMLVideoElement.prototype, {
      readyState: { configurable: true, get: () => 4 },
      videoWidth: { configurable: true, get: () => 640 },
      videoHeight: { configurable: true, get: () => 480 },
    })
    const store = {
      cameras: [], ingestEvents: vi.fn(), ingestObservations: vi.fn(), refreshRuns: vi.fn(),
    } as unknown as Store

    render(<VideoCapture store={store} onRunsStarted={vi.fn()} />)
    await userEvent.click(screen.getByRole('button', { name: /use my camera/i }))

    await waitFor(() => expect(trackingCalls).toBeGreaterThanOrEqual(2))
    expect(screen.getAllByText('Hand moving')).toHaveLength(1)
    expect(screen.queryByText('Movement detected')).not.toBeInTheDocument()
  })
})
