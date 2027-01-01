import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { Cameras } from './Cameras'
import type { Store } from '../store'

function store(overrides: Partial<Store> = {}): Store {
  return {
    cameras: [], events: [], connectCamera: vi.fn(), removeCamera: vi.fn(),
    pauseCamera: vi.fn(), resumeCamera: vi.fn(), ...overrides,
  } as unknown as Store
}

describe('Cameras', () => {
  it('shows an actionable empty state', () => {
    render(<Cameras store={store()} />)

    expect(screen.getByText('0 connected')).toBeInTheDocument()
    expect(screen.getByText(/No cameras yet/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: /connect camera/i })).toBeEnabled()
  })

  it('renders the state of a connected camera', () => {
    render(<Cameras store={store({
      cameras: [{
        id: 'cam-1', name: 'Front shelf', zone: 'front_shelf', source: 'rtsp',
        status: 'offline', fps: 1, detects: [], eventsToday: 3,
      }],
    })} />)

    expect(screen.getByText('1 connected')).toBeInTheDocument()
    expect(screen.getByText('Front shelf')).toBeInTheDocument()
    expect(screen.getByText('3 events today')).toBeInTheDocument()
    expect(screen.getByText('Discover events')).toBeInTheDocument()
  })

  it('says why a camera is not working', () => {
    render(<Cameras store={store({
      cameras: [{
        id: 'cam-1', name: 'Front shelf', zone: 'front_shelf', source: 'rtsp', status: 'live',
        fps: 1, detects: [], eventsToday: 0, error: 'discover failed: 401 Unauthorized',
      }],
    })} />)

    expect(screen.getByText('discover failed: 401 Unauthorized')).toBeInTheDocument()
  })

  it('offers application-window capture without seeding an app name', () => {
    render(<Cameras store={store()} />)
    fireEvent.click(screen.getByRole('button', { name: /connect camera/i }))

    expect(screen.getByText('Application window')).toBeInTheDocument()
    fireEvent.click(screen.getByText('Application window'))
    expect(screen.getByLabelText('Application name')).toHaveValue('')
  })
})
