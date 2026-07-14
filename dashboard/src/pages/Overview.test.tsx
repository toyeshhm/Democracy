import { render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import type { Store } from '../store'
import { Overview } from './Overview'

vi.mock('../components/VideoCapture', () => ({
  VideoCapture: () => null,
}))

describe('Overview live activity feed', () => {
  it('uses concise observation copy without claiming automation polling is camera status', () => {
    const store = {
      cameras: [],
      integrations: [],
      workflows: [],
      events: [],
      runs: [],
      live: false,
      observations: [{
        event_id: 'event-1',
        event_type: 'movement_detected',
        timestamp: '2026-07-13T10:00:00Z',
        confidence: 0.91,
        location: 'local_camera',
        payload: {
          observation_only: true,
          observation_key: 'obs-browser-hand',
          phase: 'updated',
          count: 1,
          labels: { hand: 1 },
          detail: 'Movement tracked: 1 hand',
        },
      }],
    } as unknown as Store

    render(<Overview store={store} />)

    expect(screen.getByText('Hand moving')).toBeInTheDocument()
    expect(screen.getByText('Latest activity')).toBeInTheDocument()
    expect(screen.queryByText(/1 tracked|Movement tracked/i)).not.toBeInTheDocument()
    expect(screen.queryByText(/streaming|paused/i)).not.toBeInTheDocument()
  })
})
