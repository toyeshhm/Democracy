import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { Landing } from './Landing'

describe('Landing', () => {
  it('explains the product and links to the recorded run', () => {
    render(<Landing onOpen={vi.fn()} />)

    expect(screen.getByRole('heading', { level: 1, name: /give every camera a job/i })).toBeInTheDocument()
    for (const link of screen.getAllByRole('link', { name: /watch a recorded run/i })) {
      expect(link).toHaveAttribute('href', '/demo')
    }
    expect(screen.getByText(/example, not a real run/i)).toBeInTheDocument()
  })

  it('opens sign-in', () => {
    const onOpen = vi.fn()
    render(<Landing onOpen={onOpen} />)
    fireEvent.click(screen.getByRole('button', { name: /sign in/i }))
    expect(onOpen).toHaveBeenCalledOnce()
  })
})
