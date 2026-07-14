import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { Landing } from './Landing'

describe('Landing', () => {
  it('explains the product and opens workspace access', () => {
    const onOpen = vi.fn()
    render(<Landing onOpen={onOpen} />)

    expect(screen.getByRole('heading', { name: /see what changed/i })).toBeInTheDocument()
    expect(screen.getByText(/live sources, not static demos/i)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /open console/i }))
    expect(onOpen).toHaveBeenCalledOnce()
  })
})
