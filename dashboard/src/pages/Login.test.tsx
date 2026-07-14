import { fireEvent, render, screen } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'
import { Login } from './Login'

describe('Login', () => {
  it('validates preview credentials before creating a local session', () => {
    const onSignIn = vi.fn()
    render(<Login onBack={vi.fn()} onSignIn={onSignIn} />)

    fireEvent.change(screen.getByLabelText(/work email/i), { target: { value: 'operator@example.com' } })
    fireEvent.change(screen.getByLabelText(/^password$/i), { target: { value: 'short' } })
    fireEvent.click(screen.getByRole('button', { name: /sign in to democracy/i }))
    expect(screen.getByRole('alert')).toHaveTextContent(/at least 8 characters/i)
    expect(onSignIn).not.toHaveBeenCalled()

    fireEvent.change(screen.getByLabelText(/^password$/i), { target: { value: 'secure-preview' } })
    fireEvent.click(screen.getByRole('button', { name: /sign in to democracy/i }))
    expect(onSignIn).toHaveBeenCalledWith(expect.objectContaining({ email: 'operator@example.com' }))
  })
})
