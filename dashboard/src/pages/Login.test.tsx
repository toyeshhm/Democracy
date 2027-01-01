import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import { startServer } from '../test/server'

let server: Awaited<ReturnType<typeof startServer>>
let Login: typeof import('./Login').Login

describe('Login', () => {
  beforeAll(async () => {
    server = await startServer((request) =>
      request.authorization === 'Bearer right-token'
        ? { json: [] }
        : { status: 401, json: { detail: 'missing or wrong API token' } },
    )
    vi.stubEnv('VITE_AUTOMATION_URL', server.url)
    vi.resetModules()
    Login = (await import('./Login')).Login
  })
  afterAll(() => {
    server.close()
    vi.unstubAllEnvs()
  })

  it('signs in only with the token the server accepts', async () => {
    const onSignIn = vi.fn()
    render(<Login onBack={vi.fn()} onSignIn={onSignIn} />)
    const field = screen.getByLabelText(/^api token$/i)
    const submit = screen.getByRole('button', { name: /sign in to democracy/i })

    fireEvent.click(submit)
    expect(screen.getByRole('alert')).toHaveTextContent(/enter the api token/i)

    fireEvent.change(field, { target: { value: 'wrong-token' } })
    fireEvent.click(submit)
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent(/wrong api token/i))
    expect(onSignIn).not.toHaveBeenCalled()

    fireEvent.change(field, { target: { value: ' right-token ' } })
    fireEvent.click(submit)
    await waitFor(() => expect(onSignIn).toHaveBeenCalledWith('right-token'))
  })
})
