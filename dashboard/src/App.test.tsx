import { render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { startServer } from './test/server'

async function openConsole(automationUrl: string) {
  vi.stubEnv('VITE_AUTOMATION_URL', automationUrl)
  vi.stubEnv('VITE_PERCEPTION_URL', automationUrl)
  vi.resetModules()
  window.history.pushState({}, '', '/app')
  const App = (await import('./App')).default
  render(<App />)
}

describe('App', () => {
  afterEach(() => {
    sessionStorage.clear()
    localStorage.clear()
    vi.unstubAllEnvs()
  })

  it('asks for the token when there is none, whatever localStorage says', async () => {
    localStorage.setItem(
      'democracy.preview.session.v1',
      JSON.stringify({ email: 'a@b.co', signedInAt: '2026-01-01' }),
    )
    await openConsole('http://127.0.0.1:1')
    expect(screen.getByLabelText(/^api token$/i)).toBeInTheDocument()
  })

  it('says so when the backend is unreachable', async () => {
    sessionStorage.setItem('democracy.api-token', 'right-token')
    await openConsole('http://127.0.0.1:1')
    expect(await screen.findByRole('alert')).toHaveTextContent(/cannot reach the automation service/i)
  })

  it('returns to sign-in when the server rejects the token', async () => {
    const server = await startServer(() => ({ status: 401, json: { detail: 'wrong' } }))
    sessionStorage.setItem('democracy.api-token', 'old-token')
    await openConsole(server.url)
    expect(await screen.findByLabelText(/^api token$/i)).toBeInTheDocument()
    expect(sessionStorage.getItem('democracy.api-token')).toBeNull()
    server.close()
  })

  it('has no Go live switch, because the console always polls', async () => {
    sessionStorage.setItem('democracy.api-token', 'right-token')
    await openConsole('http://127.0.0.1:1')
    expect(screen.getByRole('button', { name: /sign out/i })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /^(go )?live$/i })).not.toBeInTheDocument()
  })
})
