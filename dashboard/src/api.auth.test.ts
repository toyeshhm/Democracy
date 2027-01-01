import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest'
import { startServer } from './test/server'

let server: Awaited<ReturnType<typeof startServer>>
let mod: typeof import('./api')

describe('api token', () => {
  beforeAll(async () => {
    server = await startServer((request) =>
      request.path === '/sign'
        ? { json: { path: `${JSON.parse(request.body).path}?exp=1&sig=abc` } }
        : { json: request.path.startsWith('/discover') ? { cameras: [] } : [] },
    )
    vi.stubEnv('VITE_AUTOMATION_URL', server.url)
    vi.stubEnv('VITE_PERCEPTION_URL', server.url)
    vi.resetModules()
    mod = await import('./api')
    sessionStorage.setItem('democracy.api-token', 'right-token')
  })
  afterAll(() => {
    server.close()
    sessionStorage.clear()
    vi.unstubAllEnvs()
  })

  it('is sent to both services, including uploads, which keep their content type', async () => {
    await mod.api.listEvents()
    await mod.listCameras()
    const form = new FormData()
    form.append('zone', 'a')
    await mod.apiFetch(`${server.url}/detect`, { method: 'POST', body: form })
    expect(server.seen.map((r) => r.authorization)).toEqual(Array(3).fill('Bearer right-token'))
    expect(server.seen[2]?.body).toContain('name="zone"')
  })

  it('is never sent to another origin', async () => {
    const other = await startServer(() => ({}))
    await mod.apiFetch(`${other.url}/x`)
    expect(await mod.signedUrl(`${other.url}/snapshots/a.jpg`)).toBe(`${other.url}/snapshots/a.jpg`)
    expect(other.seen.map((r) => r.authorization)).toEqual([''])
    other.close()
  })

  it('turns our image URLs into signed ones', async () => {
    expect(await mod.signedUrl(`${server.url}/snapshots/a.jpg`)).toBe(
      `${server.url}/snapshots/a.jpg?exp=1&sig=abc`,
    )
  })
})
