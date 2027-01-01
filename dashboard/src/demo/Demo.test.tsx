import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { startServer } from '../test/server'
import type { Recording } from './recording'
import { frameAt } from './RecordingPlayer'
import { REVIEW } from './review'

// The published recording itself, so these tests also hold the real file to account.
const recording = JSON.parse(readFileSync('public/recording/recording.json', 'utf8')) as Recording

let server: Awaited<ReturnType<typeof startServer>>

async function openDemo() {
  // A public build: no backend URLs at all.
  vi.stubEnv('VITE_AUTOMATION_URL', '')
  vi.stubEnv('VITE_PERCEPTION_URL', '')
  vi.stubEnv('BASE_URL', `${server.url}/`)
  vi.resetModules()
  window.history.pushState({}, '', '/demo')
  const App = (await import('../App')).default
  const api = await import('../api')
  render(<App />)
  return api
}

const goTo = async (name: string) =>
  userEvent.click(within(screen.getAllByRole('list')[0]!).getByRole('button', { name }))

describe('/demo', () => {
  beforeEach(async () => {
    vi.spyOn(window, 'scrollTo').mockImplementation(() => {})
    server = await startServer(({ path }) =>
      path === '/recording/recording.json' ? { json: recording } : { status: 404 },
    )
  })

  afterEach(() => {
    server.close()
    sessionStorage.clear()
    localStorage.clear()
    vi.unstubAllEnvs()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  it('opens without a token and shows a recorded camera and its findings', async () => {
    await openDemo()
    expect(await screen.findByRole('note')).toHaveTextContent(
      'Recorded run. Nothing here is live and no action is sent.',
    )
    const clip = recording.clips.find((each) => Object.keys(each.event_times).length > 0)!
    expect(screen.getByLabelText(`Recorded clip: ${clip.camera.name}`)).toHaveAttribute('src', clip.video)
    expect(screen.getByRole('heading', { name: 'What it found' })).toBeInTheDocument()
    expect(screen.queryByLabelText(/api token/i)).not.toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('marks the wrong finding beside the clip and in the event list', async () => {
    await openDemo()
    const wrong = recording.events.filter((event) => REVIEW[event.event_id]!.wrong)
    expect(await screen.findByRole('note')).toHaveTextContent(
      `${wrong.length} of its ${recording.events.length} findings is wrong: see Overview.`,
    )
    const clip = recording.clips.find((each) => wrong[0]!.event_id in each.event_times)!
    await userEvent.click(screen.getByRole('button', { name: clip.camera.name }))
    expect(screen.getByText(REVIEW[wrong[0]!.event_id]!.note)).toBeInTheDocument()
    expect(screen.getAllByText('Wrong:')).toHaveLength(wrong.length)
    await userEvent.click(screen.getByRole('button', { name: 'Event log' }))
    await screen.findAllByRole('heading', { name: 'Event log' })
    expect(screen.getAllByText('Wrong:')).toHaveLength(wrong.length)
  })

  it('closes the phone menu once a page is picked', async () => {
    vi.stubGlobal('innerWidth', 390)
    await openDemo()
    await screen.findByRole('note')
    await userEvent.click(screen.getByRole('button', { name: 'Toggle Sidebar' }))
    await userEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Runs' }))
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument())
    expect(screen.getByRole('heading', { name: 'Runs', level: 1 })).toBeInTheDocument()
  })

  it('credits every clip', async () => {
    await openDemo()
    for (const { camera, credit } of recording.clips) {
      await userEvent.click(await screen.findByRole('button', { name: camera.name }))
      expect(screen.getByRole('link', { name: credit.title })).toHaveAttribute('href', credit.source_url)
      expect(screen.getByRole('link', { name: credit.licence })).toHaveAttribute('href', credit.licence_url)
    }
  })

  it('turns off everything that would change or send something', async () => {
    await openDemo()
    await screen.findByRole('note')
    for (const [page, control] of [
      ['Cameras', /connect camera/i],
      ['Integrations', /add integration/i],
      ['Workflows', /new workflow/i],
    ] as const) {
      await goTo(page)
      expect(await screen.findByRole('button', { name: control })).toBeDisabled()
      expect(screen.getByText('Changes are off in the recording.')).toBeInTheDocument()
    }
    for (const page of ['AI Builder', 'Testing']) {
      await goTo(page)
      expect(screen.getByText(new RegExp(`${page} is off in the recording`))).toBeInTheDocument()
    }
  })

  it('asks the network for the recording and nothing else, and leaves the token alone', async () => {
    sessionStorage.setItem('democracy.api-token', 'right-token')
    const { api, listCameras } = await openDemo()
    await screen.findByRole('note')
    await expect(api.listEvents()).resolves.toEqual(recording.events)
    await expect(listCameras()).resolves.toHaveLength(recording.clips.length)
    await expect(api.postEvent(recording.events[0])).rejects.toThrow(/403.*off in the recording/)
    await expect(api.deleteWorkflow('wf_alert_lead')).rejects.toThrow(/403/)
    expect(server.seen.map(({ path, authorization }) => [path, authorization])).toEqual([
      ['/recording/recording.json', ''],
    ])
    expect(sessionStorage.getItem('democracy.api-token')).toBe('right-token')
  })

  it('leaves nothing behind for the real console', async () => {
    const api = await openDemo()
    await screen.findByRole('note')
    await goTo('Runs')
    expect(api.AUTOMATION_URL).toBe('recording:')
    await userEvent.click(screen.getByRole('button', { name: 'Leave' }))
    expect(window.location.pathname).toBe('/')
    expect(api.AUTOMATION_URL).toBe('')
    expect(localStorage).toHaveLength(0)
    await expect(api.api.listEvents()).rejects.toThrow('VITE_AUTOMATION_URL not set')
  })

  it('says so when the recording does not load', async () => {
    server.close()
    await openDemo()
    expect(await screen.findByRole('alert')).toHaveTextContent('The recording did not load.')
  })
})

describe('the published recording', () => {
  it('is a real run in which nothing was sent', () => {
    expect(recording.mock).toBe(false)
    const steps = recording.runs.flatMap((run) => run.steps)
    expect(steps.filter((step) => step.type === 'composio' && step.status === 'done')).toEqual([])
    expect(recording.status.composio.key_present).toBe(false)
  })

  it('has a review note for every event', () => {
    expect(Object.keys(REVIEW).sort()).toEqual(recording.events.map((event) => event.event_id).sort())
  })

  it('ships every file it points to', () => {
    const tracked = execFileSync('git', ['ls-files', 'public/recording'], { encoding: 'utf8' }).split('\n')
    const files = [
      ...recording.clips.flatMap(({ video, poster }) => [video, poster]),
      ...recording.events.map((event) => event.snapshot_url!),
    ]
    expect(files.filter((file) => !tracked.includes(`public${file}`))).toEqual([])
  })

  it('places every event in exactly one clip', () => {
    for (const { event_id } of recording.events) {
      expect(recording.clips.filter((clip) => event_id in clip.event_times)).toHaveLength(1)
    }
  })
})

describe('frameAt', () => {
  const frames = [0, 0.2, 0.4].map((t) => ({ t, tracks: [] }))
  it('picks the nearest tracker result, also past the end', () => {
    expect([0, 0.09, 0.11, 0.31, 9].map((time) => frameAt(frames, time))).toEqual([0, 0, 1, 2, 2])
    expect(frameAt([], 1)).toBe(0)
  })
})
