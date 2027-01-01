import { lazy, Suspense, useEffect, useState, type ReactNode } from 'react'
import { useStore } from './store'
import { AppSidebar, type View } from './components/AppSidebar'
import {
  SidebarInset,
  SidebarProvider,
  SidebarTrigger,
} from '@/components/ui/sidebar'
import { Separator } from '@/components/ui/separator'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Toaster } from '@/components/ui/sonner'
import { Overview } from './pages/Overview'
import { Cameras } from './pages/Cameras'
import { Integrations } from './pages/Integrations'
import { WorkflowBuilder } from './pages/WorkflowBuilder'
import { Assistant } from './pages/Assistant'
import { Runs, RunDetail } from './pages/Runs'
import { Events } from './pages/Events'
import { Testing } from './pages/Testing'
import { cn } from '@/lib/utils'
import { Loader2 } from 'lucide-react'
import { Landing } from './pages/Landing'
import { Login } from './pages/Login'
import { AUTOMATION_URL, clearToken, getToken, setToken, TOKEN_REJECTED_EVENT } from './api'

// Only /demo downloads the recording and the code that plays it.
const Demo = lazy(() => import('./demo/Demo'))

const TITLES: Record<View, { title: string; sub: string }> = {
  overview: { title: 'Overview', sub: 'What the cameras see and what your workflows did' },
  assistant: { title: 'AI Builder', sub: 'Describe what should happen and get a workflow to edit' },
  cameras: { title: 'Cameras', sub: 'Connect and monitor your video sources' },
  integrations: { title: 'Integrations', sub: 'Where your workflows can send actions' },
  automations: { title: 'Workflows', sub: 'Compose detections into ordered Composio, MCP and inventory steps' },
  runs: { title: 'Runs', sub: 'Live, step-by-step execution of your workflows' },
  events: { title: 'Event log', sub: 'Everything perception has detected' },
  testing: { title: 'Testing', sub: 'Upload an image and run detection through the perception model' },
}

const VIEW_KEY = 'democracy.view'

type Route = '/' | '/login' | '/app' | '/demo'

function readRoute(): Route {
  if (window.location.pathname === '/login') return '/login'
  if (window.location.pathname === '/demo') return '/demo'
  if (window.location.pathname.startsWith('/app')) return '/app'
  return '/'
}

function readInitialView(): View {
  try {
    const raw = localStorage.getItem(VIEW_KEY)
    if (raw === 'overview' || raw === 'assistant' || raw === 'cameras' || raw === 'integrations' || raw === 'automations' || raw === 'runs' || raw === 'events' || raw === 'testing') {
      return raw
    }
  } catch {
    /* ignore */
  }
  return 'overview'
}

// With a `player` this is the recorded console: same pages, nothing saved,
// and every control that would change or send something is off.
function Dashboard({ onSignOut, player }: { onSignOut: () => void; player?: ReactNode }) {
  const recorded = player !== undefined
  const store = useStore({ persist: !recorded })
  const [view, setView] = useState<View>(recorded ? 'overview' : readInitialView)
  // A selected run overlays a detail page on top of whichever view is active.
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null)
  const selectedRun = selectedRunId ? store.runs.find((r) => r.id === selectedRunId) : undefined
  const { title, sub } = selectedRunId
    ? { title: 'Run detail', sub: 'Full step-by-step workflow execution' }
    : TITLES[view]

  const setViewWithStorage = (nextView: View) => {
    setSelectedRunId(null) // leaving to a nav item closes the run detail
    try {
      if (!recorded) localStorage.setItem(VIEW_KEY, nextView)
    } catch {
      /* storage unavailable or private mode */
    }
    setView(nextView)
  }

  return (
    <SidebarProvider>
      <AppSidebar
        view={view}
        onChange={setViewWithStorage}
        counts={{
          cameras: store.cameras.length,
          integrations: store.integrations.filter((i) => i.status === 'connected').length,
          automations: store.workflows.filter((w) => w.enabled).length,
        }}
      />

      <SidebarInset>
        {recorded && (
          <p role="note" className="sticky top-0 z-20 flex h-14 items-center bg-foreground px-4 text-sm text-background sm:h-10">
            <span><b>Recorded run.</b> Nothing here is live and no action is sent. 1 of its 2 findings is wrong: see Overview.</span>
          </p>
        )}
        <header
          className={cn(
            'sticky top-0 z-10 flex h-16 shrink-0 items-center gap-2 border-b bg-background/80 px-4 backdrop-blur',
            recorded && 'top-14 sm:top-10',
          )}
        >
          <SidebarTrigger className="-ml-1" />
          <Separator orientation="vertical" className="mr-2 h-5" />
          <div className="min-w-0 flex-1">
            <h1 className="truncate font-display text-xl font-bold leading-tight tracking-tight">{title}</h1>
            <p className="hidden truncate text-sm text-muted-foreground md:block">{recorded ? 'From the recording' : sub}</p>
          </div>
          <div className="flex items-center gap-2">
            {store.testingRun?.running ? (
              <Badge
                variant="outline"
                className="gap-1.5 border-amber-500/60 text-amber-800"
              >
                <Loader2 className="size-3 animate-spin" />
                Testing in progress
              </Badge>
            ) : null}
            {!recorded && (
              <Button variant="ghost" size="sm" className="hidden sm:inline-flex" onClick={store.clearLocalState}>
                Clear local cache
              </Button>
            )}
            <Button variant="ghost" size="sm" onClick={onSignOut}>
              {recorded ? 'Leave' : 'Sign out'}
            </Button>
          </div>
        </header>

        {store.backendOnline === false ? (
          <div role="alert" className="border-b border-destructive/40 bg-destructive/10 px-4 py-2 text-sm text-destructive">
            Cannot reach the automation service{AUTOMATION_URL ? ` at ${AUTOMATION_URL}` : ''}. What you see may be
            empty or out of date.
          </div>
        ) : null}

        <main className="flex-1 p-4 md:p-6">
          {selectedRunId ? (
            <RunDetail run={selectedRun} onBack={() => setSelectedRunId(null)} onRefresh={store.refreshRuns} />
          ) : (
            <>
              {view === 'overview' && <Overview store={store} onOpenRun={setSelectedRunId} player={player} />}
              {recorded && (view === 'assistant' || view === 'testing') && (
                <p>{TITLES[view].title} is off in the recording. It needs a running backend and a model key.</p>
              )}
              {!recorded && view === 'assistant' && <Assistant store={store} onNavigate={setViewWithStorage} />}
              {recorded && (view === 'cameras' || view === 'integrations' || view === 'automations') && (
                <p className="mb-4 text-sm text-muted-foreground">Changes are off in the recording.</p>
              )}
              {/* A disabled fieldset turns off every control inside it. */}
              <fieldset disabled={recorded} className="contents">
                {view === 'cameras' && <Cameras store={store} />}
                {view === 'integrations' && <Integrations store={store} />}
                {view === 'automations' && <WorkflowBuilder store={store} />}
              </fieldset>
              {view === 'runs' && <Runs store={store} onOpenRun={setSelectedRunId} />}
              {view === 'events' && <Events store={store} />}
              {!recorded && view === 'testing' && <Testing store={store} />}
            </>
          )}
        </main>
      </SidebarInset>
      <Toaster />
    </SidebarProvider>
  )
}

export default function App() {
  const [route, setRoute] = useState<Route>(readRoute)
  const [signedIn, setSignedIn] = useState(() => getToken() !== '')

  useEffect(() => {
    const syncRoute = () => setRoute(readRoute())
    window.addEventListener('popstate', syncRoute)
    return () => window.removeEventListener('popstate', syncRoute)
  }, [])

  useEffect(() => {
    const ask = () => setSignedIn(false)
    window.addEventListener(TOKEN_REJECTED_EVENT, ask)
    return () => window.removeEventListener(TOKEN_REJECTED_EVENT, ask)
  }, [])

  const navigate = (next: Route) => {
    if (window.location.pathname !== next) window.history.pushState({}, '', next)
    window.scrollTo({ top: 0, behavior: 'smooth' })
    setRoute(next)
  }

  const signIn = (token: string) => {
    setToken(token)
    setSignedIn(true)
    navigate('/app')
  }

  const signOut = () => {
    clearToken()
    setSignedIn(false)
    navigate('/')
  }

  if (route === '/') return <Landing onOpen={() => navigate('/login')} />
  if (route === '/demo') {
    return (
      <Suspense fallback={<p className="p-6">Loading the recording.</p>}>
        <Demo>{(player) => <Dashboard onSignOut={() => navigate('/')} player={player} />}</Demo>
      </Suspense>
    )
  }
  if (route === '/login' || !signedIn) {
    return <Login onBack={() => navigate('/')} onSignIn={signIn} />
  }
  return <Dashboard onSignOut={signOut} />
}
