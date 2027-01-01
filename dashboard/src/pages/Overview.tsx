import type { ReactNode } from 'react'
import {
  eventIdentity,
  observationDisplayLabel,
  type Store,
} from '../store'
import { eventMeta } from '../constants'
import { timeAgo } from '../util'
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { EventIcon } from '../components/ui-kit'
import { VideoCapture } from '../components/VideoCapture'
import { REVIEW } from '../demo/review'
import { Camera, Plug, Zap, List, Check, Loader2, AlertTriangle, Sparkles } from 'lucide-react'

export function Overview({
  store,
  onOpenRun,
  player,
}: {
  store: Store
  onOpenRun?: (id: string) => void
  /** A recording to show instead of the live counts and capture. */
  player?: ReactNode
}) {
  const liveCams = store.cameras.filter((camera) => camera.status === 'live').length
  const connectedInts = store.integrations.filter((integration) => integration.status === 'connected').length
  const enabledWorkflows = store.workflows.filter((workflow) => workflow.enabled).length
  const dayCutoff = Date.now() - 24 * 60 * 60 * 1000
  const eventsToday = store.events.filter((event) => {
    const timestamp = Date.parse(event.timestamp)
    return !Number.isNaN(timestamp) && timestamp >= dayCutoff
  }).length
  const liveFeed = [...store.observations, ...store.events]
    .sort((a, b) => Date.parse(b.timestamp) - Date.parse(a.timestamp))

  const stats = [
    { label: 'Live cameras', value: `${liveCams}/${store.cameras.length}`, icon: Camera },
    { label: 'Integrations connected', value: String(connectedInts), icon: Plug },
    { label: 'Workflows active', value: String(enabledWorkflows), icon: Zap },
    { label: 'Events today', value: String(eventsToday), icon: List },
  ]

  return (
    <div className="flex flex-col gap-4">
      {player ?? <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {stats.map((stat) => {
          const Icon = stat.icon
          return (
            <Card key={stat.label}>
              <CardHeader className="flex flex-row items-center justify-between space-y-0 pb-2">
                <CardTitle className="text-sm font-medium text-muted-foreground">{stat.label}</CardTitle>
                <Icon className="size-4 text-muted-foreground" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-semibold tabular-nums">{stat.value}</div>
              </CardContent>
            </Card>
          )
        })}
      </div>}

      <div className="grid auto-rows-min grid-cols-1 gap-4 lg:grid-cols-3">
        {!player && <Card className="lg:col-span-2">
          <CardHeader className="flex flex-row items-center justify-between space-y-0">
            <CardTitle className="flex items-center gap-2">
              <Sparkles className="size-4 text-primary" /> Video analysis
            </CardTitle>
          </CardHeader>
          <CardContent>
            <VideoCapture store={store} onRunsStarted={() => {}} />
          </CardContent>
        </Card>}

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Zap className="size-4" /> Workflow activity
            </CardTitle>
          </CardHeader>
          <CardContent>
            {store.runs.length ? (
              <div className="flex flex-col divide-y divide-border/60">
                {store.runs.slice(0, 6).map((run) => {
                  const completed = run.steps.filter((step) => step.status === 'done').length
                  return (
                    <button
                      key={run.id}
                      type="button"
                      onClick={() => onOpenRun?.(run.id)}
                      className="flex w-full items-center gap-3 rounded-md py-2.5 text-left transition first:pt-0 last:pb-0 hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
                    >
                      <RunIcon status={run.status} />
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-sm font-medium">{run.workflow_name ?? run.workflow_id}</div>
                        <div className="truncate text-xs text-muted-foreground">
                          {eventMeta(run.event.event_type).label} in {run.event.location} · {completed}/{run.steps.length} steps
                        </div>
                      </div>
                      <div className="text-xs text-muted-foreground">
                        {run.started_at ? timeAgo(run.started_at) : ''}
                      </div>
                    </button>
                  )
                })}
              </div>
            ) : (
              <div className="flex flex-col items-center gap-2 py-10 text-center text-sm text-muted-foreground">
                <Zap className="size-8 opacity-40" />
                No workflow runs yet. Analyze a video or send a test event.
              </div>
            )}
          </CardContent>
        </Card>

        <Card className={player ? 'lg:col-span-2' : 'lg:col-span-3'}>
          <CardHeader className="flex flex-row items-center justify-between space-y-0">
            <CardTitle>{player ? 'Recorded events' : 'Live event feed'}</CardTitle>
            <Badge variant="secondary">Latest activity</Badge>
          </CardHeader>
          <CardContent className="grid grid-cols-1 gap-x-8 gap-y-0 sm:grid-cols-2">
            {liveFeed.slice(0, 8).map((event) => {
              const meta = eventMeta(event.event_type)
              const isObservation = event.payload?.observation_only === true ||
                typeof event.payload?.observation_key === 'string'
              const detail = !isObservation && typeof event.payload?.detail === 'string'
                ? event.payload.detail
                : null
              return (
                <div
                  key={eventIdentity(event)}
                  className="flex items-center gap-3 border-b border-border/60 py-2.5 last:border-0"
                >
                  <div className="flex size-9 shrink-0 items-center justify-center rounded-md bg-muted" style={{ color: meta.color }}>
                    <EventIcon type={event.event_type} className="size-4" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-sm font-medium">
                      {REVIEW[event.event_id]?.wrong && <span className="text-destructive">Wrong: </span>}
                      {observationDisplayLabel(event) ?? meta.label}
                    </div>
                    <div className="truncate text-xs text-muted-foreground">
                      {event.location}
                      {detail && ` · ${detail}`}
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-sm font-semibold tabular-nums" style={{ color: meta.color }}>
                      {Math.round(event.confidence * 100)}%
                    </div>
                    <div className="text-xs text-muted-foreground">{timeAgo(event.timestamp)}</div>
                  </div>
                </div>
              )
            })}
            {liveFeed.length === 0 && (
              <div className="col-span-full py-8 text-center text-sm text-muted-foreground">
                No activity yet. Start a camera or run an analysis above.
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  )
}

function RunIcon({ status }: { status: string }) {
  if (status === 'running') return <Loader2 className="size-5 shrink-0 animate-spin text-primary" />
  if (status === 'failed') return <AlertTriangle className="size-5 shrink-0 text-destructive" />
  return (
    <span className="flex size-5 shrink-0 items-center justify-center rounded-full bg-emerald-500/15 text-emerald-500">
      <Check className="size-3.5" />
    </span>
  )
}
