import { useEffect, useRef, useState } from 'react'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent } from '@/components/ui/card'
import {
  DetectionOverlay,
  LIVE_TRACK_DISPLAY_OPTIONS,
  tracksToDetectionBoxes,
} from '../components/DetectionOverlay'
import { GroundingBadge } from '../components/ui-kit'
import { eventMeta } from '../constants'
import type { RecordedClip, Recording } from './recording'
import { REVIEW } from './review'

/** The tracker result nearest to `time`. Frames are in time order. */
export function frameAt(frames: RecordedClip['frames'], time: number): number {
  let nearest = 0
  for (let i = 1; i < frames.length; i++) {
    if (Math.abs(frames[i].t - time) > Math.abs(frames[nearest].t - time)) break
    nearest = i
  }
  return nearest
}

const clock = (seconds: number) =>
  `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`

const calm = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches

export function RecordingPlayer({ recording }: { recording: Recording }) {
  // Open on a clip with something in it.
  const [index, setIndex] = useState(() =>
    Math.max(0, recording.clips.findIndex((each) => Object.keys(each.event_times).length > 0)),
  )
  const clip = recording.clips[index]
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-2" role="group" aria-label="Recorded cameras">
        {recording.clips.map(({ camera }, i) => (
          <Button
            key={camera.id}
            size="sm"
            variant={i === index ? 'default' : 'outline'}
            aria-pressed={i === index}
            onClick={() => setIndex(i)}
          >
            {camera.name}
          </Button>
        ))}
      </div>
      <Clip key={clip.camera.id} clip={clip} recording={recording} />
    </div>
  )
}

function Clip({ clip, recording }: { clip: RecordedClip; recording: Recording }) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const [frame, setFrame] = useState(0)

  // Reading the clock every paint keeps the boxes on the picture through
  // play, pause, seek and loop.
  useEffect(() => {
    let request = 0
    const follow = () => {
      if (videoRef.current) setFrame(frameAt(clip.frames, videoRef.current.currentTime))
      request = requestAnimationFrame(follow)
    }
    follow()
    return () => cancelAnimationFrame(request)
  }, [clip])

  const seek = (time: number) => {
    const video = videoRef.current
    if (!video) return
    video.currentTime = time
    video.pause()
  }

  const found = recording.events
    .filter((event) => event.event_id in clip.event_times)
    .map((event) => ({ event, t: clip.event_times[event.event_id] }))
    .sort((a, b) => a.t - b.t)
  const dropped = clip.checks.flatMap(({ t, claims, kept }) =>
    claims.filter((claim) => !kept.includes(claim.event_type)).map((claim) => ({ ...claim, t })),
  )
  const unreadable = clip.checks.filter((check) => !check.readable).length
  const { credit } = clip

  return (
    <Card className="overflow-hidden py-0">
      <CardContent className="grid p-0 lg:grid-cols-3">
        <div className="lg:col-span-2">
          <div className="relative overflow-hidden bg-black">
            <video
              ref={videoRef}
              className="block max-h-[62svh] w-full object-contain"
              style={{ aspectRatio: `${clip.width} / ${clip.height}` }}
              src={clip.video}
              poster={clip.poster}
              aria-label={`Recorded clip: ${clip.camera.name}`}
              autoPlay={!calm()}
              loop
              muted
              playsInline
              controls
            />
            <DetectionOverlay
              mediaRef={videoRef}
              boxes={tracksToDetectionBoxes(clip.frames[frame]?.tracks ?? [], LIVE_TRACK_DISPLAY_OPTIONS)}
              compact
            />
          </div>
          <p className="px-4 py-3 text-sm text-muted-foreground">
            Clip:{' '}
            <a className="underline" href={credit.source_url} target="_blank" rel="noreferrer">
              {credit.title}
            </a>{' '}
            by {credit.author},{' '}
            <a className="underline" href={credit.licence_url} target="_blank" rel="noreferrer">
              {credit.licence}
            </a>
            . Resized and compressed.
          </p>
        </div>

        {/* On a wide screen the list scrolls beside the clip, so seeking keeps it in view. */}
        <div className="relative border-t lg:border-l lg:border-t-0">
        <div className="flex flex-col gap-4 p-4 lg:absolute lg:inset-0 lg:overflow-y-auto">
          <div>
            <h2 className="text-lg font-semibold">What it found</h2>
            <p className="text-sm text-muted-foreground">
              {clip.checks.length} frames went to {recording.reasoner}
              {!recording.reasoner.startsWith('nvidia/') && ', not the NVIDIA model Democracy uses by default'}.
              The boxes come from {recording.detector}. It checks that at least one thing a finding names, often
              just the person, is in the picture. It can't check that the action happened. Each finding was checked against the clip after the run.
            </p>
          </div>
          {found.length === 0 && <p className="text-sm">It reported nothing in this clip.</p>}
          <ul className="flex flex-col gap-3">
            {found.map(({ event, t }) => (
              <li key={event.event_id} className="flex gap-3">
                <Time t={t} onSeek={seek} />
                <div className="min-w-0 text-sm">
                  <div className="font-medium">{eventMeta(event.event_type).label}</div>
                  <div className="text-muted-foreground">{event.payload?.detail}</div>
                  <GroundingBadge payload={event.payload} confidence={event.confidence} className="mt-1" />
                  {REVIEW[event.event_id] && (
                    <p className={REVIEW[event.event_id].wrong ? 'mt-1 font-medium text-destructive' : 'mt-1'}>
                      {REVIEW[event.event_id].note}
                    </p>
                  )}
                </div>
              </li>
            ))}
          </ul>
          {dropped.length > 0 && (
            <div>
              <h3 className="text-sm font-semibold">Claimed by the model, then dropped</h3>
              <ul className="mt-2 flex flex-col gap-2">
                {dropped.map((claim, index) => (
                  <li key={index} className="flex gap-3">
                    <Time t={claim.t} onSeek={seek} />
                    <div className="min-w-0 text-sm text-muted-foreground">
                      {eventMeta(claim.event_type).label}{claim.detail && `: ${claim.detail}`}
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {unreadable > 0 && (
            <Badge variant="outline">Answers from the model that could not be read: {unreadable}</Badge>
          )}
        </div>
        </div>
      </CardContent>
    </Card>
  )
}

function Time({ t, onSeek }: { t: number; onSeek: (t: number) => void }) {
  return (
    <button
      type="button"
      className="h-fit shrink-0 rounded-sm text-sm tabular-nums underline underline-offset-4 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
      onClick={() => onSeek(t)}
      aria-label={`Show the clip at ${clock(t)}`}
    >
      {clock(t)}
    </button>
  )
}
