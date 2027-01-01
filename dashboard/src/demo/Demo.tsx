import { useEffect, useState, type ReactNode } from 'react'
import { playRecording } from '../api'
import { answerFrom, type Recording } from './recording'
import { RecordingPlayer } from './RecordingPlayer'

// Points the console at the recording for as long as /demo is open.
// `children` gets the player and is not rendered until the recording answers.
export default function Demo({ children }: { children: (player: ReactNode) => ReactNode }) {
  const [recording, setRecording] = useState<Recording | null>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    let closed = false
    let stop: (() => void) | undefined
    fetch(`${import.meta.env.BASE_URL}recording/recording.json`)
      .then((res) => {
        if (!res.ok) throw new Error(`recording.json: ${res.status}`)
        return res.json() as Promise<Recording>
      })
      .then((loaded) => {
        if (closed) return
        stop = playRecording(answerFrom(loaded))
        setRecording(loaded)
      })
      .catch(() => {
        if (!closed) setFailed(true)
      })
    return () => {
      closed = true
      stop?.()
    }
  }, [])

  if (failed) {
    return (
      <p role="alert" className="p-6">
        The recording did not load. Reload the page to try again.
      </p>
    )
  }
  if (!recording) return <p className="p-6">Loading the recording.</p>
  return children(<RecordingPlayer recording={recording} />)
}
