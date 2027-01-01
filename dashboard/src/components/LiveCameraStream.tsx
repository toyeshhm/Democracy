import { useEffect, useRef, useState } from 'react'
import { cameraStreamUrl } from '../api'
import { useSignedUrl } from '../hooks/useSignedUrl'
import { DetectionOverlay, type DetectionBox } from './DetectionOverlay'

export type LiveDetectionBox = DetectionBox

export function LiveCameraStream({
  cameraId,
  onFrame,
  boxes = [],
}: {
  cameraId: string
  onFrame: (frame: Blob) => void
  boxes?: LiveDetectionBox[]
}) {
  const imageRef = useRef<HTMLImageElement>(null)
  const samplingRef = useRef(false)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [attempt, setAttempt] = useState(0)
  const src = useSignedUrl(cameraStreamUrl(cameraId), attempt)
  useEffect(() => {
    const timer = setInterval(() => {
      const image = imageRef.current
      if (!image?.naturalWidth || samplingRef.current) return
      samplingRef.current = true
      const canvas = canvasRef.current ?? document.createElement('canvas')
      canvasRef.current = canvas
      canvas.width = image.naturalWidth
      canvas.height = image.naturalHeight
      const context = canvas.getContext('2d')
      if (!context) {
        samplingRef.current = false
        return
      }
      context.drawImage(image, 0, 0, canvas.width, canvas.height)
      canvas.toBlob((blob) => {
        samplingRef.current = false
        if (blob) onFrame(blob)
      }, 'image/jpeg', 0.75)
    }, 120)
    return () => clearInterval(timer)
  }, [cameraId, onFrame])

  return (
    <div className="relative mx-auto flex w-fit max-w-full justify-center overflow-hidden rounded-md">
      <img
        ref={imageRef}
        src={src}
        // A dropped stream cannot reconnect on an expired signature: sign again.
        onError={() => setTimeout(() => setAttempt((n) => n + 1), 2000)}
        crossOrigin="anonymous"
        alt="live camera preview"
        className="block max-h-72 max-w-full object-contain"
      />
      <DetectionOverlay mediaRef={imageRef} boxes={boxes} compact />
    </div>
  )
}
