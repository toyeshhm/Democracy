import { useEffect, useState } from 'react'
import { signedUrl } from '../api'

// `url` made loadable by an <img>, or undefined while it is being signed or if
// signing failed. Bump `attempt` to sign again.
export function useSignedUrl(url: string | undefined, attempt = 0): string | undefined {
  const [signed, setSigned] = useState<{ from: string; to: string }>()
  useEffect(() => {
    if (!url) return
    let cancelled = false
    let retry: ReturnType<typeof setTimeout> | undefined
    const sign = () => {
      signedUrl(url).then(
        (to) => {
          if (!cancelled) setSigned({ from: url, to })
        },
        () => {
          if (!cancelled) retry = setTimeout(sign, 3000)
        },
      )
    }
    sign()
    return () => {
      cancelled = true
      clearTimeout(retry)
      setSigned(undefined) // it expires, so never show it again after a pause
    }
  }, [url, attempt])
  return signed && signed.from === url ? signed.to : undefined
}
