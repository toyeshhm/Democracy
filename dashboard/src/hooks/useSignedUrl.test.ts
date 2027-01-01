import { renderHook, waitFor } from '@testing-library/react'
import { expect, it } from 'vitest'
import { useSignedUrl } from './useSignedUrl'

// Our images are signed for two minutes, so an address from before a pause is dead.
it('never shows the address from before a pause', async () => {
  const url = 'https://images.example/a.jpg'
  const seen: Array<string | undefined> = []
  const { result, rerender } = renderHook(
    ({ at }: { at: string | undefined }) => {
      const signed = useSignedUrl(at)
      seen.push(signed)
      return signed
    },
    { initialProps: { at: url as string | undefined } },
  )
  await waitFor(() => expect(result.current).toBe(url))
  rerender({ at: undefined })
  seen.length = 0
  rerender({ at: url })
  expect(seen[0]).toBeUndefined()
  await waitFor(() => expect(result.current).toBe(url))
})
