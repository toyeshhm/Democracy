import { render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { useStore } from '../store'
import { Testing } from './Testing'

function Page() {
  return <Testing store={useStore()} />
}

describe('Testing session draft', () => {
  afterEach(() => localStorage.clear())

  // The console has no event-type picker, so a saved draft must not select targeted mode.
  it('stays in discovery mode whatever an old draft says', () => {
    localStorage.setItem(
      'democracy.testing.session.v1',
      JSON.stringify({ discover: false, selected: ['spill'] }),
    )
    render(<Page />)
    expect(screen.getByRole('button', { name: /discover events/i })).toBeInTheDocument()
  })
})
