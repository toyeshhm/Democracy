import { FormEvent, useState } from 'react'
import { Eye, EyeOff } from 'lucide-react'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { tokenProblem } from '../api'

export function Login({
  onBack,
  onSignIn,
}: {
  onBack: () => void
  onSignIn: (token: string) => void
}) {
  const [token, setToken] = useState('')
  const [showToken, setShowToken] = useState(false)
  const [checking, setChecking] = useState(false)
  const [error, setError] = useState('')

  const submit = async (event: FormEvent) => {
    event.preventDefault()
    const value = token.trim()
    if (!value) {
      setError('Enter the API token.')
      return
    }
    setError('')
    setChecking(true)
    const problem = await tokenProblem(value)
    setChecking(false)
    if (problem) setError(problem)
    else onSignIn(value)
  }

  return (
    <main
      className="flex min-h-svh items-center bg-[#050807] bg-cover bg-[70%_50%] p-5 md:p-14"
      style={{ backgroundImage: 'url(/film/wide/030.webp)' }}
    >
      <form className="w-full max-w-md bg-card p-7 shadow-2xl md:p-10" onSubmit={submit} noValidate>
        <button type="button" className="mb-10 text-base underline-offset-4 hover:underline" onClick={onBack}>
          Back to Democracy
        </button>
        <h1 className="text-5xl font-bold">Sign in</h1>
        <p className="mt-4 text-base text-muted-foreground">
          Use the <b className="font-mono text-foreground">API_TOKEN</b> from your .env file. It stays in this browser
          tab.
        </p>

        <Label htmlFor="token" className="mt-8 mb-2 text-base">API token</Label>
        <div className="relative">
          <Input
            id="token"
            className="h-12 pr-12 text-base"
            type={showToken ? 'text' : 'password'}
            autoComplete="off"
            spellCheck={false}
            value={token}
            onChange={(event) => setToken(event.target.value)}
          />
          <button
            type="button"
            className="absolute inset-y-0 right-0 grid w-12 place-items-center"
            onClick={() => setShowToken((value) => !value)}
            aria-label={showToken ? 'Hide token' : 'Show token'}
          >
            {showToken ? <EyeOff className="size-5" /> : <Eye className="size-5" />}
          </button>
        </div>
        {error ? <p className="mt-3 text-base text-destructive" role="alert">{error}</p> : null}
        <Button className="mt-6 h-12 w-full text-base" type="submit" disabled={checking}>
          Sign in to Democracy
        </Button>
        <p className="mt-6 text-base">
          No server yet? <a className="underline underline-offset-4" href="/demo">Watch a recorded run</a>.
        </p>
      </form>
    </main>
  )
}
