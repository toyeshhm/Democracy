import { FormEvent, useState } from 'react'
import { ArrowLeft, ArrowRight, Check, Eye, EyeOff, LockKeyhole, ScanLine } from 'lucide-react'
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
    <main className="login-shell">
      <section className="login-context">
        <button className="login-back" onClick={onBack}><ArrowLeft /> Back to Democracy</button>
        <div className="login-context-copy">
          <div className="brand-lockup brand-lockup-light">
            <span className="brand-mark"><ScanLine /></span><span>Democracy</span>
          </div>
          <h1>Your cameras see motion.<br /><em>Democracy sees context.</em></h1>
          <p>Review detections, inspect evidence, and control every workflow from one accountable workspace.</p>
          <div className="login-proof-list">
            <span><Check /> Live, backend-authoritative event feed</span>
            <span><Check /> Grounded object and movement tracking</span>
            <span><Check /> Inspectable workflow execution</span>
          </div>
        </div>
        <div className="login-frame" aria-hidden="true">
          <div className="login-frame-grid" />
          <span className="login-frame-corner top-left" />
          <span className="login-frame-corner top-right" />
          <span className="login-frame-corner bottom-left" />
          <span className="login-frame-corner bottom-right" />
          <span className="login-scan-line" />
        </div>
        <p className="login-context-foot">ACCOUNTABLE VISION INFRASTRUCTURE · 2026</p>
      </section>

      <section className="login-panel">
        <form className="login-form" onSubmit={submit} noValidate>
          <div className="login-form-heading">
            <span className="login-icon"><LockKeyhole /></span>
            <p>Workspace access</p>
            <h2>Welcome back.</h2>
            <span>Enter the API token this server was started with.</span>
          </div>

          <div className="login-fields">
            <div className="login-field">
              <Label htmlFor="token">API token</Label>
              <div className="password-field">
                <Input
                  id="token"
                  type={showToken ? 'text' : 'password'}
                  autoComplete="off"
                  spellCheck={false}
                  value={token}
                  onChange={(event) => setToken(event.target.value)}
                />
                <button type="button" onClick={() => setShowToken((value) => !value)} aria-label={showToken ? 'Hide token' : 'Show token'}>
                  {showToken ? <EyeOff /> : <Eye />}
                </button>
              </div>
            </div>
          </div>

          {error ? <p className="login-error" role="alert">{error}</p> : null}
          <button className="login-submit" type="submit" disabled={checking}>Sign in to Democracy <ArrowRight /></button>
          <p className="preview-notice">
            This is the <strong>API_TOKEN</strong> value from your .env file. It is kept in this browser tab only.
          </p>
        </form>
      </section>
    </main>
  )
}
