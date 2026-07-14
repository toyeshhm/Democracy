import { FormEvent, useState } from 'react'
import { ArrowLeft, ArrowRight, Check, Eye, EyeOff, LockKeyhole, ScanLine } from 'lucide-react'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'

export interface AuthSession {
  email: string
  signedInAt: string
}

export function Login({
  onBack,
  onSignIn,
}: {
  onBack: () => void
  onSignIn: (session: AuthSession) => void
}) {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [error, setError] = useState('')

  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (!/^\S+@\S+\.\S+$/.test(email.trim())) {
      setError('Enter a valid work email.')
      return
    }
    if (password.length < 8) {
      setError('Password must be at least 8 characters.')
      return
    }
    setError('')
    onSignIn({ email: email.trim().toLowerCase(), signedInAt: new Date().toISOString() })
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
            <span>Enter your credentials to open the control room.</span>
          </div>

          <div className="login-fields">
            <div className="login-field">
              <Label htmlFor="email">Work email</Label>
              <Input
                id="email"
                type="email"
                autoComplete="email"
                placeholder="you@organization.com"
                value={email}
                onChange={(event) => setEmail(event.target.value)}
              />
            </div>
            <div className="login-field">
              <div className="login-label-row"><Label htmlFor="password">Password</Label><button type="button" onClick={() => setError('Password recovery requires a connected identity provider.')}>Forgot password?</button></div>
              <div className="password-field">
                <Input
                  id="password"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete="current-password"
                  placeholder="At least 8 characters"
                  value={password}
                  onChange={(event) => setPassword(event.target.value)}
                />
                <button type="button" onClick={() => setShowPassword((value) => !value)} aria-label={showPassword ? 'Hide password' : 'Show password'}>
                  {showPassword ? <EyeOff /> : <Eye />}
                </button>
              </div>
            </div>
          </div>

          {error ? <p className="login-error" role="alert">{error}</p> : null}
          <button className="login-submit" type="submit">Sign in to Democracy <ArrowRight /></button>
          <p className="preview-notice">
            <strong>Preview access.</strong> This build stores a local browser session. Connect your identity provider before production deployment.
          </p>
        </form>
      </section>
    </main>
  )
}
