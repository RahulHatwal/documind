import { useState } from 'react'
import { api, auth } from '../api'

export function Login({ onDone }: { onDone: (email: string) => void }) {
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [register, setRegister] = useState(false)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function submit(e: React.FormEvent) {
    e.preventDefault(); setBusy(true); setError('')
    try {
      const r = await api.login(email, password, register)
      auth.set(r.access_token); onDone(r.user.email)
    } catch (err) { setError((err as Error).message) } finally { setBusy(false) }
  }

  return (
    <div className="login">
      <form onSubmit={submit} className="card">
        <h1>DocuMind</h1>
        <p className="muted">Ask questions about your documents. Every answer cites its page.</p>
        <label>Email<input type="email" value={email} onChange={e => setEmail(e.target.value)} required autoFocus /></label>
        <label>Password<input type="password" value={password} onChange={e => setPassword(e.target.value)} minLength={8} required /></label>
        {error && <div className="error">{error}</div>}
        <button disabled={busy}>{busy ? 'Please wait…' : register ? 'Create account' : 'Sign in'}</button>
        <button type="button" className="link" onClick={() => setRegister(!register)}>
          {register ? 'Have an account? Sign in' : 'New here? Create an account'}
        </button>
      </form>
    </div>
  )
}
