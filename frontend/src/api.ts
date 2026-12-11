export type Doc = {
  id: string; title: string; filename: string; status: 'processing' | 'ready' | 'failed'
  pages: number; chunks: number; error?: string | null; created_at: number
}
export type Citation = {
  n: number; doc_id: string; doc_title: string; page_start: number; page_end: number
  page_label: string; snippet: string; source: 'document' | 'web'; url?: string | null
}
export type Step = { node: string; detail: string; [k: string]: unknown }
export type Final = {
  answer: string; citations: Citation[]; used_web: boolean; grounded: boolean | null; blocked: boolean
  queries: string[]; attempts: number; latency_ms: number
  usage: { input_tokens: number; output_tokens: number; total_tokens: number }
}

const TOKEN_KEY = 'documind_token'
export const auth = {
  get: () => localStorage.getItem(TOKEN_KEY),
  set: (t: string) => localStorage.setItem(TOKEN_KEY, t),
  clear: () => localStorage.removeItem(TOKEN_KEY),
}

async function req<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers)
  const t = auth.get()
  if (t) headers.set('Authorization', `Bearer ${t}`)
  if (init.body && !(init.body instanceof FormData)) headers.set('Content-Type', 'application/json')
  const r = await fetch(path, { ...init, headers })
  if (r.status === 401) { auth.clear(); window.dispatchEvent(new Event('documind:logout')) }
  if (!r.ok) {
    const body = await r.json().catch(() => ({}))
    const d = body.detail
    throw new Error(typeof d === 'string' ? d : Array.isArray(d) ? d.map((x: { msg: string }) => x.msg).join(', ') : r.statusText)
  }
  return (r.status === 204 ? undefined : r.json()) as T
}

export const api = {
  login: (email: string, password: string, register = false) =>
    req<{ access_token: string; user: { email: string } }>(`/api/auth/${register ? 'register' : 'login'}`, {
      method: 'POST', body: JSON.stringify({ email, password }),
    }),
  me: () => req<{ email: string }>('/api/auth/me'),
  docs: () => req<Doc[]>('/api/documents'),
  upload: (file: File) => { const f = new FormData(); f.append('file', file); return req<Doc>('/api/documents', { method: 'POST', body: f }) },
  remove: (id: string) => req<void>(`/api/documents/${id}`, { method: 'DELETE' }),
  fileUrl: async (id: string) => {
    const r = await fetch(`/api/documents/${id}/file`, { headers: { Authorization: `Bearer ${auth.get()}` } })
    if (!r.ok) throw new Error('Could not load file')
    return URL.createObjectURL(await r.blob())
  },
}

export type StreamHandlers = {
  onMeta?: (d: { conversation_id: string }) => void
  onStep?: (s: Step) => void
  onToken?: (t: string) => void
  onReset?: () => void
  onFinal?: (f: Final) => void
  onError?: (msg: string) => void
}

/** POST + Server-Sent Events. EventSource can't send a body or auth header, so we parse the stream ourselves. */
export async function streamChat(
  body: { question: string; conversation_id?: string; doc_ids?: string[]; allow_web: boolean },
  h: StreamHandlers,
  signal?: AbortSignal,
) {
  const r = await fetch('/api/chat/stream', {
    method: 'POST', signal,
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${auth.get()}` },
    body: JSON.stringify(body),
  })
  if (!r.ok || !r.body) { h.onError?.(r.status === 401 ? 'Session expired, please sign in again.' : `Request failed (${r.status})`); return }
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader()
  let buf = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buf += value.replace(/\r\n/g, '\n')
    let i
    while ((i = buf.indexOf('\n\n')) >= 0) {
      const raw = buf.slice(0, i); buf = buf.slice(i + 2)
      let event = 'message'; const data: string[] = []
      for (const line of raw.split('\n')) {
        if (line.startsWith('event:')) event = line.slice(6).trim()
        else if (line.startsWith('data:')) data.push(line.slice(5).trimStart())
      }
      if (!data.length) continue
      const payload = JSON.parse(data.join('\n'))
      if (event === 'meta') h.onMeta?.(payload)
      else if (event === 'step') h.onStep?.(payload)
      else if (event === 'token') h.onToken?.(payload.t)
      else if (event === 'reset') h.onReset?.()
      else if (event === 'final') h.onFinal?.(payload)
      else if (event === 'error') h.onError?.(payload.message)
    }
  }
}
