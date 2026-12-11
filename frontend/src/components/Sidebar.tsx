import { useRef, useState } from 'react'
import { api, type Doc } from '../api'

type Props = {
  docs: Doc[]; selected: Set<string>; onToggle: (id: string) => void; refresh: () => void
  onNewChat: () => void; email: string; onLogout: () => void
}

export function Sidebar({ docs, selected, onToggle, refresh, onNewChat, email, onLogout }: Props) {
  const input = useRef<HTMLInputElement>(null)
  const [error, setError] = useState('')
  const [drag, setDrag] = useState(false)

  async function upload(files: FileList | null) {
    if (!files) return
    setError('')
    for (const f of Array.from(files)) {
      try { await api.upload(f) } catch (e) { setError(`${f.name}: ${(e as Error).message}`) }
    }
    refresh()
  }

  return (
    <aside className="sidebar">
      <div className="brand">DocuMind</div>
      <button onClick={onNewChat}>+ New chat</button>
      <div
        className={`drop ${drag ? 'over' : ''}`}
        onClick={() => input.current?.click()}
        onDragOver={e => { e.preventDefault(); setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={e => { e.preventDefault(); setDrag(false); upload(e.dataTransfer.files) }}
      >
        Drop PDFs here or click to upload
        <input ref={input} type="file" accept=".pdf,.txt,.md" multiple hidden onChange={e => upload(e.target.files)} />
      </div>
      {error && <div className="error small">{error}</div>}
      <div className="section-title">Documents {selected.size > 0 && <span className="muted">({selected.size} selected)</span>}</div>
      <ul className="docs">
        {docs.length === 0 && <li className="muted small">No documents yet.</li>}
        {docs.map(d => (
          <li key={d.id} className={d.status}>
            <label title={d.error ?? ''}>
              <input type="checkbox" disabled={d.status !== 'ready'} checked={selected.has(d.id)} onChange={() => onToggle(d.id)} />
              <span className="doc-title">{d.title}</span>
            </label>
            <span className="small muted">
              {d.status === 'ready' ? `${d.pages} p · ${d.chunks} chunks` : d.status === 'failed' ? 'failed' : 'indexing…'}
            </span>
            <button className="icon" title="Delete" onClick={async () => { await api.remove(d.id); refresh() }}>×</button>
          </li>
        ))}
      </ul>
      <p className="small muted">No selection = search all documents.</p>
      <div className="user small"><span>{email}</span><button className="link" onClick={onLogout}>Sign out</button></div>
    </aside>
  )
}
