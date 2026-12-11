import { useCallback, useEffect, useState } from 'react'
import { api, auth, type Citation, type Doc } from './api'
import { Chat, type Turn } from './components/Chat'
import { Login } from './components/Login'
import { Sidebar } from './components/Sidebar'
import { SourcePanel } from './components/SourcePanel'

export default function App() {
  const [email, setEmail] = useState<string | null>(null)
  const [docs, setDocs] = useState<Doc[]>([])
  const [selected, setSelected] = useState<Set<string>>(new Set())
  const [turns, setTurns] = useState<Turn[]>([])
  const [conversationId, setConversationId] = useState<string>()
  const [citation, setCitation] = useState<Citation | null>(null)

  useEffect(() => {
    if (auth.get()) api.me().then(u => setEmail(u.email)).catch(() => auth.clear())
    const out = () => setEmail(null)
    window.addEventListener('documind:logout', out)
    return () => window.removeEventListener('documind:logout', out)
  }, [])

  const refresh = useCallback(() => { api.docs().then(setDocs).catch(() => {}) }, [])
  useEffect(() => { if (email) refresh() }, [email, refresh])
  // Poll while any document is still being indexed.
  useEffect(() => {
    if (!docs.some(d => d.status === 'processing')) return
    const t = setInterval(refresh, 1500)
    return () => clearInterval(t)
  }, [docs, refresh])

  if (!email) return <Login onDone={setEmail} />

  return (
    <div className={`layout ${citation ? 'with-source' : ''}`}>
      <Sidebar
        docs={docs} selected={selected} refresh={refresh} email={email}
        onToggle={id => setSelected(s => { const n = new Set(s); if (n.has(id)) n.delete(id); else n.add(id); return n })}
        onNewChat={() => { setTurns([]); setConversationId(undefined); setCitation(null) }}
        onLogout={() => { auth.clear(); setEmail(null); setTurns([]) }}
      />
      <Chat
        turns={turns} setTurns={setTurns} conversationId={conversationId} setConversationId={setConversationId}
        docIds={[...selected]} onCite={setCitation} hasDocs={docs.some(d => d.status === 'ready')}
      />
      {citation && <SourcePanel citation={citation} onClose={() => setCitation(null)} />}
    </div>
  )
}
