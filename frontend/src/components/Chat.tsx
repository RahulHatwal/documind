import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import { streamChat, type Citation, type Final, type Step } from '../api'

export type Turn = { role: 'user' | 'assistant'; content: string; steps?: Step[]; final?: Final; error?: string; streaming?: boolean }

const NODE_LABEL: Record<string, string> = {
  guard: 'Guardrails', rewrite: 'Query rewrite', retrieve: 'Hybrid retrieval', grade: 'Relevance grading',
  web_search: 'Web search', generate: 'Answer', self_check: 'Self-check',
}

function Steps({ steps, open }: { steps: Step[]; open: boolean }) {
  return (
    <details className="steps" open={open}>
      <summary>Agent trace ({steps.length} steps)</summary>
      <ol>{steps.map((s, i) => <li key={i}><b>{NODE_LABEL[s.node] ?? s.node}</b> {s.detail}</li>)}</ol>
    </details>
  )
}

function Answer({ text, citations, onCite }: { text: string; citations: Citation[]; onCite: (c: Citation) => void }) {
  const byN = new Map(citations.map(c => [c.n, c]))
  const md = text.replace(/\[(\d+)\]/g, (m, n) => (byN.has(Number(n)) ? `[${n}](#cite-${n})` : m))
  return (
    <ReactMarkdown
      components={{
        a: ({ href, children }) => {
          const m = href?.match(/^#cite-(\d+)$/)
          if (m) {
            const c = byN.get(Number(m[1]))!
            return <button className="cite" title={`${c.doc_title}, ${c.page_label}`} onClick={() => onCite(c)}>{children}</button>
          }
          return <a href={href} target="_blank" rel="noreferrer">{children}</a>
        },
      }}
    >{md}</ReactMarkdown>
  )
}

type Props = {
  turns: Turn[]; setTurns: React.Dispatch<React.SetStateAction<Turn[]>>
  conversationId?: string; setConversationId: (id: string) => void
  docIds: string[]; onCite: (c: Citation) => void; hasDocs: boolean
}

export function Chat({ turns, setTurns, conversationId, setConversationId, docIds, onCite, hasDocs }: Props) {
  const [q, setQ] = useState('')
  const [allowWeb, setAllowWeb] = useState(true)
  const [busy, setBusy] = useState(false)
  const abort = useRef<AbortController | null>(null)
  const bottom = useRef<HTMLDivElement>(null)
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth' }) }, [turns])

  const patchLast = (f: (t: Turn) => Turn) => setTurns(ts => [...ts.slice(0, -1), f(ts[ts.length - 1])])

  async function send(e?: React.FormEvent) {
    e?.preventDefault()
    const question = q.trim()
    if (!question || busy) return
    setQ(''); setBusy(true)
    setTurns(ts => [...ts, { role: 'user', content: question }, { role: 'assistant', content: '', steps: [], streaming: true }])
    abort.current = new AbortController()
    try {
      await streamChat({ question, conversation_id: conversationId, doc_ids: docIds, allow_web: allowWeb }, {
        onMeta: d => setConversationId(d.conversation_id),
        onStep: s => patchLast(t => ({ ...t, steps: [...(t.steps ?? []), s] })),
        onToken: tok => patchLast(t => ({ ...t, content: t.content + tok })),
        onReset: () => patchLast(t => ({ ...t, content: '' })),
        onFinal: f => patchLast(t => ({ ...t, content: f.answer, final: f, streaming: false })),
        onError: m => patchLast(t => ({ ...t, error: m, streaming: false })),
      }, abort.current.signal)
    } catch (err) {
      if ((err as Error).name !== 'AbortError') patchLast(t => ({ ...t, error: 'Connection lost.', streaming: false }))
    } finally {
      patchLast(t => ({ ...t, streaming: false })); setBusy(false)
    }
  }

  return (
    <main className="chat">
      <div className="messages">
        {turns.length === 0 && (
          <div className="empty">
            <h2>Ask your documents anything</h2>
            <p className="muted">{hasDocs ? 'Try: "What is the hotel limit in high-cost cities and who approves business class?"' : 'Upload a PDF on the left to get started.'}</p>
          </div>
        )}
        {turns.map((t, i) => (
          <div key={i} className={`turn ${t.role}`}>
            {t.role === 'user' ? <div className="bubble">{t.content}</div> : (
              <div className="bubble">
                {t.steps && t.steps.length > 0 && <Steps steps={t.steps} open={!!t.streaming} />}
                {t.content
                  ? <Answer text={t.content} citations={t.final?.citations ?? []} onCite={onCite} />
                  : t.streaming && <div className="typing">Thinking…</div>}
                {t.error && <div className="error">{t.error}</div>}
                {t.final && !t.final.blocked && (
                  <div className="meta small muted">
                    {t.final.used_web && <span className="badge web">web</span>}
                    {t.final.grounded === true && <span className="badge ok">grounded</span>}
                    {t.final.grounded === false && <span className="badge warn">partly unverified</span>}
                    <span>{(t.final.latency_ms / 1000).toFixed(1)}s</span>
                    {t.final.usage.total_tokens > 0 && <span>{t.final.usage.total_tokens.toLocaleString()} tokens</span>}
                    {t.final.citations.map(c => (
                      <button key={c.n} className="source-chip" onClick={() => onCite(c)}>[{c.n}] {c.doc_title} · {c.page_label}</button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        ))}
        <div ref={bottom} />
      </div>
      <form className="composer" onSubmit={send}>
        <textarea
          value={q} placeholder="Ask a question about your documents…" rows={2}
          onChange={e => setQ(e.target.value)}
          onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) send(e) }}
        />
        <div className="composer-actions">
          <label className="small"><input type="checkbox" checked={allowWeb} onChange={e => setAllowWeb(e.target.checked)} /> Web fallback</label>
          {busy ? <button type="button" onClick={() => abort.current?.abort()}>Stop</button> : <button disabled={!q.trim()}>Send</button>}
        </div>
      </form>
    </main>
  )
}
