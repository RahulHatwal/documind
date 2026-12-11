import { useEffect, useState } from 'react'
import { api, type Citation } from '../api'

export function SourcePanel({ citation, onClose }: { citation: Citation; onClose: () => void }) {
  const [url, setUrl] = useState<string>()
  useEffect(() => {
    if (citation.source !== 'document') return
    let u: string | undefined
    api.fileUrl(citation.doc_id).then(x => { u = x; setUrl(x) }).catch(() => setUrl(undefined))
    return () => { if (u) URL.revokeObjectURL(u) }
  }, [citation.doc_id, citation.source])

  return (
    <aside className="source-panel">
      <header>
        <div><strong>[{citation.n}] {citation.doc_title}</strong><div className="muted small">{citation.page_label}</div></div>
        <button className="icon" onClick={onClose}>×</button>
      </header>
      <blockquote>{citation.snippet}</blockquote>
      {citation.source === 'web' && citation.url && <a href={citation.url} target="_blank" rel="noreferrer">Open web source ↗</a>}
      {url && <iframe key={`${url}-${citation.page_start}`} title="document" src={`${url}#page=${citation.page_start}`} />}
    </aside>
  )
}
