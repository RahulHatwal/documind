"""Chunking strategies.

semantic  - split into sentences, embed a sliding window around each sentence, and
            start a new chunk where the cosine distance between neighbours jumps above
            the Nth percentile (topic shift). Size bounds keep chunks usable.
recursive - LangChain's RecursiveCharacterTextSplitter per page (baseline for evals).

Chunks remember the page(s) they came from so answers can cite "p. 4".
"""

import re
from dataclasses import dataclass

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.parser import Page

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n{2,}")


@dataclass
class Chunk:
    text: str
    page_start: int
    page_end: int
    index: int = 0


def split_sentences(pages: list[Page], max_chars: int = 1000) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    hard = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=0)
    for p in pages:
        text = re.sub(r"[ \t]+", " ", p.text)
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)  # join hard-wrapped lines
        for s in _SENT.split(text):
            s = s.strip()
            if len(s) > max_chars:  # tables / run-on text without punctuation
                out.extend((piece, p.number) for piece in hard.split_text(s))
            elif s:
                out.append((s, p.number))
    return out


def recursive_chunks(pages: list[Page], size: int, overlap: int) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    chunks = [Chunk(t, p.number, p.number) for p in pages for t in splitter.split_text(p.text)]
    for i, c in enumerate(chunks):
        c.index = i
    return chunks


def semantic_chunks(
    pages: list[Page],
    embeddings: Embeddings,
    max_chars: int = 1000,
    min_chars: int = 200,
    percentile: float = 90.0,
    window: int = 1,
) -> list[Chunk]:
    sents = split_sentences(pages, max_chars)
    if not sents:
        return []
    if len(sents) < 3:
        return [Chunk(" ".join(s for s, _ in sents), sents[0][1], sents[-1][1])]

    # Embed each sentence together with its neighbours to smooth noise.
    windows = [" ".join(s for s, _ in sents[max(0, i - window) : i + window + 1]) for i in range(len(sents))]
    vecs = np.array(embeddings.embed_documents(windows), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    distances = 1.0 - np.sum(vecs[:-1] * vecs[1:], axis=1)
    threshold = float(np.percentile(distances, percentile))

    chunks: list[Chunk] = []
    cur: list[tuple[str, int]] = []

    def flush():
        if cur:
            chunks.append(Chunk(" ".join(s for s, _ in cur), cur[0][1], cur[-1][1]))
            cur.clear()

    for i, (sent, page) in enumerate(sents):
        cur_len = sum(len(s) + 1 for s, _ in cur)
        if cur and cur_len + len(sent) > max_chars:
            flush()
        cur.append((sent, page))
        cur_len += len(sent) + 1
        is_break = i < len(distances) and distances[i] > threshold
        if is_break and cur_len >= min_chars:
            flush()
    flush()

    # Merge a too-small tail into the previous chunk.
    if len(chunks) > 1 and len(chunks[-1].text) < min_chars // 2:
        tail = chunks.pop()
        chunks[-1].text += " " + tail.text
        chunks[-1].page_end = tail.page_end
    for i, c in enumerate(chunks):
        c.index = i
    return chunks
