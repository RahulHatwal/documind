"""parse -> chunk -> embed + BM25 encode -> upsert. Runs as a background task."""

import logging
import time

from langsmith import traceable

from app.config import Settings
from app.db import DB
from app.ingestion.chunker import Chunk, recursive_chunks, semantic_chunks
from app.ingestion.parser import parse_file
from app.retrieval.store import VectorStore

log = logging.getLogger(__name__)


def make_chunks(pages, settings: Settings, embeddings, strategy: str | None = None) -> list[Chunk]:
    strategy = strategy or settings.chunking_strategy
    if strategy == "semantic":
        return semantic_chunks(
            pages,
            embeddings,
            max_chars=settings.chunk_size,
            min_chars=settings.min_chunk_chars,
            percentile=settings.semantic_breakpoint_percentile,
        )
    return recursive_chunks(pages, settings.chunk_size, settings.chunk_overlap)


@traceable(name="ingest_document")
async def ingest_document(*, doc_id: str, owner_id: str, title: str, path: str, settings: Settings, store: VectorStore, db: DB | None = None) -> int:
    t0 = time.perf_counter()
    try:
        pages = parse_file(path)
        if not pages:
            raise ValueError("No extractable text (scanned PDF? OCR is not enabled)")
        chunks = make_chunks(pages, settings, store.embeddings)
        n = await store.upsert_chunks(chunks, doc_id=doc_id, doc_title=title, owner_id=owner_id)
        if db:
            await db.update_document(doc_id, status="ready", pages=len(pages), chunks=n)
        log.info("ingested %s: %d pages, %d chunks in %.1fs", title, len(pages), n, time.perf_counter() - t0)
        return n
    except Exception as e:
        log.exception("ingestion failed for %s", doc_id)
        if db:
            await db.update_document(doc_id, status="failed", error=str(e)[:500])
        raise
