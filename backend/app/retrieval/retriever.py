"""Multi-query retrieval: run every rewritten sub-query, union the results,
then rerank the union against the full standalone question."""

import asyncio

from langsmith import traceable

from app.config import Settings
from app.retrieval.rerank import Reranker
from app.retrieval.store import RetrievedChunk, VectorStore


class Retriever:
    def __init__(self, settings: Settings, store: VectorStore, reranker: Reranker):
        self.s, self.store, self.reranker = settings, store, reranker

    @traceable(run_type="retriever", name="hybrid_retrieve")
    async def retrieve(
        self,
        question: str,
        queries: list[str],
        *,
        owner_id: str,
        doc_ids: list[str] | None = None,
        exclude_ids: set[str] | None = None,
        mode: str | None = None,
    ) -> list[RetrievedChunk]:
        results = await asyncio.gather(*(self.store.search(q, owner_id=owner_id, doc_ids=doc_ids, mode=mode) for q in queries))
        merged: dict[str, RetrievedChunk] = {}
        for hits in results:
            for h in hits:
                if exclude_ids and h.id in exclude_ids:
                    continue
                if h.id in merged:
                    merged[h.id].score = max(merged[h.id].score, h.score)
                    merged[h.id].matched_queries += h.matched_queries
                else:
                    merged[h.id] = h
        candidates = sorted(merged.values(), key=lambda c: c.score, reverse=True)[: self.s.fused_k]
        return await self.reranker.rerank(question, candidates, self.s.top_k)
