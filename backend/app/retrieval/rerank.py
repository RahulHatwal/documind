"""Second-stage rerankers.

Bi-encoders (embeddings) encode query and passage separately, so they are fast but
coarse. A cross-encoder reads query+passage *together* and outputs a relevance
score, which is far more precise but O(n) model calls, so it is only run on the
~20 fused candidates, not the whole corpus.
"""

import asyncio
import logging

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from app.retrieval.store import RetrievedChunk

log = logging.getLogger(__name__)


class Reranker:
    async def rerank(self, query: str, chunks: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        return chunks[:top_k]


class CrossEncoderReranker(Reranker):
    """ms-marco-MiniLM-L-6-v2 via fastembed (ONNX, CPU, ~80 MB, no torch)."""

    def __init__(self, model_name: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model = TextCrossEncoder(model_name)

    async def rerank(self, query, chunks, top_k):
        if not chunks:
            return []
        scores = await asyncio.to_thread(lambda: list(self.model.rerank(query, [c.text for c in chunks])))
        for c, s in zip(chunks, scores):
            c.rerank_score = float(s)
        return sorted(chunks, key=lambda c: c.rerank_score, reverse=True)[:top_k]


class _Score(BaseModel):
    score: int = Field(description="0 = unrelated, 10 = directly answers the question")


class LLMReranker(Reranker):
    """Pointwise LLM scoring. No local model needed, but costs one call per chunk."""

    def __init__(self, llm: BaseChatModel):
        self.scorer = llm.with_structured_output(_Score)

    async def rerank(self, query, chunks, top_k):
        async def score(c: RetrievedChunk) -> float:
            r = await self.scorer.ainvoke(
                f"Rate how well the passage answers the question.\n<question>{query}</question>\n<passage>{c.text}</passage>"
            )
            return float(min(10, max(0, r.score)))

        scores = await asyncio.gather(*(score(c) for c in chunks))
        for c, s in zip(chunks, scores):
            c.rerank_score = s
        return sorted(chunks, key=lambda c: c.rerank_score, reverse=True)[:top_k]


def build_reranker(kind: str, model_name: str, llm: BaseChatModel | None = None) -> Reranker:
    if kind == "cross_encoder":
        try:
            return CrossEncoderReranker(model_name)
        except Exception as e:  # model download blocked, offline CI, etc.
            log.warning("Cross-encoder unavailable (%s); falling back to fusion order", e)
            return Reranker()
    if kind == "llm" and llm is not None:
        return LLMReranker(llm)
    return Reranker()
