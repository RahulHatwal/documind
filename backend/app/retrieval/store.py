"""Qdrant collection with two named vectors per chunk:

  dense  - LLM embedding (semantic similarity)
  bm25   - sparse term weights, IDF applied by Qdrant (keyword match)

Hybrid search runs both as prefetches and fuses them server-side with
Reciprocal Rank Fusion: score = sum 1/(k + rank). RRF needs no score
normalisation, which matters because cosine and BM25 scores live on different scales.
"""

import uuid
from dataclasses import dataclass, field

from langchain_core.embeddings import Embeddings
from qdrant_client import AsyncQdrantClient, models

from app.config import Settings
from app.ingestion.chunker import Chunk
from app.retrieval import sparse

DENSE, SPARSE = "dense", "bm25"


@dataclass
class RetrievedChunk:
    id: str
    text: str
    doc_id: str
    doc_title: str
    page_start: int
    page_end: int
    score: float = 0.0
    rerank_score: float | None = None
    source: str = "document"  # or "web"
    url: str | None = None
    matched_queries: list[str] = field(default_factory=list)

    @property
    def page_label(self) -> str:
        if self.source == "web":
            return "web"
        return f"p. {self.page_start}" if self.page_start == self.page_end else f"pp. {self.page_start}-{self.page_end}"


class VectorStore:
    def __init__(self, settings: Settings, embeddings: Embeddings, client: AsyncQdrantClient | None = None):
        self.s = settings
        self.embeddings = embeddings
        if client is not None:
            self.client = client
        elif settings.qdrant_url:
            self.client = AsyncQdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
        else:
            self.client = AsyncQdrantClient(path=settings.qdrant_path)
        self.collection = settings.collection_name

    async def ensure_collection(self) -> None:
        if await self.client.collection_exists(self.collection):
            return
        await self.client.create_collection(
            self.collection,
            vectors_config={DENSE: models.VectorParams(size=self.s.embedding_dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for key in ("owner_id", "doc_id"):
            await self.client.create_payload_index(self.collection, key, models.PayloadSchemaType.KEYWORD)

    async def upsert_chunks(self, chunks: list[Chunk], *, doc_id: str, doc_title: str, owner_id: str) -> int:
        if not chunks:
            return 0
        # Contextual header: the title is embedded with the text so "the leave policy says..."
        # matches chunks of a document *called* Leave Policy even if the chunk never names it.
        texts = [f"{doc_title}\n{c.text}" for c in chunks]
        vectors = await self.embeddings.aembed_documents(texts)
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{c.index}")),
                vector={DENSE: v, SPARSE: sparse.encode_document(t)},
                payload={
                    "text": c.text,
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "owner_id": owner_id,
                    "page_start": c.page_start,
                    "page_end": c.page_end,
                    "chunk_index": c.index,
                },
            )
            for c, v, t in zip(chunks, vectors, texts)
        ]
        for i in range(0, len(points), 128):
            await self.client.upsert(self.collection, points[i : i + 128])
        return len(points)

    async def delete_document(self, doc_id: str, owner_id: str) -> None:
        await self.client.delete(self.collection, points_selector=self._filter(owner_id, [doc_id]))

    @staticmethod
    def _filter(owner_id: str, doc_ids: list[str] | None) -> models.Filter:
        must: list[models.Condition] = [models.FieldCondition(key="owner_id", match=models.MatchValue(value=owner_id))]
        if doc_ids:
            must.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids)))
        return models.Filter(must=must)

    async def search(
        self, query: str, *, owner_id: str, doc_ids: list[str] | None = None, mode: str | None = None, limit: int | None = None
    ) -> list[RetrievedChunk]:
        mode = mode or self.s.retrieval_mode
        limit = limit or self.s.fused_k
        flt = self._filter(owner_id, doc_ids)
        sparse_q = sparse.encode_query(query)

        if mode == "sparse":
            res = await self.client.query_points(self.collection, query=sparse_q, using=SPARSE, query_filter=flt, limit=limit)
        else:
            dense_q = await self.embeddings.aembed_query(query)
            if mode == "dense":
                res = await self.client.query_points(self.collection, query=dense_q, using=DENSE, query_filter=flt, limit=limit)
            else:
                prefetch = [models.Prefetch(query=dense_q, using=DENSE, filter=flt, limit=self.s.prefetch_k)]
                if sparse_q.indices:
                    prefetch.append(models.Prefetch(query=sparse_q, using=SPARSE, filter=flt, limit=self.s.prefetch_k))
                res = await self.client.query_points(
                    self.collection,
                    prefetch=prefetch,
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    query_filter=flt,
                    limit=limit,
                )
        return [
            RetrievedChunk(
                id=str(p.id),
                text=p.payload["text"],
                doc_id=p.payload["doc_id"],
                doc_title=p.payload["doc_title"],
                page_start=p.payload["page_start"],
                page_end=p.payload["page_end"],
                score=p.score,
                matched_queries=[query],
            )
            for p in res.points
        ]
