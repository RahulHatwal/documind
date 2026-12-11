"""External tools the agent can fall back to."""

import logging

from langsmith import traceable

from app.retrieval.store import RetrievedChunk

log = logging.getLogger(__name__)


class WebSearchTool:
    """Tavily search: returns LLM-ready snippets, used when the documents don't cover a question."""

    def __init__(self, api_key: str, max_results: int = 4):
        from tavily import AsyncTavilyClient

        self.client = AsyncTavilyClient(api_key=api_key)
        self.max_results = max_results

    @traceable(run_type="tool", name="web_search")
    async def search(self, query: str) -> list[RetrievedChunk]:
        try:
            res = await self.client.search(query, max_results=self.max_results, search_depth="basic")
        except Exception as e:
            log.warning("web search failed: %s", e)
            return []
        return [
            RetrievedChunk(
                id=f"web:{r['url']}",
                text=r.get("content", ""),
                doc_id="web",
                doc_title=r.get("title") or r["url"],
                page_start=0,
                page_end=0,
                score=float(r.get("score", 0.0)),
                source="web",
                url=r["url"],
            )
            for r in res.get("results", [])
        ]
