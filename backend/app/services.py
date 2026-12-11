"""Wires the app's singletons together (simple DI container)."""

from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel

from app.agent.graph import build_graph
from app.agent.tools import WebSearchTool
from app.config import Settings
from app.db import DB
from app.llm import get_chat_model, get_embeddings
from app.retrieval.rerank import build_reranker
from app.retrieval.retriever import Retriever
from app.retrieval.store import VectorStore


@dataclass
class Services:
    settings: Settings
    db: DB
    llm: BaseChatModel
    store: VectorStore
    retriever: Retriever
    graph: object


async def build_services(settings: Settings, checkpointer=None, store: VectorStore | None = None) -> Services:
    db = DB(settings.users_db_path)
    await db.init()
    llm = get_chat_model()
    store = store or VectorStore(settings, get_embeddings())
    await store.ensure_collection()
    reranker = build_reranker(settings.reranker, settings.cross_encoder_model, llm)
    retriever = Retriever(settings, store, reranker)
    web = WebSearchTool(settings.tavily_api_key) if settings.enable_web_search and settings.tavily_api_key else None
    graph = build_graph(settings=settings, llm=llm, retriever=retriever, web_search=web, checkpointer=checkpointer)
    return Services(settings, db, llm, store, retriever, graph)
