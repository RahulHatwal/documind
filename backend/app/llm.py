"""Provider factory: one env var (LLM_PROVIDER) switches Azure OpenAI / OpenAI / offline fake.

Everything else in the app depends only on LangChain's BaseChatModel / Embeddings
interfaces, so swapping providers never touches agent or retrieval code.
"""

from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.config import get_settings


@lru_cache
def get_chat_model(streaming: bool = True) -> BaseChatModel:
    s = get_settings()
    if s.llm_provider == "azure":
        from langchain_openai import AzureChatOpenAI

        return AzureChatOpenAI(
            azure_endpoint=s.azure_openai_endpoint,
            api_key=s.azure_openai_api_key,
            api_version=s.azure_openai_api_version,
            azure_deployment=s.azure_chat_deployment,
            temperature=s.temperature,
            streaming=streaming,
            stream_usage=True,
            max_retries=3,
        )
    if s.llm_provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            api_key=s.openai_api_key,
            model=s.openai_chat_model,
            temperature=s.temperature,
            streaming=streaming,
            stream_usage=True,
            max_retries=3,
        )
    from app.fakes import FakeChatModel

    return FakeChatModel()


@lru_cache
def get_embeddings() -> Embeddings:
    s = get_settings()
    if s.llm_provider == "azure":
        from langchain_openai import AzureOpenAIEmbeddings

        return AzureOpenAIEmbeddings(
            azure_endpoint=s.azure_openai_endpoint,
            api_key=s.azure_openai_api_key,
            api_version=s.azure_openai_api_version,
            azure_deployment=s.azure_embedding_deployment,
            dimensions=s.embedding_dim,
        )
    if s.llm_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(api_key=s.openai_api_key, model=s.openai_embedding_model, dimensions=s.embedding_dim)
    from app.fakes import HashingEmbeddings

    return HashingEmbeddings(dim=s.embedding_dim)
