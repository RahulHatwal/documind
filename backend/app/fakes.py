"""Offline provider (LLM_PROVIDER=fake) for tests, CI and demos without API keys.

It is deliberately simple but *behaves* like the real thing: hashing embeddings
give lexical similarity, the chat model streams tokens, and structured outputs
are produced by small heuristics that read the same XML-tagged prompts the real
LLM sees. This lets the whole graph run end to end in CI.
"""

import hashlib
import math
import re
from collections.abc import Iterator
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import RunnableLambda

from app.agent.schemas import ChunkGrade, GuardrailVerdict, RewrittenQuery, SelfCheck
from app.retrieval.sparse import tokenize

_INJECTION = re.compile(r"ignore (all|previous|the above)|system prompt|you are now|jailbreak", re.IGNORECASE)


class HashingEmbeddings(Embeddings):
    """Feature-hashed bag of stemmed tokens, L2-normalised. Similar wording -> similar vectors."""

    def __init__(self, dim: int = 1536):
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            vec[h % self.dim] += 1.0 if (h >> 64) & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def _tag(text: str, name: str) -> str:
    # Last occurrence: system prompts contain few-shot examples using the same tags.
    found = re.findall(rf"<{name}>(.*?)</{name}>", text, re.DOTALL)
    return found[-1].strip() if found else ""


def _to_text(inp: Any) -> str:
    if isinstance(inp, PromptValue):
        inp = inp.to_messages()
    if isinstance(inp, list):
        return "\n".join(m.content if isinstance(m, BaseMessage) else str(m) for m in inp)
    return str(inp)


def _overlap(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return len(ta & tb) / max(1, len(ta))


def _structured(schema: type, text: str):
    q = _tag(text, "question")
    if schema is GuardrailVerdict:
        if _INJECTION.search(q):
            return GuardrailVerdict(reasoning="Tries to override instructions.", category="prompt_injection")
        return GuardrailVerdict(reasoning="Ordinary question.", category="safe")
    if schema is RewrittenQuery:
        parts = [p.strip() for p in re.split(r"\band\b|;|\?", q) if len(p.split()) >= 3][:3] or [q]
        return RewrittenQuery(reasoning="Heuristic rewrite.", standalone_question=q, search_queries=parts)
    if schema is ChunkGrade:
        score = _overlap(q, _tag(text, "passage"))
        return ChunkGrade(reasoning=f"Token overlap {score:.2f}.", relevant=score >= 0.3)
    if schema is SelfCheck:
        return SelfCheck(reasoning="Extractive answer copied from sources.", grounded=True)
    raise ValueError(f"FakeChatModel has no heuristic for {schema}")


class FakeChatModel(BaseChatModel):
    """Extractive 'LLM': answers with the best-matching sentences from the numbered sources."""

    @property
    def _llm_type(self) -> str:
        return "documind-fake"

    def _answer(self, messages: list[BaseMessage]) -> str:
        text = _to_text(messages)
        q = _tag(text, "question") or (messages[-1].content if messages else "")
        sources = re.findall(r'<source id="(\d+)"[^>]*>(.*?)</source>', text, re.DOTALL)
        if not sources:
            return "I could not find this in your documents."
        scored = []
        for sid, body in sources:
            for sent in re.split(r"(?<=[.!?])\s+", body.strip()):
                if len(sent) > 20:
                    scored.append((_overlap(q, sent), sid, sent.strip()))
        scored.sort(key=lambda x: -x[0])
        best = [f"{s} [{sid}]" for _, sid, s in scored[:2]]
        return " ".join(best) if best else "I could not find this in your documents."

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self._answer(messages)))])

    def _stream(self, messages, stop=None, run_manager: CallbackManagerForLLMRun | None = None, **kw) -> Iterator[ChatGenerationChunk]:
        for i, word in enumerate(self._answer(messages).split(" ")):
            token = word if i == 0 else " " + word
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=token))
            if run_manager:
                run_manager.on_llm_new_token(token, chunk=chunk)
            yield chunk

    def with_structured_output(self, schema, **kwargs):  # type: ignore[override]
        return RunnableLambda(lambda inp: _structured(schema, _to_text(inp)))
