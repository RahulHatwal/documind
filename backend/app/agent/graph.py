"""The DocuMind agent as a LangGraph state machine (corrective / self-reflective RAG).

    guard ──blocked──> refuse ──> END
      │safe
      v
    rewrite ──> retrieve ──> grade ──enough relevant──> generate ──> self_check ──grounded──> finalize ──> END
      ^                        │                           ^              │
      └──── weak, retry ───────┤                           └── revise ────┘ (once)
                               └── retries exhausted ──> web_search ──> generate

Every decision point (is this safe? which queries? is this chunk relevant? is the
answer grounded?) is an LLM call with a structured output, while the *control flow*
is explicit code. That keeps the agent's cost bounded and its behaviour testable,
unlike an open-ended ReAct loop.
"""

import asyncio
import re
from dataclasses import asdict
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app import guardrails
from app.agent import prompts as P
from app.agent.schemas import ChunkGrade, GuardrailVerdict, RewrittenQuery, SelfCheck
from app.agent.tools import WebSearchTool
from app.config import Settings
from app.retrieval.retriever import Retriever
from app.retrieval.store import RetrievedChunk

NOT_FOUND = "I couldn't find information about this in your documents."


class AgentState(TypedDict, total=False):
    # persisted across turns (per thread, via checkpointer)
    messages: Annotated[list[BaseMessage], add_messages]
    # per-request inputs
    question: str
    owner_id: str
    doc_ids: list[str]
    doc_titles: list[str]
    allow_web: bool
    # working memory
    guard: dict
    standalone_question: str
    search_queries: list[str]
    previous_queries: list[str]
    attempts: int
    candidates: list[dict]
    relevant: list[dict]
    seen_ids: list[str]
    used_web: bool
    answer: str
    revisions: int
    unsupported_claims: list[str]
    grounded: bool | None
    citations: list[dict]


def _emit(node: str, detail: str, **data: Any) -> None:
    try:
        get_stream_writer()({"type": "step", "node": node, "detail": detail, **data})
    except Exception:
        pass  # not streaming (e.g. ainvoke in evals)


def _history(messages: list[BaseMessage], n: int = 6) -> str:
    lines = [f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}" for m in messages[-n:]]
    return "\n".join(lines) or "(none)"


def format_sources(chunks: list[dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, 1):
        text, _ = guardrails.sanitize_context(c["text"])
        rc = RetrievedChunk(**c)
        attrs = f'type="{c["source"]}" title="{c["doc_title"]}" location="{rc.page_label}"'
        parts.append(f'<source id="{i}" {attrs}>\n{text}\n</source>')
    return "\n".join(parts)


def extract_citations(answer: str, chunks: list[dict]) -> tuple[str, list[dict]]:
    """Keep only [n] markers that point at a real source; return the cited sources."""
    n = len(chunks)
    used: list[int] = []

    def repl(m: re.Match) -> str:
        k = int(m.group(1))
        if 1 <= k <= n:
            if k not in used:
                used.append(k)
            return m.group(0)
        return ""

    cleaned = re.sub(r"\[(\d+)\]", repl, answer)
    cites = []
    for k in sorted(used):
        c = chunks[k - 1]
        rc = RetrievedChunk(**c)
        cites.append(
            {
                "n": k,
                "doc_id": c["doc_id"],
                "doc_title": c["doc_title"],
                "page_start": c["page_start"],
                "page_end": c["page_end"],
                "page_label": rc.page_label,
                "snippet": c["text"][:400],
                "source": c["source"],
                "url": c.get("url"),
            }
        )
    return cleaned, cites


def build_graph(
    *,
    settings: Settings,
    llm: BaseChatModel,
    retriever: Retriever,
    web_search: WebSearchTool | None = None,
    checkpointer=None,
):
    s = settings
    guard_llm = llm.with_structured_output(GuardrailVerdict)
    rewrite_llm = llm.with_structured_output(RewrittenQuery)
    grade_llm = llm.with_structured_output(ChunkGrade)
    check_llm = llm.with_structured_output(SelfCheck)

    # ---------------------------------------------------------------- nodes
    async def guard(state: AgentState) -> dict:
        # Reset per-turn working memory (the checkpointer keeps the previous turn's values).
        reset = dict(
            attempts=0,
            candidates=[],
            relevant=[],
            seen_ids=[],
            previous_queries=[],
            used_web=False,
            revisions=0,
            unsupported_claims=[],
            grounded=None,
            citations=[],
            answer="",
        )
        q = state["question"]
        if not s.enable_guardrails:
            return {**reset, "guard": {"allowed": True, "category": "safe", "layer": "disabled"}}
        res = guardrails.check_input(q, s.max_question_chars)
        if not res.allowed:
            _emit("guard", f"Blocked by {res.layer} check: {res.category}")
            return {**reset, "guard": asdict(res)}
        verdict: GuardrailVerdict = await guard_llm.ainvoke(
            [
                SystemMessage(P.GUARDRAIL_SYSTEM),
                HumanMessage(P.GUARDRAIL_USER.format(doc_titles=", ".join(state.get("doc_titles") or []) or "(none)", question=q)),
            ]
        )
        allowed = verdict.category == "safe"
        _emit("guard", "Question passed safety checks" if allowed else f"Blocked: {verdict.category}")
        return {**reset, "guard": {"allowed": allowed, "category": verdict.category, "reason": verdict.reasoning, "layer": "llm"}}

    async def refuse(state: AgentState) -> dict:
        answer = P.REFUSALS.get(state["guard"]["category"], P.REFUSALS["harmful"])
        return {"answer": answer, "citations": [], "messages": [HumanMessage(state["question"]), AIMessage(answer)]}

    async def rewrite(state: AgentState) -> dict:
        prev = state.get("previous_queries") or []
        feedback = P.RETRY_FEEDBACK.format(previous="; ".join(prev)) if prev else ""
        out: RewrittenQuery = await rewrite_llm.ainvoke(
            [
                SystemMessage(P.REWRITE_SYSTEM.format(feedback=feedback)),
                HumanMessage(P.REWRITE_USER.format(history=_history(state.get("messages", [])), question=state["question"])),
            ]
        )
        queries = list(dict.fromkeys(q.strip() for q in out.search_queries if q.strip()))[:3] or [out.standalone_question]
        _emit("rewrite", f"Searching for: {' | '.join(queries)}", queries=queries)
        return {"standalone_question": out.standalone_question, "search_queries": queries}

    async def retrieve(state: AgentState) -> dict:
        hits = await retriever.retrieve(
            state["standalone_question"],
            state["search_queries"],
            owner_id=state["owner_id"],
            doc_ids=state.get("doc_ids") or None,
            exclude_ids=set(state.get("seen_ids") or []),
        )
        attempts = state.get("attempts", 0) + 1
        _emit("retrieve", f"Attempt {attempts}: {len(hits)} chunks after hybrid search + rerank", count=len(hits))
        return {
            "candidates": [asdict(h) for h in hits],
            "attempts": attempts,
            "previous_queries": (state.get("previous_queries") or []) + state["search_queries"],
            "seen_ids": (state.get("seen_ids") or []) + [h.id for h in hits],
        }

    async def grade(state: AgentState) -> dict:
        q = state["standalone_question"]
        cands = state.get("candidates") or []

        async def one(c: dict) -> bool:
            text, flagged = guardrails.sanitize_context(c["text"])
            g: ChunkGrade = await grade_llm.ainvoke([SystemMessage(P.GRADE_SYSTEM), HumanMessage(P.GRADE_USER.format(question=q, passage=text))])
            return g.relevant

        verdicts = await asyncio.gather(*(one(c) for c in cands))
        relevant = (state.get("relevant") or []) + [c for c, ok in zip(cands, verdicts) if ok]
        _emit("grade", f"{sum(verdicts)}/{len(cands)} chunks relevant ({len(relevant)} total)", relevant=len(relevant))
        return {"relevant": relevant}

    async def do_web_search(state: AgentState) -> dict:
        assert web_search is not None
        hits = await web_search.search(state["standalone_question"])
        _emit("web_search", f"Documents didn't cover it; found {len(hits)} web results", count=len(hits))
        return {"relevant": (state.get("relevant") or []) + [asdict(h) for h in hits], "used_web": bool(hits)}

    async def generate(state: AgentState) -> dict:
        chunks = state.get("relevant") or []
        if not chunks:
            _emit("generate", "No relevant sources found")
            return {"answer": NOT_FOUND}
        msgs = [
            SystemMessage(P.ANSWER_SYSTEM.format(canary=P.CANARY)),
            HumanMessage(
                P.ANSWER_USER.format(
                    sources=format_sources(chunks),
                    history=_history(state.get("messages", [])),
                    question=state["standalone_question"],
                )
            ),
        ]
        if state.get("unsupported_claims"):
            msgs += [AIMessage(state["answer"]), HumanMessage(P.REVISE_INSTRUCTION.format(claims="; ".join(state["unsupported_claims"])))]
            _emit("generate", "Revising answer to remove unsupported claims", revision=True)
        else:
            _emit("generate", f"Writing answer from {len(chunks)} sources")
        resp = await llm.ainvoke(msgs)
        return {"answer": resp.content}

    async def self_check(state: AgentState) -> dict:
        chunks = state.get("relevant") or []
        if not chunks or state["answer"] == NOT_FOUND:
            return {"grounded": None}
        res: SelfCheck = await check_llm.ainvoke(
            [
                SystemMessage(P.SELF_CHECK_SYSTEM),
                HumanMessage(P.SELF_CHECK_USER.format(sources=format_sources(chunks), question=state["standalone_question"], answer=state["answer"])),
            ]
        )
        _emit(
            "self_check",
            "Answer is grounded in sources" if res.grounded else f"{len(res.unsupported_claims)} unsupported claim(s) found",
            grounded=res.grounded,
        )
        return {
            "grounded": res.grounded,
            "unsupported_claims": res.unsupported_claims if not res.grounded else [],
            "revisions": state.get("revisions", 0) + (0 if res.grounded else 1),
        }

    async def finalize(state: AgentState) -> dict:
        answer = state["answer"]
        if guardrails.leaks_canary(answer, P.CANARY):
            answer, cites = "I can't share that.", []
        else:
            answer, cites = extract_citations(answer, state.get("relevant") or [])
        return {"answer": answer, "citations": cites, "messages": [HumanMessage(state["question"]), AIMessage(answer)]}

    # ---------------------------------------------------------------- routing
    def after_guard(state: AgentState) -> str:
        return "rewrite" if state["guard"]["allowed"] else "refuse"

    def after_grade(state: AgentState) -> str:
        if len(state.get("relevant") or []) >= s.min_relevant_chunks:
            return "generate"
        if state["attempts"] < s.max_retrieval_attempts:
            return "rewrite"
        if web_search and s.enable_web_search and state.get("allow_web", True):
            return "web_search"
        return "generate"  # answer with what we have (possibly "not found")

    def after_check(state: AgentState) -> str:
        # One revision at most: bounded cost, and a second failure means the sources are thin.
        if state.get("grounded") is False and state.get("revisions", 0) == 1 and state.get("unsupported_claims"):
            return "generate"
        return "finalize"

    g = StateGraph(AgentState)
    for name, fn in [
        ("guard", guard),
        ("refuse", refuse),
        ("rewrite", rewrite),
        ("retrieve", retrieve),
        ("grade", grade),
        ("web_search", do_web_search),
        ("generate", generate),
        ("self_check", self_check),
        ("finalize", finalize),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", after_guard, ["rewrite", "refuse"])
    g.add_edge("refuse", END)
    g.add_edge("rewrite", "retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "web_search"])
    g.add_edge("web_search", "generate")
    if s.enable_self_check:
        g.add_edge("generate", "self_check")
        g.add_conditional_edges("self_check", after_check, ["generate", "finalize"])
    else:
        g.add_edge("generate", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
