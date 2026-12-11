"""DocuMind evaluation harness.

Two layers:
1. Retrieval metrics (cheap, deterministic): for every config in the grid, ingest the
   corpus into a fresh in-memory Qdrant and measure hit@k, recall@k and MRR against
   hand-labelled (document, page) pairs. Costs only embedding calls.
2. End-to-end RAGAS metrics (LLM-judged) on the full agent for selected configs:
   faithfulness, answer relevancy, context precision (with reference), context recall,
   plus abstention accuracy on unanswerable questions.

Run from backend/:
    uv run python ../evals/run_eval.py --retrieval            # grid, retrieval only
    uv run python ../evals/run_eval.py --ragas --configs semantic_hybrid_rerank,recursive_dense
"""
import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend"))

from qdrant_client import AsyncQdrantClient  # noqa: E402

from app.agent.graph import NOT_FOUND, build_graph  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.ingestion.parser import parse_file  # noqa: E402
from app.ingestion.pipeline import make_chunks  # noqa: E402
from app.llm import get_chat_model, get_embeddings  # noqa: E402
from app.retrieval.rerank import build_reranker  # noqa: E402
from app.retrieval.retriever import Retriever  # noqa: E402
from app.retrieval.store import VectorStore  # noqa: E402

OWNER = "eval"


def grid() -> dict[str, dict]:
    out = {}
    for chunking in ("semantic", "recursive"):
        for mode in ("dense", "sparse", "hybrid"):
            for rr in ("none", "cross_encoder"):
                name = f"{chunking}_{mode}" + ("_rerank" if rr != "none" else "")
                out[name] = {"chunking_strategy": chunking, "retrieval_mode": mode, "reranker": rr}
    return out


def load_dataset(limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in (HERE / "dataset.jsonl").read_text().splitlines() if line.strip()]
    return rows[:limit] if limit else rows


async def build_index(s: Settings, embeddings) -> VectorStore:
    store = VectorStore(s, embeddings, client=AsyncQdrantClient(":memory:"))
    await store.ensure_collection()
    for pdf in sorted((HERE / "corpus").glob("*.pdf")):
        title = pdf.stem.replace("_", " ")
        chunks = make_chunks(parse_file(pdf), s, embeddings)
        await store.upsert_chunks(chunks, doc_id=pdf.stem, doc_title=title, owner_id=OWNER)
    return store


def retrieval_scores(hits, expected: list[list]) -> dict:
    if not expected:
        return {}
    exp = {(d, p) for d, p in expected}

    def covers(h, e):
        return h.doc_title == e[0] and h.page_start <= e[1] <= h.page_end

    first = next((i for i, h in enumerate(hits, 1) if any(covers(h, e) for e in exp)), None)
    covered3 = {e for e in exp if any(covers(h, e) for h in hits[:3])}
    return {
        "hit1": float(first == 1),
        "hit3": float(first is not None and first <= 3),
        "recall3": len(covered3) / len(exp),
        "mrr": 1.0 / first if first else 0.0,
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


async def eval_retrieval(name: str, overrides: dict, rows: list[dict], base: Settings, embeddings, llm) -> dict:
    s = base.model_copy(update=overrides)
    store = await build_index(s, embeddings)
    retriever = Retriever(s, store, build_reranker(s.reranker, s.cross_encoder_model, llm))
    per = []
    for r in rows:
        if not r["expected"]:
            continue
        hits = await retriever.retrieve(r["question"], [r["question"]], owner_id=OWNER)
        per.append({"id": r["id"], "type": r["type"], **retrieval_scores(hits, r["expected"])})
    by_type = {}
    for t in sorted({p["type"] for p in per}):
        by_type[t] = mean([p["mrr"] for p in per if p["type"] == t])
    return {
        "config": name,
        **overrides,
        "hit@1": mean([p["hit1"] for p in per]),
        "hit@3": mean([p["hit3"] for p in per]),
        "recall@3": mean([p["recall3"] for p in per]),
        "mrr": mean([p["mrr"] for p in per]),
        "hit_by_type": by_type,
    }


def ragas_scorers(s: Settings):
    from openai import AsyncAzureOpenAI, AsyncOpenAI
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecisionWithReference, ContextRecall, Faithfulness

    if s.llm_provider == "azure":
        client = AsyncAzureOpenAI(azure_endpoint=s.azure_openai_endpoint, api_key=s.azure_openai_api_key, api_version=s.azure_openai_api_version)
        model, emb_model = s.azure_chat_deployment, s.azure_embedding_deployment
    else:
        client = AsyncOpenAI(api_key=s.openai_api_key)
        model, emb_model = s.openai_chat_model, s.openai_embedding_model
    llm = llm_factory(model, provider="openai", client=client)
    emb = OpenAIEmbeddings(client=client, model=emb_model)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=emb),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


async def eval_agent(name: str, overrides: dict, rows: list[dict], base: Settings, embeddings, llm, use_ragas: bool) -> dict:
    s = base.model_copy(update={**overrides, "enable_web_search": False})
    store = await build_index(s, embeddings)
    retriever = Retriever(s, store, build_reranker(s.reranker, s.cross_encoder_model, llm))
    graph = build_graph(settings=s, llm=llm, retriever=retriever)
    scorers = ragas_scorers(s) if use_ragas else {}
    titles = [p.stem.replace("_", " ") for p in (HERE / "corpus").glob("*.pdf")]
    sem = asyncio.Semaphore(4)

    async def one(r: dict) -> dict:
        async with sem:
            t0 = time.perf_counter()
            st = await graph.ainvoke({"question": r["question"], "owner_id": OWNER, "doc_titles": titles, "allow_web": False})
            latency = time.perf_counter() - t0
            contexts = [c["text"] for c in st.get("relevant", [])]
            abstained = st["answer"].strip() == NOT_FOUND or "couldn't find" in st["answer"].lower() or "do not contain" in st["answer"].lower()
            row = {
                "id": r["id"], "type": r["type"], "question": r["question"], "answer": st["answer"],
                "contexts": contexts, "attempts": st.get("attempts"), "grounded": st.get("grounded"),
                "latency_s": round(latency, 2), "abstention_correct": abstained == (not r["expected"]),
            }
            if scorers and contexts and r["expected"]:
                async def score(k, m):
                    try:
                        if k == "faithfulness":
                            v = await m.ascore(user_input=r["question"], response=st["answer"], retrieved_contexts=contexts)
                        elif k == "answer_relevancy":
                            v = await m.ascore(user_input=r["question"], response=st["answer"])
                        elif k == "context_precision":
                            v = await m.ascore(user_input=r["question"], reference=r["reference"], retrieved_contexts=contexts)
                        else:
                            v = await m.ascore(user_input=r["question"], retrieved_contexts=contexts, reference=r["reference"])
                        return k, float(v.value)
                    except Exception as e:
                        print(f"  ragas {k} failed on {r['id']}: {e}", file=sys.stderr)
                        return k, None
                row.update(dict(await asyncio.gather(*(score(k, m) for k, m in scorers.items()))))
            return row

    per = await asyncio.gather(*(one(r) for r in rows))
    summary = {"config": name, **overrides}
    for k in ("faithfulness", "answer_relevancy", "context_precision", "context_recall"):
        summary[k] = mean([p.get(k) for p in per])
    summary["abstention_acc"] = mean([float(p["abstention_correct"]) for p in per])
    summary["avg_attempts"] = mean([p["attempts"] for p in per if p["attempts"]])
    summary["avg_latency_s"] = mean([p["latency_s"] for p in per])
    return {"summary": summary, "rows": per}


def md_table(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + " |")
    return "\n".join(out)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", action="store_true", help="retrieval metrics over the config grid")
    ap.add_argument("--agent", action="store_true", help="run the full agent (no RAGAS)")
    ap.add_argument("--ragas", action="store_true", help="run the full agent and score it with RAGAS")
    ap.add_argument("--configs", default="", help="comma-separated config names (default: all for retrieval, best two for agent)")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    base = get_settings()
    embeddings, llm = get_embeddings(), get_chat_model(streaming=False)
    rows = load_dataset(args.limit)
    configs = grid()
    chosen = [c for c in args.configs.split(",") if c] or None
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    report = [f"# DocuMind eval ({stamp})", f"Provider: `{base.llm_provider}`, {len(rows)} questions, top_k={base.top_k}\n"]

    if args.retrieval or not (args.agent or args.ragas):
        names = chosen or list(configs)
        res = [await eval_retrieval(n, configs[n], rows, base, embeddings, llm) for n in names]
        for r in res:
            r.update({f"mrr_{k}": v for k, v in r.pop("hit_by_type").items()})
        res.sort(key=lambda r: (r["mrr"] or 0), reverse=True)
        cols = ["config", "hit@1", "hit@3", "recall@3", "mrr", "mrr_keyword", "mrr_semantic", "mrr_multi_hop"]
        report += ["## Retrieval (no query rewriting)", md_table(res, cols), ""]
        (out_dir / f"retrieval-{stamp}.json").write_text(json.dumps(res, indent=2))
        print(md_table(res, cols))

    if args.agent or args.ragas:
        names = chosen or ["semantic_hybrid_rerank", "recursive_dense"]
        res = [await eval_agent(n, configs[n], rows, base, embeddings, llm, args.ragas) for n in names]
        cols = ["config", "faithfulness", "answer_relevancy", "context_precision", "context_recall", "abstention_acc", "avg_attempts", "avg_latency_s"]
        report += ["## End-to-end agent" + (" (RAGAS)" if args.ragas else ""), md_table([r["summary"] for r in res], cols), ""]
        (out_dir / f"agent-{stamp}.json").write_text(json.dumps(res, indent=2, default=str))
        print(md_table([r["summary"] for r in res], cols))

    (out_dir / f"report-{stamp}.md").write_text("\n".join(report))
    (out_dir / "latest.md").write_text("\n".join(report))
    print(f"\nwrote {out_dir / 'latest.md'}")


if __name__ == "__main__":
    asyncio.run(main())
