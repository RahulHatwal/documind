# DocuMind: Agentic RAG Document Assistant

Upload PDFs, ask questions, get streamed answers with **page-level citations** you can click to open the exact page.
Behind the chat box is a **LangGraph agent** that rewrites your question, runs **hybrid search (BM25 + vectors) with cross-encoder reranking**, grades what it found, retries when the context is weak, falls back to **web search**, and checks its own answer for hallucinations before returning it.

![DocuMind UI](docs/screenshot-offline.png)

**Stack:** Python 3.12 · FastAPI · LangGraph · LangChain · Azure OpenAI / OpenAI · Qdrant · fastembed (ONNX cross-encoder) · RAGAS · LangSmith · React 19 + TypeScript + Vite · Docker · Azure Container Apps · GitHub Actions

---

## Features

| Area | What it does |
|---|---|
| Ingestion | PyMuPDF text extraction per page (NFKC-normalised), **semantic chunking** (embedding-distance breakpoints) or recursive baseline, page ranges kept on every chunk, contextual title header embedded with each chunk |
| Retrieval | Qdrant collection with **two named vectors** per chunk: dense embeddings + **BM25 sparse vectors** (IDF computed by Qdrant). Server-side **Reciprocal Rank Fusion**, then **cross-encoder rerank** (ms-marco-MiniLM-L-6-v2) |
| Agent | LangGraph state machine: guardrails → query rewrite / decomposition (multi-query) → hybrid retrieve → per-chunk relevance grading (few-shot + CoT) → retry with feedback → web search fallback (Tavily) → cited answer → self-check → one revision if ungrounded |
| Memory | Multi-turn conversations persisted with LangGraph's SQLite checkpointer; follow-ups are resolved into standalone questions |
| Guardrails | 5 layers: input limits, regex injection scan, LLM classifier (injection / off-topic / harmful), **indirect injection** scrubbing of retrieved text, **canary token** to detect system-prompt leaks |
| Citations | Sources numbered in the prompt, `[n]` markers validated after generation (invalid ones stripped), mapped to doc + page; UI opens the PDF at that page |
| API | Async FastAPI, **JWT auth** (bcrypt), multi-tenant isolation (owner filter in every vector query, thread ids namespaced by user), background ingestion, **SSE streaming** of agent steps + tokens |
| Observability | **LangSmith** traces of every node, LLM call, retriever and tool, tagged with config; token usage and latency returned to the UI |
| Evaluation | 20 hand-labelled questions (keyword, semantic, multi-hop, unanswerable). Retrieval metrics (hit@1/3, recall@3, MRR) across a 12-config grid, plus **RAGAS** (faithfulness, answer relevancy, context precision, context recall) and abstention accuracy on the full agent |
| Providers | `LLM_PROVIDER=azure | openai | fake`. The offline `fake` provider (hashing embeddings + extractive LLM) runs the full graph in tests and CI with no keys |

## Architecture

```mermaid
flowchart LR
  UI[React + TS UI] -- JWT, SSE --> API[FastAPI]
  API -- background task --> ING[Ingestion: parse, chunk, embed, BM25]
  ING --> Q[(Qdrant: dense + bm25)]
  API --> AG[LangGraph agent]
  AG --> RET[Hybrid retrieve + RRF + rerank] --> Q
  AG --> LLM[Azure OpenAI / OpenAI]
  AG --> WEB[Tavily web search]
  AG --> CK[(SQLite checkpointer)]
  AG -. traces .-> LS[LangSmith]
```

### Agent graph

```mermaid
flowchart TD
  S([question]) --> G{guard}
  G -- blocked --> R[refuse] --> E([end])
  G -- safe --> RW[rewrite: standalone question + 1-3 queries]
  RW --> RT[retrieve: hybrid + rerank]
  RT --> GR[grade each chunk]
  GR -- enough relevant --> GEN[generate with citations]
  GR -- weak, attempts left --> RW
  GR -- exhausted --> WS[web search] --> GEN
  GEN --> SC{self-check grounded?}
  SC -- no, first time --> GEN
  SC -- yes / already revised --> F[finalize: validate citations, canary check] --> E
```

Decisions inside nodes are LLM calls with structured outputs; the control flow is explicit code, so cost is bounded (max 2 retrieval rounds, max 1 revision) and every path is unit-tested.

## Quick start

### 1. Run fully offline (no API keys)
```bash
cd backend && uv sync
LLM_PROVIDER=fake EMBEDDING_DIM=256 RERANKER=none uv run uvicorn app.main:app --reload
cd ../frontend && npm install && npm run dev      # http://localhost:5173
```
Upload the sample PDFs from `evals/corpus/`.

### 2. Run with Azure OpenAI or OpenAI
```bash
cp .env.example backend/.env    # fill in LLM_PROVIDER + keys, TAVILY_API_KEY, LANGSMITH_API_KEY, JWT_SECRET
cd backend && uv run uvicorn app.main:app --reload
cd frontend && npm run dev
```
Azure needs two deployments in your Azure OpenAI resource: a chat model (e.g. `gpt-4o-mini`) and `text-embedding-3-small`.

### 3. Docker Compose (app + Qdrant server)
```bash
cp .env.example .env   # fill in
docker compose up --build     # http://localhost:8000
```

### 4. Deploy to Azure Container Apps
```bash
az login && ./infra/azure/deploy.sh
```
Builds in ACR, runs Qdrant as an internal-only app on Azure Files, injects keys as Container Apps secrets.

## Evaluation

```bash
cd backend
uv run python ../evals/run_eval.py --retrieval                 # 12-config retrieval grid
uv run python ../evals/run_eval.py --ragas                      # RAGAS on the full agent
uv run python ../evals/run_eval.py --ragas --configs semantic_hybrid_rerank,recursive_dense
```
Results are written to `evals/results/latest.md`. The grid crosses chunking (semantic / recursive) × retrieval (dense / sparse / hybrid) × reranker (on / off).

<!-- RESULTS:START -->
_Run the commands above with your provider to fill in real numbers._
<!-- RESULTS:END -->

## Tests

```bash
cd backend && uv run pytest -q && uv run ruff check app tests
```
20 tests cover BM25 tokenisation, chunk bounds and page tracking, all three search modes, tenant isolation, the full SSE stream (step order, tokens, page citation), conversation memory, prompt injection, "not found" behaviour, indirect-injection scrubbing and citation validation. CI runs them with the offline provider plus an offline retrieval eval and a Docker build.

## API

| Method | Path | |
|---|---|---|
| POST | `/api/auth/register`, `/api/auth/login` | returns JWT |
| POST | `/api/documents` | multipart upload (PDF/TXT/MD), indexed in background |
| GET / DELETE | `/api/documents`, `/api/documents/{id}` | list / delete (vectors + file) |
| GET | `/api/documents/{id}/file` | original file for the viewer |
| POST | `/api/chat/stream` | SSE: `meta`, `step`, `token`, `reset`, `final`, `error` |
| POST | `/api/chat` | same, non-streaming |
| GET | `/api/conversations/{id}` | history from the checkpointer |

## Project layout

```
backend/app/
  agent/        graph.py (LangGraph), prompts.py, schemas.py (structured outputs), tools.py (web search)
  ingestion/    parser.py, chunker.py (semantic + recursive), pipeline.py
  retrieval/    sparse.py (BM25), store.py (Qdrant hybrid), rerank.py, retriever.py (multi-query)
  api/routes.py auth.py db.py guardrails.py llm.py (provider factory) fakes.py (offline provider) config.py main.py
frontend/src/   api.ts (typed client + SSE parser), components/ (Chat, Sidebar, SourcePanel, Login)
evals/          dataset.jsonl, corpus/, run_eval.py, make_sample_docs.py
infra/azure/    deploy.sh
```

## Production hardening (next steps)

- Users / checkpoints from SQLite to Azure Database for PostgreSQL (`AsyncPostgresSaver`), uploads to Blob Storage, then scale replicas > 1.
- Ingestion via a queue (Azure Service Bus) and a worker, instead of in-process background tasks.
- OCR for scanned PDFs, table-aware parsing, and per-document access sharing.
- Semantic cache for repeated questions; rate limiting per user.
