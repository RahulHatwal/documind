import json
import logging
import time
import uuid
from pathlib import Path

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, EmailStr, Field
from sse_starlette.sse import EventSourceResponse

from app.auth import create_token, current_user, hash_password, verify_password
from app.ingestion.pipeline import ingest_document
from app.services import Services

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


def svc(request: Request) -> Services:
    return request.app.state.services


# ------------------------------------------------------------------ auth
class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


@router.post("/auth/register")
async def register(body: Credentials, s: Services = Depends(svc)):
    if await s.db.get_user_by_email(body.email):
        raise HTTPException(status.HTTP_409_CONFLICT, "Email already registered")
    user = await s.db.create_user(body.email, hash_password(body.password))
    return {"access_token": create_token(user["id"], user["email"]), "token_type": "bearer", "user": user}


@router.post("/auth/login")
async def login(body: Credentials, s: Services = Depends(svc)):
    user = await s.db.get_user_by_email(body.email)
    if not user or not verify_password(body.password, user["password_hash"]):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid email or password")
    return {
        "access_token": create_token(user["id"], user["email"]),
        "token_type": "bearer",
        "user": {"id": user["id"], "email": user["email"]},
    }


@router.get("/auth/me")
async def me(user=Depends(current_user)):
    return user


# ------------------------------------------------------------------ documents
ALLOWED = {".pdf", ".txt", ".md"}


@router.post("/documents", status_code=202)
async def upload(background: BackgroundTasks, file: UploadFile = File(...), user=Depends(current_user), s: Services = Depends(svc)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, f"Only {', '.join(sorted(ALLOWED))} files are supported")
    data = await file.read()
    if len(data) > s.settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {s.settings.max_upload_mb} MB")
    if suffix == ".pdf" and not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a valid PDF")
    doc_id = str(uuid.uuid4())
    dest = Path(s.settings.upload_dir) / user["id"] / f"{doc_id}{suffix}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    title = Path(file.filename or "document").stem.replace("_", " ")
    doc = await s.db.create_document(user["id"], title, file.filename or dest.name, str(dest), doc_id)
    background.add_task(
        ingest_document,
        doc_id=doc_id,
        owner_id=user["id"],
        title=title,
        path=str(dest),
        settings=s.settings,
        store=s.store,
        db=s.db,
    )
    return _public(doc)


def _public(doc: dict) -> dict:
    return {k: v for k, v in doc.items() if k not in {"path", "owner_id"}}


@router.get("/documents")
async def list_documents(user=Depends(current_user), s: Services = Depends(svc)):
    return [_public(d) for d in await s.db.list_documents(user["id"])]


@router.get("/documents/{doc_id}/file")
async def get_file(doc_id: str, user=Depends(current_user), s: Services = Depends(svc)):
    doc = await s.db.get_document(doc_id, user["id"])
    if not doc:
        raise HTTPException(404, "Not found")
    return FileResponse(doc["path"], filename=doc["filename"])


@router.delete("/documents/{doc_id}", status_code=204)
async def delete_document(doc_id: str, user=Depends(current_user), s: Services = Depends(svc)):
    doc = await s.db.get_document(doc_id, user["id"])
    if not doc:
        raise HTTPException(404, "Not found")
    await s.store.delete_document(doc_id, user["id"])
    await s.db.delete_document(doc_id, user["id"])
    Path(doc["path"]).unlink(missing_ok=True)


# ------------------------------------------------------------------ chat
class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None
    doc_ids: list[str] | None = None
    allow_web: bool = True


def _thread(user_id: str, conversation_id: str) -> str:
    # Namespacing by user id means one user can never load another's conversation.
    return f"{user_id}:{conversation_id}"


async def _agent_input(body: ChatRequest, user: dict, s: Services) -> dict:
    docs = [d for d in await s.db.list_documents(user["id"]) if d["status"] == "ready"]
    if body.doc_ids:
        docs = [d for d in docs if d["id"] in set(body.doc_ids)]
    return {
        "question": body.question,
        "owner_id": user["id"],
        "doc_ids": body.doc_ids or [],
        "doc_titles": [d["title"] for d in docs],
        "allow_web": body.allow_web,
    }


def _config(user: dict, conv_id: str, usage: UsageMetadataCallbackHandler, s: Services) -> dict:
    return {
        "configurable": {"thread_id": _thread(user["id"], conv_id)},
        "callbacks": [usage],
        "run_name": "documind_chat",
        "tags": [s.settings.llm_provider, s.settings.retrieval_mode, s.settings.reranker],
        "metadata": {"user_id": user["id"], "conversation_id": conv_id},
    }


def _usage_totals(usage: UsageMetadataCallbackHandler) -> dict:
    tot = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    for u in usage.usage_metadata.values():
        for k in tot:
            tot[k] += u.get(k, 0)
    return tot


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest, user=Depends(current_user), s: Services = Depends(svc)):
    """Server-Sent Events: step (agent progress), token (answer text), reset, final, error."""
    conv_id = body.conversation_id or str(uuid.uuid4())
    inp = await _agent_input(body, user, s)
    usage = UsageMetadataCallbackHandler()
    config = _config(user, conv_id, usage, s)

    async def events():
        t0 = time.perf_counter()
        yield {"event": "meta", "data": json.dumps({"conversation_id": conv_id})}
        try:
            async for mode, chunk in s.graph.astream(inp, config, stream_mode=["custom", "messages"]):
                if mode == "custom":
                    if chunk.get("revision"):
                        yield {"event": "reset", "data": "{}"}
                    yield {"event": "step", "data": json.dumps(chunk)}
                elif mode == "messages":
                    msg, meta = chunk
                    if meta.get("langgraph_node") == "generate" and msg.content:
                        yield {"event": "token", "data": json.dumps({"t": msg.content})}
            state = (await s.graph.aget_state(config)).values
            yield {
                "event": "final",
                "data": json.dumps(
                    {
                        "answer": state.get("answer", ""),
                        "citations": state.get("citations", []),
                        "used_web": state.get("used_web", False),
                        "grounded": state.get("grounded"),
                        "blocked": not state.get("guard", {}).get("allowed", True),
                        "queries": state.get("previous_queries", []),
                        "attempts": state.get("attempts", 0),
                        "usage": _usage_totals(usage),
                        "latency_ms": int((time.perf_counter() - t0) * 1000),
                    }
                ),
            }
        except Exception as e:
            log.exception("chat failed")
            yield {"event": "error", "data": json.dumps({"message": "Something went wrong answering that.", "detail": type(e).__name__})}

    return EventSourceResponse(events(), ping=15)


@router.post("/chat")
async def chat(body: ChatRequest, user=Depends(current_user), s: Services = Depends(svc)):
    conv_id = body.conversation_id or str(uuid.uuid4())
    usage = UsageMetadataCallbackHandler()
    t0 = time.perf_counter()
    state = await s.graph.ainvoke(await _agent_input(body, user, s), _config(user, conv_id, usage, s))
    return {
        "conversation_id": conv_id,
        "answer": state["answer"],
        "citations": state.get("citations", []),
        "used_web": state.get("used_web", False),
        "grounded": state.get("grounded"),
        "usage": _usage_totals(usage),
        "latency_ms": int((time.perf_counter() - t0) * 1000),
    }


@router.get("/conversations/{conv_id}")
async def conversation(conv_id: str, user=Depends(current_user), s: Services = Depends(svc)):
    snap = await s.graph.aget_state({"configurable": {"thread_id": _thread(user["id"], conv_id)}})
    msgs = snap.values.get("messages", []) if snap else []
    return [{"role": "user" if isinstance(m, HumanMessage) else "assistant", "content": m.content} for m in msgs]
