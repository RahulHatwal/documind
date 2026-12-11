"""Tiny SQLite metadata store (users, documents). Vectors live in Qdrant."""

import time
import uuid
from pathlib import Path

import aiosqlite

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, created_at REAL
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, title TEXT NOT NULL, filename TEXT NOT NULL,
    path TEXT NOT NULL, status TEXT NOT NULL, pages INTEGER DEFAULT 0, chunks INTEGER DEFAULT 0,
    error TEXT, created_at REAL
);
CREATE INDEX IF NOT EXISTS idx_docs_owner ON documents(owner_id);
"""


class DB:
    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    async def init(self) -> None:
        async with aiosqlite.connect(self.path) as db:
            await db.executescript(SCHEMA)
            await db.commit()

    async def _fetch(self, sql: str, *args) -> list[dict]:
        async with aiosqlite.connect(self.path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(sql, args) as cur:
                return [dict(r) for r in await cur.fetchall()]

    async def _exec(self, sql: str, *args) -> None:
        async with aiosqlite.connect(self.path) as db:
            await db.execute(sql, args)
            await db.commit()

    # users
    async def create_user(self, email: str, password_hash: str) -> dict:
        uid = str(uuid.uuid4())
        await self._exec("INSERT INTO users VALUES (?,?,?,?)", uid, email.lower(), password_hash, time.time())
        return {"id": uid, "email": email.lower()}

    async def get_user_by_email(self, email: str) -> dict | None:
        rows = await self._fetch("SELECT * FROM users WHERE email=?", email.lower())
        return rows[0] if rows else None

    async def get_user(self, uid: str) -> dict | None:
        rows = await self._fetch("SELECT id, email FROM users WHERE id=?", uid)
        return rows[0] if rows else None

    # documents
    async def create_document(self, owner_id: str, title: str, filename: str, path: str, doc_id: str) -> dict:
        await self._exec(
            "INSERT INTO documents (id, owner_id, title, filename, path, status, created_at) VALUES (?,?,?,?,?,?,?)",
            doc_id,
            owner_id,
            title,
            filename,
            path,
            "processing",
            time.time(),
        )
        return (await self.get_document(doc_id, owner_id)) or {}

    async def update_document(self, doc_id: str, **fields) -> None:
        cols = ", ".join(f"{k}=?" for k in fields)
        await self._exec(f"UPDATE documents SET {cols} WHERE id=?", *fields.values(), doc_id)

    async def get_document(self, doc_id: str, owner_id: str) -> dict | None:
        rows = await self._fetch("SELECT * FROM documents WHERE id=? AND owner_id=?", doc_id, owner_id)
        return rows[0] if rows else None

    async def list_documents(self, owner_id: str) -> list[dict]:
        return await self._fetch("SELECT * FROM documents WHERE owner_id=? ORDER BY created_at DESC", owner_id)

    async def delete_document(self, doc_id: str, owner_id: str) -> None:
        await self._exec("DELETE FROM documents WHERE id=? AND owner_id=?", doc_id, owner_id)
