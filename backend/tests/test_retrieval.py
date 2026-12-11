import pytest
from qdrant_client import AsyncQdrantClient

from app.fakes import HashingEmbeddings
from app.ingestion.chunker import recursive_chunks, semantic_chunks, split_sentences
from app.ingestion.parser import parse_pdf
from app.retrieval import sparse
from app.retrieval.store import VectorStore


def test_tokenizer_keeps_identifiers():
    toks = sparse.tokenize("See policy POL-2024-117 for flights.")
    assert "pol-2024-117" in toks and "2024" in toks and "flight" in toks
    assert "for" not in toks


def test_bm25_saturates_term_frequency():
    once = sparse.encode_document("travel")
    many = sparse.encode_document(" ".join(["travel"] * 50))
    assert many.values[0] < 3 * once.values[0]  # k1 saturation, not linear


def test_parser_pages_and_ligatures(sample_pdfs):
    pages = parse_pdf(sample_pdfs / "Northwind_Employee_Handbook.pdf")
    assert [p.number for p in pages] == [1, 2, 3, 4, 5]
    assert "flights" in pages[2].text and "ﬂ" not in pages[2].text


def test_semantic_chunks_respect_bounds_and_pages(sample_pdfs):
    pages = parse_pdf(sample_pdfs / "Northwind_Employee_Handbook.pdf")
    chunks = semantic_chunks(pages, HashingEmbeddings(256), max_chars=600, min_chars=150)
    assert len(chunks) > 5
    assert all(len(c.text) <= 600 + 400 for c in chunks)
    assert all(1 <= c.page_start <= c.page_end <= 5 for c in chunks)
    assert len(split_sentences(pages)) > len(chunks)


def test_recursive_chunks(sample_pdfs):
    pages = parse_pdf(sample_pdfs / "Northwind_Security_Policy.pdf")
    chunks = recursive_chunks(pages, 400, 50)
    assert all(len(c.text) <= 400 for c in chunks)


@pytest.fixture
async def store(settings, sample_pdfs):
    st = VectorStore(settings, HashingEmbeddings(256), client=AsyncQdrantClient(":memory:"))
    await st.ensure_collection()
    pages = parse_pdf(sample_pdfs / "Northwind_Employee_Handbook.pdf")
    await st.upsert_chunks(recursive_chunks(pages, 500, 50), doc_id="hb", doc_title="Employee Handbook", owner_id="u1")
    return st


@pytest.mark.parametrize("mode", ["hybrid", "dense", "sparse"])
async def test_search_modes_find_exact_id(store, mode):
    hits = await store.search("Who approves business class under POL-2024-117?", owner_id="u1", mode=mode, limit=5)
    assert hits and any("Business class" in h.text for h in hits[:3])


async def test_search_is_tenant_isolated(store):
    assert await store.search("annual leave", owner_id="someone-else") == []


async def test_delete_document(store):
    await store.delete_document("hb", "u1")
    assert await store.search("annual leave", owner_id="u1") == []
