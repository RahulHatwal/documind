import os
import sys
from pathlib import Path

import pytest

os.environ["LLM_PROVIDER"] = "fake"
os.environ["RERANKER"] = "none"
os.environ["ENABLE_WEB_SEARCH"] = "false"
os.environ["EMBEDDING_DIM"] = "256"

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "evals" / "corpus"


@pytest.fixture(scope="session", autouse=True)
def sample_pdfs():
    if not (CORPUS / "Northwind_Employee_Handbook.pdf").exists():
        sys.path.insert(0, str(ROOT / "evals"))
        import make_sample_docs

        make_sample_docs.build(make_sample_docs.HANDBOOK, CORPUS / "Northwind_Employee_Handbook.pdf")
        make_sample_docs.build(make_sample_docs.SECURITY, CORPUS / "Northwind_Security_Policy.pdf")
    return CORPUS


@pytest.fixture
def settings(tmp_path):
    from app.config import Settings

    return Settings(
        llm_provider="fake",
        reranker="none",
        enable_web_search=False,
        embedding_dim=256,
        qdrant_url="",
        qdrant_path=str(tmp_path / "q"),
        users_db_path=str(tmp_path / "u.db"),
        checkpoint_db_path=str(tmp_path / "c.db"),
        upload_dir=str(tmp_path / "up"),
        min_relevant_chunks=1,
    )
