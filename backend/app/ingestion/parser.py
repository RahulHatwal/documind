"""PDF -> per-page text. Page numbers are kept so every chunk can cite its page."""

import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass
class Page:
    number: int  # 1-based, as shown in a PDF viewer
    text: str


def parse_pdf(path: str | Path) -> list[Page]:
    pages: list[Page] = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc):
            # sort=True orders blocks top-to-bottom, left-to-right (helps multi-column layouts)
            text = page.get_text("text", sort=True)
            # NFKC folds ligatures (ﬂ -> fl) so keyword search matches what users type.
            text = unicodedata.normalize("NFKC", text)
            text = "\n".join(line.rstrip() for line in text.splitlines())
            if text.strip():
                pages.append(Page(number=i + 1, text=text))
    return pages


def parse_text(path: str | Path) -> list[Page]:
    return [Page(number=1, text=Path(path).read_text(encoding="utf-8", errors="ignore"))]


def parse_file(path: str | Path) -> list[Page]:
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return parse_pdf(path)
    if suffix in {".txt", ".md"}:
        return parse_text(path)
    raise ValueError(f"Unsupported file type: {suffix}")
