"""BM25 as Qdrant sparse vectors.

Qdrant stores sparse vectors and, with `Modifier.IDF`, computes inverse document
frequency over the collection at query time. So the client only has to send the
BM25 *term-frequency* part for documents and a weight of 1 per query term:

    score(q, d) = sum_t IDF(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1 - b + b*|d|/avgdl))

Tokenisation keeps identifiers such as "POL-2024-117" intact (plus their parts),
which is exactly the case where dense embeddings fail and keyword search wins.
"""

import hashlib
import re
from collections import Counter

import Stemmer
from qdrant_client import models

_STEMMER = Stemmer.Stemmer("english")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "he",
        "her",
        "his",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "she",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "how",
        "why",
        "not",
        "no",
        "so",
        "than",
        "too",
        "very",
        "s",
        "t",
    ]
)
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")

K1, B, AVG_DOC_LEN = 1.2, 0.75, 180.0


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        if any(c in tok for c in "-_./"):
            out.append(tok)  # whole identifier
            parts = re.split(r"[-_./]", tok)
            out.extend(p for p in parts if p and p not in _STOP)
        elif tok not in _STOP and len(tok) > 1:
            out.append(tok if any(c.isdigit() for c in tok) else _STEMMER.stemWord(tok))
    return out


def _term_id(tok: str) -> int:
    return int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=4).digest(), "little")


def encode_document(text: str) -> models.SparseVector:
    toks = tokenize(text)
    tf = Counter(toks)
    dl = len(toks) or 1
    weights: dict[int, float] = {}
    for tok, f in tf.items():
        w = f * (K1 + 1) / (f + K1 * (1 - B + B * dl / AVG_DOC_LEN))
        tid = _term_id(tok)
        weights[tid] = weights.get(tid, 0.0) + w
    return models.SparseVector(indices=list(weights), values=list(weights.values()))


def encode_query(text: str) -> models.SparseVector:
    ids = sorted({_term_id(t) for t in tokenize(text)})
    return models.SparseVector(indices=ids, values=[1.0] * len(ids))
