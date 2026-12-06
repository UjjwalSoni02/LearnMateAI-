"""Hybrid retrieval over ONE student's document chunks: semantic (cosine over local
embeddings) + keyword (BM25), merged with Reciprocal Rank Fusion.

Isolation: the only read of doc_chunks starts with {"owner_id": owner_id}; a student's
query can never score, rank or return another student's chunks.
"""

import math
import re
from collections import Counter

import numpy as np

from lib.db import db
from lib.embeddings import embed_query

MAX_CHUNKS_SCANNED = 5000
RRF_K = 60

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = set(
    "a an the and or but if of to in on at by for with from as is are was were be been being "
    "this that these those it its into than then so such what which who whom whose when where why "
    "how do does did can could should would will shall may might must about over under between "
    "i you he she we they me my your our their them his her not no yes also any all each".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in _STOPWORDS]


def bm25_scores(query_tokens: list[str], docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Okapi BM25 of the query against each tokenized document."""
    n = len(docs_tokens)
    if n == 0 or not query_tokens:
        return [0.0] * n
    avgdl = sum(len(d) for d in docs_tokens) / n or 1.0
    df: Counter = Counter()
    for d in docs_tokens:
        df.update(set(d))
    q_terms = set(query_tokens)
    scores = []
    for d in docs_tokens:
        tf = Counter(d)
        dl = len(d) or 1
        s = 0.0
        for term in q_terms:
            f = tf.get(term, 0)
            if not f:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avgdl))
        scores.append(s)
    return scores


async def search_chunks(owner_id: str, query: str, k: int = 6) -> list[dict]:
    """Top-k chunks from the student's own documents for `query`.
    Each result: {material_id, filename, page, text, score, keyword_hit}."""
    chunks = await db.doc_chunks.find(
        {"owner_id": owner_id},  # <- the isolation boundary
        {"_id": 0, "material_id": 1, "filename": 1, "page": 1, "text": 1, "embedding": 1},
    ).to_list(MAX_CHUNKS_SCANNED)
    if not chunks:
        return []

    # Keyword ranking
    q_tokens = tokenize(query)
    kw = bm25_scores(q_tokens, [tokenize(c["text"]) for c in chunks])
    kw_rank = [i for i in sorted(range(len(chunks)), key=lambda i: -kw[i]) if kw[i] > 0]

    # Semantic ranking (only chunks that have an embedding)
    sem_rank: list[int] = []
    sem = [0.0] * len(chunks)
    with_vec = [i for i, c in enumerate(chunks) if c.get("embedding")]
    if with_vec:
        qv = await embed_query(query)
        if qv is not None:
            mat = np.asarray([chunks[i]["embedding"] for i in with_vec], dtype=np.float32)
            sims = mat @ np.asarray(qv, dtype=np.float32)  # vectors are normalized -> cosine
            for idx, s in zip(with_vec, sims.tolist()):
                sem[idx] = s
            sem_rank = sorted(with_vec, key=lambda i: -sem[i])

    # Reciprocal Rank Fusion
    fused: dict[int, float] = {}
    for rank, i in enumerate(sem_rank[:50]):
        fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, i in enumerate(kw_rank[:50]):
        fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank + 1)
    top = sorted(fused, key=lambda i: -fused[i])[:k]
    return [
        {
            "material_id": chunks[i]["material_id"],
            "filename": chunks[i]["filename"],
            "page": chunks[i]["page"],
            "text": chunks[i]["text"],
            "score": round(fused[i], 5),
            "semantic": round(sem[i], 4),
            "keyword_hit": kw[i] > 0,
        }
        for i in top
    ]
