"""Local semantic embeddings (fastembed, BAAI/bge-small-en-v1.5, 384-dim, normalized).

Runs on the server's CPU: no API key, no per-call cost. The model loads lazily once per
process. If it can't load, callers get None and retrieval falls back to keyword search.
"""

import logging
import os
import threading
from pathlib import Path

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
CACHE_DIR = os.environ.get("FASTEMBED_CACHE", str(Path(__file__).resolve().parent.parent / ".fastembed_cache"))

_model = None
_lock = threading.Lock()
_failed = False


def _get_model():
    global _model, _failed
    if _model is not None or _failed:
        return _model
    with _lock:
        if _model is None and not _failed:
            try:
                from fastembed import TextEmbedding

                _model = TextEmbedding(MODEL_NAME, cache_dir=CACHE_DIR)
            except Exception as exc:  # noqa: BLE001 - degrade to keyword-only retrieval
                logger.error("Embedding model failed to load, using keyword search only: %s", exc)
                _failed = True
    return _model


def _embed_passages_sync(texts: list[str]) -> list[list[float]] | None:
    model = _get_model()
    if model is None:
        return None
    return [vec.tolist() for vec in model.embed(texts, batch_size=32)]


def _embed_query_sync(text: str) -> list[float] | None:
    model = _get_model()
    if model is None:
        return None
    # query_embed adds bge's "search query" instruction prefix
    return next(iter(model.query_embed(text))).tolist()


async def embed_passages(texts: list[str]) -> list[list[float]] | None:
    """Embed document chunks off the event loop. None => embeddings unavailable."""
    try:
        return await run_in_threadpool(_embed_passages_sync, texts)
    except Exception as exc:  # noqa: BLE001
        logger.error("embed_passages failed: %s", exc)
        return None


async def embed_query(text: str) -> list[float] | None:
    try:
        return await run_in_threadpool(_embed_query_sync, text)
    except Exception as exc:  # noqa: BLE001
        logger.error("embed_query failed: %s", exc)
        return None
