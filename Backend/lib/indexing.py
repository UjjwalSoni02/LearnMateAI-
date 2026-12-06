"""Turns a stored PDF material into retrievable chunks for the AI Tutor.

Status lives on the material document (`index_status`):
  missing/"pending" -> "indexing" -> "ready" | "no_text" (scanned/image-only) | "failed"
A claim is atomic, so two triggers never index the same file twice; a claim older than
STALE_AFTER (server restarted mid-index) can be re-taken.
"""

import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone

from lib.db import db
from lib.embeddings import embed_passages
from lib.files import material_bucket
from lib.pdf_text import chunk_pages, extract_pages

logger = logging.getLogger(__name__)

STALE_AFTER = timedelta(minutes=10)
_background: set[asyncio.Task] = set()


def _now() -> datetime:
    return datetime.now(timezone.utc)


async def _claim(owner_id: str, material_id: str) -> dict | None:
    stale = _now() - STALE_AFTER
    return await db.materials.find_one_and_update(
        {
            "id": material_id,
            "owner_id": owner_id,
            "$or": [
                {"index_status": {"$exists": False}},
                {"index_status": "pending"},
                {"index_status": "indexing", "index_started_at": {"$lt": stale}},
            ],
        },
        {"$set": {"index_status": "indexing", "index_started_at": _now()}},
    )


async def index_material(owner_id: str, material_id: str) -> str | None:
    """Extract -> chunk -> embed -> store. Returns the final status, or None if another
    worker owns it / the material is gone."""
    doc = await _claim(owner_id, material_id)
    if doc is None:
        return None
    try:
        stream = await material_bucket().open_download_stream(doc["gridfs_id"])
        data = await stream.read()
        pages = extract_pages(data)
        chunks = chunk_pages(pages)
        if not chunks:
            await _finish(owner_id, material_id, "no_text", pages=0, chunks=0,
                          error="No selectable text found (scanned or image-only PDF)")
            return "no_text"
        vectors = await embed_passages([c["text"] for c in chunks])
        await db.doc_chunks.delete_many({"owner_id": owner_id, "material_id": material_id})
        await db.doc_chunks.insert_many([
            {
                "id": str(uuid.uuid4()),
                "owner_id": owner_id,  # copied from the verified material owner
                "material_id": material_id,
                "subject_id": doc["subject_id"],
                "filename": doc["filename"],
                "page": c["page"],
                "chunk_index": c["chunk_index"],
                "text": c["text"],
                "embedding": vectors[i] if vectors else None,
            }
            for i, c in enumerate(chunks)
        ])
        # The material may have been deleted while we worked: drop orphans.
        if await db.materials.count_documents({"id": material_id, "owner_id": owner_id}) == 0:
            await db.doc_chunks.delete_many({"owner_id": owner_id, "material_id": material_id})
            return None
        await _finish(owner_id, material_id, "ready", pages=len(pages), chunks=len(chunks),
                      error=None if vectors else "Semantic search unavailable; keyword search only")
        return "ready"
    except Exception as exc:  # noqa: BLE001
        logger.exception("index_material(%s) failed", material_id)
        await _finish(owner_id, material_id, "failed", pages=0, chunks=0, error=str(exc)[:300])
        return "failed"


async def _finish(owner_id: str, material_id: str, status: str, *, pages: int, chunks: int, error: str | None):
    await db.materials.update_one(
        {"id": material_id, "owner_id": owner_id},
        {"$set": {"index_status": status, "index_pages": pages, "index_chunks": chunks,
                  "index_error": error, "indexed_at": _now()}},
    )


def schedule_index(owner_id: str, material_id: str) -> None:
    """Fire-and-forget indexing (keeps a reference so the task isn't garbage-collected)."""
    task = asyncio.create_task(index_material(owner_id, material_id))
    _background.add(task)
    task.add_done_callback(_background.discard)


async def schedule_unindexed(owner_id: str) -> int:
    """Queue every not-yet-indexed material of this student (e.g. Phase 1 uploads)."""
    stale = _now() - STALE_AFTER
    docs = await db.materials.find(
        {"owner_id": owner_id, "$or": [
            {"index_status": {"$exists": False}},
            {"index_status": "pending"},
            {"index_status": "indexing", "index_started_at": {"$lt": stale}},
        ]},
        {"id": 1},
    ).to_list(1000)
    for d in docs:
        schedule_index(owner_id, d["id"])
    return len(docs)


async def delete_chunks_for_material(owner_id: str, material_id: str) -> None:
    await db.doc_chunks.delete_many({"owner_id": owner_id, "material_id": material_id})
