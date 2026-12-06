"""Subject CRUD. Every query is scoped to the signed-in student (owner_id), so another
student's subject is indistinguishable from a missing one: it answers 404, never 403,
because a 403 would leak that the id exists."""

import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from pymongo import ReturnDocument

from clerk_auth import require_user
from lib.activity import log_activity
from lib.db import db
from lib.files import material_bucket
from models.subjects import Subject, SubjectCreate, SubjectUpdate

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/subjects", tags=["subjects"])


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _subject_response(doc: dict, task_count: int, material_count: int) -> Subject:
    return Subject(
        id=doc["id"],
        name=doc["name"],
        description=doc.get("description", ""),
        created_at=doc["created_at"],
        task_count=task_count,
        material_count=material_count,
    )


async def _counts(owner_id: str, subject_ids: list[str]) -> tuple[dict[str, int], dict[str, int]]:
    """Task/material counts per subject — two grouped queries, both opening with the
    owner match (the aggregate equivalent of the scoped find)."""
    task_counts: dict[str, int] = {}
    material_counts: dict[str, int] = {}
    if not subject_ids:
        return task_counts, material_counts
    async for row in db.tasks.aggregate([
        {"$match": {"owner_id": owner_id, "subject_id": {"$in": subject_ids}}},
        {"$group": {"_id": "$subject_id", "count": {"$sum": 1}}},
    ]):
        task_counts[row["_id"]] = row["count"]
    async for row in db.materials.aggregate([
        {"$match": {"owner_id": owner_id, "subject_id": {"$in": subject_ids}}},
        {"$group": {"_id": "$subject_id", "count": {"$sum": 1}}},
    ]):
        material_counts[row["_id"]] = row["count"]
    return task_counts, material_counts


async def _owned_subject(owner_id: str, subject_id: str) -> dict:
    """Fetch a subject by id, visible only if it belongs to the caller."""
    doc = await db.subjects.find_one({"id": subject_id, "owner_id": owner_id})
    if doc is None:
        raise HTTPException(status_code=404, detail="Subject not found")
    return doc


@router.get("", response_model=list[Subject])
async def list_subjects(user: dict = Depends(require_user)):
    """The signed-in student's subjects, oldest first, with live task/material counts."""
    owner_id = user["user_id"]
    docs = await db.subjects.find({"owner_id": owner_id}).sort("created_at", 1).to_list(1000)
    task_counts, material_counts = await _counts(owner_id, [d["id"] for d in docs])
    return [
        _subject_response(d, task_counts.get(d["id"], 0), material_counts.get(d["id"], 0))
        for d in docs
    ]


@router.post("", response_model=Subject, status_code=201)
async def create_subject(body: SubjectCreate, user: dict = Depends(require_user)):
    owner_id = user["user_id"]
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="Subject name cannot be blank")
    doc = {
        "id": str(uuid.uuid4()),
        "owner_id": owner_id,  # stamped from the verified principal — never from the body
        "name": name,
        "description": body.description.strip(),
        "created_at": _now(),
    }
    await db.subjects.insert_one(doc)
    await log_activity(owner_id, "subject_created", f"Created subject '{name}'")
    return _subject_response(doc, 0, 0)


@router.patch("/{subject_id}", response_model=Subject)
async def update_subject(subject_id: str, body: SubjectUpdate, user: dict = Depends(require_user)):
    owner_id = user["user_id"]
    await _owned_subject(owner_id, subject_id)
    changes = body.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(status_code=422, detail="Nothing to update")
    if "name" in changes:
        name = (changes["name"] or "").strip()
        if not name:
            raise HTTPException(status_code=422, detail="Subject name cannot be blank")
        changes["name"] = name
    if "description" in changes and changes["description"] is not None:
        changes["description"] = changes["description"].strip()
    updated = await db.subjects.find_one_and_update(
        {"id": subject_id, "owner_id": owner_id},
        {"$set": changes},
        return_document=ReturnDocument.AFTER,
    )
    await log_activity(owner_id, "subject_updated", f"Updated subject '{updated['name']}'")
    task_counts, material_counts = await _counts(owner_id, [subject_id])
    return _subject_response(updated, task_counts.get(subject_id, 0), material_counts.get(subject_id, 0))


@router.delete("/{subject_id}", status_code=204)
async def delete_subject(subject_id: str, user: dict = Depends(require_user)):
    """Deletes a subject and everything hanging off it: its tasks, its materials and the
    PDF bytes those materials point to in GridFS."""
    owner_id = user["user_id"]
    doc = await _owned_subject(owner_id, subject_id)
    bucket = material_bucket()
    async for m in db.materials.find({"owner_id": owner_id, "subject_id": subject_id}, {"gridfs_id": 1}):
        try:
            await bucket.delete(m["gridfs_id"])
        except Exception as exc:  # noqa: BLE001 - missing bytes must not block the delete
            logger.warning("delete_subject: could not remove GridFS file %s: %s", m["gridfs_id"], exc)
    await db.materials.delete_many({"owner_id": owner_id, "subject_id": subject_id})
    await db.doc_chunks.delete_many({"owner_id": owner_id, "subject_id": subject_id})  # Phase 2 passages
    await db.tasks.delete_many({"owner_id": owner_id, "subject_id": subject_id})
    await db.subjects.delete_one({"id": subject_id, "owner_id": owner_id})
    await log_activity(owner_id, "subject_deleted", f"Deleted subject '{doc['name']}'")
