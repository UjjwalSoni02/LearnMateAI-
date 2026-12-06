"""Study-task CRUD. A task always belongs to one of the student's own subjects — the
subject link is verified server-side on create and on re-assignment."""

import uuid
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pymongo import ReturnDocument

from clerk_auth import require_user
from lib.activity import log_activity
from lib.dates import as_utc, today_iso
from lib.db import db
from models.tasks import StudyTask, TaskCreate, TaskUpdate

router = APIRouter(prefix="/tasks", tags=["tasks"])


def _now() -> datetime:
    return datetime.now(timezone.utc)


async def _subject_names(owner_id: str) -> dict[str, str]:
    """id -> name map for the student's subjects (used to label task rows)."""
    docs = await db.subjects.find({"owner_id": owner_id}, {"id": 1, "name": 1}).to_list(1000)
    return {d["id"]: d["name"] for d in docs}


def to_task(doc: dict, names: dict[str, str], today: str) -> StudyTask:
    """Shape a stored task document into the API model (shared with the dashboard)."""
    completed = bool(doc.get("completed", False))
    return StudyTask(
        id=doc["id"],
        subject_id=doc["subject_id"],
        subject_name=names.get(doc["subject_id"], "Removed subject"),
        title=doc["title"],
        description=doc.get("description", ""),
        deadline=doc["deadline"],
        priority=doc.get("priority", "medium"),
        completed=completed,
        completed_at=as_utc(doc.get("completed_at")),
        created_at=as_utc(doc["created_at"]),
        overdue=(not completed) and doc["deadline"] < today,
    )


@router.get("", response_model=list[StudyTask])
async def list_tasks(
    user: dict = Depends(require_user),
    status: Literal["all", "pending", "completed"] = "all",
    subject_id: str | None = None,
):
    """The signed-in student's tasks. Pending ones are sorted by deadline (soonest
    first); completed ones by most-recent completion."""
    owner_id = user["user_id"]
    query: dict = {"owner_id": owner_id}
    if status == "pending":
        query["completed"] = False
    elif status == "completed":
        query["completed"] = True
    if subject_id:
        query["subject_id"] = subject_id
    sort = [("completed_at", -1)] if status == "completed" else [("deadline", 1), ("created_at", 1)]
    docs = await db.tasks.find(query).sort(sort).to_list(1000)
    names = await _subject_names(owner_id)
    today = today_iso()
    return [to_task(d, names, today) for d in docs]


@router.post("", response_model=StudyTask, status_code=201)
async def create_task(body: TaskCreate, user: dict = Depends(require_user)):
    owner_id = user["user_id"]
    subject = await db.subjects.find_one({"id": body.subject_id, "owner_id": owner_id})
    if subject is None:
        raise HTTPException(status_code=404, detail="Subject not found")
    doc = {
        "id": str(uuid.uuid4()),
        "owner_id": owner_id,  # stamped from the verified principal
        "subject_id": body.subject_id,
        "title": body.title.strip(),
        "description": body.description.strip(),
        "deadline": body.deadline,
        "priority": body.priority,
        "completed": False,
        "completed_at": None,
        "created_at": _now(),
    }
    await db.tasks.insert_one(doc)
    await log_activity(owner_id, "task_created", f"Added task '{doc['title']}' to {subject['name']}")
    return to_task(doc, {body.subject_id: subject["name"]}, today_iso())


@router.patch("/{task_id}", response_model=StudyTask)
async def update_task(task_id: str, body: TaskUpdate, user: dict = Depends(require_user)):
    """Partial update: fields, subject re-assignment, or the completed toggle. The
    completed_at timestamp is set/cleared here, never trusted from the client."""
    owner_id = user["user_id"]
    doc = await db.tasks.find_one({"id": task_id, "owner_id": owner_id})
    if doc is None:
        raise HTTPException(status_code=404, detail="Task not found")
    changes = body.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(status_code=422, detail="Nothing to update")
    if "subject_id" in changes and changes["subject_id"] != doc["subject_id"]:
        subject = await db.subjects.find_one({"id": changes["subject_id"], "owner_id": owner_id})
        if subject is None:
            raise HTTPException(status_code=404, detail="Subject not found")
    if "title" in changes and changes["title"] is not None:
        changes["title"] = changes["title"].strip()
    if "description" in changes and changes["description"] is not None:
        changes["description"] = changes["description"].strip()
    if "completed" in changes and changes["completed"] != bool(doc.get("completed", False)):
        changes["completed_at"] = _now() if changes["completed"] else None
    updated = await db.tasks.find_one_and_update(
        {"id": task_id, "owner_id": owner_id},
        {"$set": changes},
        return_document=ReturnDocument.AFTER,
    )
    if changes.get("completed") is True:
        await log_activity(owner_id, "task_completed", f"Completed task '{updated['title']}'")
    elif changes.get("completed") is False:
        await log_activity(owner_id, "task_reopened", f"Reopened task '{updated['title']}'")
    else:
        await log_activity(owner_id, "task_updated", f"Updated task '{updated['title']}'")
    names = await _subject_names(owner_id)
    return to_task(updated, names, today_iso())


@router.delete("/{task_id}", status_code=204)
async def delete_task(task_id: str, user: dict = Depends(require_user)):
    owner_id = user["user_id"]
    doc = await db.tasks.find_one_and_delete({"id": task_id, "owner_id": owner_id})
    if doc is None:
        raise HTTPException(status_code=404, detail="Task not found")
