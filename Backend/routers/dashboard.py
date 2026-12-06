"""Dashboard + analytics endpoints. Every figure is computed live from the signed-in
student's stored data (subjects, tasks, materials, activities) — nothing hardcoded."""

import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends

from clerk_auth import require_user
from lib.dates import as_utc, today_iso
from lib.db import db
from models.dashboard import (
    ActivityItem,
    AnalyticsData,
    AnalyticsTotals,
    DashboardStats,
    PendingByPriority,
    ProgressSummary,
    SubjectMaterialCount,
    SubjectProgress,
    WeekPoint,
)
from models.materials import Material
from routers.materials import to_material
from routers.tasks import to_task

router = APIRouter(tags=["dashboard"])


def _activity_item(doc: dict) -> ActivityItem:
    return ActivityItem(
        id=doc["id"], type=doc["type"], message=doc["message"], created_at=as_utc(doc["created_at"])
    )


@router.get("/dashboard", response_model=DashboardStats)
async def get_dashboard(user: dict = Depends(require_user)):
    """The signed-in student's dashboard: totals, upcoming work, progress, activity."""
    owner_id = user["user_id"]
    today = today_iso()

    total_subjects = await db.subjects.count_documents({"owner_id": owner_id})
    total_materials = await db.materials.count_documents({"owner_id": owner_id})
    pending_tasks = await db.tasks.count_documents({"owner_id": owner_id, "completed": False})
    completed_tasks = await db.tasks.count_documents({"owner_id": owner_id, "completed": True})
    overdue_tasks = await db.tasks.count_documents(
        {"owner_id": owner_id, "completed": False, "deadline": {"$lt": today}}
    )

    subject_docs = await db.subjects.find({"owner_id": owner_id}).sort("created_at", 1).to_list(1000)
    names = {d["id"]: d["name"] for d in subject_docs}

    # Per-subject task progress, in one grouped pass (owner match first).
    per_subject = {d["id"]: {"total": 0, "done": 0} for d in subject_docs}
    async for row in db.tasks.aggregate([
        {"$match": {"owner_id": owner_id}},
        {"$group": {"_id": {"subject": "$subject_id", "done": "$completed"}, "count": {"$sum": 1}}},
    ]):
        sid = row["_id"]["subject"]
        if sid in per_subject:
            if row["_id"]["done"]:
                per_subject[sid]["done"] = row["count"]
            per_subject[sid]["total"] += row["count"]
    subject_progress = [
        SubjectProgress(
            subject_id=sid,
            subject_name=names[sid],
            total_tasks=v["total"],
            completed_tasks=v["done"],
            percent=round(v["done"] * 100 / v["total"]) if v["total"] else 0,
        )
        for sid, v in per_subject.items()
    ]

    upcoming_docs = (
        await db.tasks.find({"owner_id": owner_id, "completed": False})
        .sort([("deadline", 1), ("created_at", 1)])
        .limit(5)
        .to_list(5)
    )
    upcoming = [to_task(d, names, today) for d in upcoming_docs]

    material_docs = (
        await db.materials.find({"owner_id": owner_id}).sort("uploaded_at", -1).limit(4).to_list(4)
    )
    recent_materials = [to_material(d, names) for d in material_docs]

    activity_docs = (
        await db.activities.find({"owner_id": owner_id}).sort("created_at", -1).limit(8).to_list(8)
    )
    recent_activities = [_activity_item(d) for d in activity_docs]

    total_tasks = pending_tasks + completed_tasks
    return DashboardStats(
        total_subjects=total_subjects,
        total_materials=total_materials,
        pending_tasks=pending_tasks,
        completed_tasks=completed_tasks,
        overdue_tasks=overdue_tasks,
        progress=ProgressSummary(
            total_tasks=total_tasks,
            completed_tasks=completed_tasks,
            percent=round(completed_tasks * 100 / total_tasks) if total_tasks else 0,
        ),
        subject_progress=subject_progress,
        upcoming_tasks=upcoming,
        recent_materials=recent_materials,
        recent_activities=recent_activities,
    )


@router.get("/analytics", response_model=AnalyticsData)
async def get_analytics(user: dict = Depends(require_user)):
    """Real study metrics for the Learning Analytics page: the last 7 days of task
    created/completed counts, pending work by priority, materials per subject."""
    owner_id = user["user_id"]
    today = today_iso()
    now = datetime.now(timezone.utc)

    weekly = [
        {"date": (now - timedelta(days=i)).date().strftime("%Y-%m-%d"),
         "label": (now - timedelta(days=i)).date().strftime("%a"),
         "completed": 0, "created": 0}
        for i in range(6, -1, -1)
    ]
    index = {w["date"]: i for i, w in enumerate(weekly)}
    field_map = {"created_at": "created", "completed_at": "completed"}
    # Motor returns naive UTC datetimes; .date() is the UTC calendar day, matching today_iso().
    async for doc in db.tasks.find(
        {"owner_id": owner_id}, {"created_at": 1, "completed_at": 1}
    ):
        for field, bucket in field_map.items():
            ts = doc.get(field)
            if isinstance(ts, datetime):
                key = ts.replace(tzinfo=timezone.utc).date().strftime("%Y-%m-%d")
                if key in index:
                    weekly[index[key]][bucket] += 1

    pending_by_priority = {"high": 0, "medium": 0, "low": 0}
    async for row in db.tasks.aggregate([
        {"$match": {"owner_id": owner_id, "completed": False}},
        {"$group": {"_id": "$priority", "count": {"$sum": 1}}},
    ]):
        if row["_id"] in pending_by_priority:
            pending_by_priority[row["_id"]] = row["count"]

    subject_docs = await db.subjects.find({"owner_id": owner_id}, {"id": 1, "name": 1}).to_list(1000)
    names = {d["id"]: d["name"] for d in subject_docs}
    material_counts: dict[str, int] = {}
    async for row in db.materials.aggregate([
        {"$match": {"owner_id": owner_id}},
        {"$group": {"_id": "$subject_id", "count": {"$sum": 1}}},
    ]):
        if row["_id"] in names:
            material_counts[row["_id"]] = row["count"]
    materials_by_subject = [
        SubjectMaterialCount(subject_name=names[sid], count=count)
        for sid, count in sorted(material_counts.items(), key=lambda kv: -kv[1])[:6]
    ]

    totals = AnalyticsTotals(
        total_subjects=len(subject_docs),
        total_materials=sum(material_counts.values()),
        pending_tasks=sum(pending_by_priority.values()),
        completed_tasks=await db.tasks.count_documents({"owner_id": owner_id, "completed": True}),
        overdue_tasks=await db.tasks.count_documents(
            {"owner_id": owner_id, "completed": False, "deadline": {"$lt": today}}
        ),
    )
    return AnalyticsData(
        weekly=[WeekPoint(**w) for w in weekly],
        pending_by_priority=PendingByPriority(**pending_by_priority),
        materials_by_subject=materials_by_subject,
        totals=totals,
    )
