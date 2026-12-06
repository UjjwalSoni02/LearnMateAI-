"""Dashboard + analytics response models. Every number here is computed live from the
signed-in student's stored data — none of it is hardcoded."""

from datetime import datetime
from typing import List

from pydantic import BaseModel

from models.materials import Material
from models.tasks import StudyTask


class ProgressSummary(BaseModel):
    total_tasks: int
    completed_tasks: int
    percent: int


class SubjectProgress(BaseModel):
    subject_id: str
    subject_name: str
    total_tasks: int
    completed_tasks: int
    percent: int


class ActivityItem(BaseModel):
    id: str
    type: str
    message: str
    created_at: datetime


class DashboardStats(BaseModel):
    total_subjects: int
    total_materials: int
    pending_tasks: int
    completed_tasks: int
    overdue_tasks: int
    progress: ProgressSummary
    subject_progress: List[SubjectProgress]
    upcoming_tasks: List[StudyTask]
    recent_materials: List[Material]
    recent_activities: List[ActivityItem]


class WeekPoint(BaseModel):
    date: str  # YYYY-MM-DD
    label: str  # Mon, Tue, ...
    completed: int
    created: int


class PendingByPriority(BaseModel):
    high: int
    medium: int
    low: int


class SubjectMaterialCount(BaseModel):
    subject_name: str
    count: int


class AnalyticsTotals(BaseModel):
    total_subjects: int
    total_materials: int
    pending_tasks: int
    completed_tasks: int
    overdue_tasks: int


class AnalyticsData(BaseModel):
    weekly: List[WeekPoint]
    pending_by_priority: PendingByPriority
    materials_by_subject: List[SubjectMaterialCount]
    totals: AnalyticsTotals
