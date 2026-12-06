"""Study-task models. The deadline is a plain YYYY-MM-DD string: ISO strings sort and
compare correctly, and a date-only field avoids midnight-timezone edge cases."""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

Priority = Literal["high", "medium", "low"]

DEADLINE_PATTERN = r"^\d{4}-\d{2}-\d{2}$"


class StudyTask(BaseModel):
    id: str
    subject_id: str
    subject_name: str = ""
    title: str
    description: str = ""
    deadline: str  # YYYY-MM-DD
    priority: Priority = "medium"
    completed: bool = False
    completed_at: Optional[datetime] = None
    created_at: datetime
    overdue: bool = False  # computed server-side against the server's "today"


class TaskCreate(BaseModel):
    subject_id: str
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    deadline: str = Field(pattern=DEADLINE_PATTERN)
    priority: Priority = "medium"


class TaskUpdate(BaseModel):
    subject_id: str | None = None
    title: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    deadline: str | None = Field(default=None, pattern=DEADLINE_PATTERN)
    priority: Priority | None = None
    completed: bool | None = None
