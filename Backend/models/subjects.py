"""Subject models. `id` is a string uuid4 (never Mongo's ObjectId) so it is always
JSON-serializable; counts are computed server-side per request."""

from datetime import datetime

from pydantic import BaseModel, Field


class Subject(BaseModel):
    id: str
    name: str
    description: str = ""
    created_at: datetime
    task_count: int = 0
    material_count: int = 0


class SubjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)


class SubjectUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)
