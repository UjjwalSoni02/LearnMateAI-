"""Study-material models. PDF bytes live in GridFS; these documents are the
per-student metadata (never expose the internal gridfs_id)."""

from datetime import datetime

from pydantic import BaseModel


class Material(BaseModel):
    id: str
    subject_id: str
    subject_name: str = ""
    filename: str
    size: int  # bytes
    content_type: str
    uploaded_at: datetime
