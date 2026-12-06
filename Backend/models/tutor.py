"""AI Tutor models: indexed-document status, conversations, messages, sources."""

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

IndexStatus = Literal["pending", "indexing", "ready", "no_text", "failed"]


class TutorDocument(BaseModel):
    material_id: str
    filename: str
    subject_name: str
    status: IndexStatus
    pages: int = 0
    chunks: int = 0
    error: Optional[str] = None


class TutorStatus(BaseModel):
    documents: List[TutorDocument]
    ready_count: int
    processing_count: int


class SourceRef(BaseModel):
    ref: int  # the [n] number used in the answer
    material_id: str
    filename: str
    page: int
    snippet: str


class TutorMessage(BaseModel):
    id: str
    conversation_id: str
    role: Literal["user", "assistant"]
    content: str
    sources: List[SourceRef] = []
    created_at: datetime


class Conversation(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class ConversationDetail(BaseModel):
    conversation: Conversation
    messages: List[TutorMessage]


class AskQuestion(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
