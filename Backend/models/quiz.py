"""Quiz Generator models. Correct answers are never sent before the quiz is submitted."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field


class QuizCreate(BaseModel):
    material_id: str
    num_questions: int = Field(default=5, ge=3, le=10)


class QuizQuestionPublic(BaseModel):
    question: str
    options: List[str]
    page: int


class QuizResultItem(BaseModel):
    question: str
    options: List[str]
    page: int
    chosen_index: Optional[int]
    correct_index: int
    is_correct: bool
    explanation: str


class Quiz(BaseModel):
    id: str
    material_id: str
    filename: str
    created_at: datetime
    questions: List[QuizQuestionPublic]
    submitted: bool
    score: Optional[int] = None
    total: int
    results: Optional[List[QuizResultItem]] = None  # present only after submission


class QuizSummary(BaseModel):
    id: str
    filename: str
    created_at: datetime
    submitted: bool
    score: Optional[int] = None
    total: int


class QuizSubmit(BaseModel):
    answers: List[Optional[int]]  # chosen option index per question (None = skipped)
