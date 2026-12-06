"""The signed-in student's profile. Identity (sign-in) belongs to Clerk; this app
owns only the profile document, keyed by the stable Clerk user id."""

from datetime import datetime

from pydantic import BaseModel, Field


class MeProfile(BaseModel):
    user_id: str
    email: str
    name: str
    created_at: datetime


class MeUpdate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
