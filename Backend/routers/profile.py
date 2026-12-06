"""Current-student profile endpoints (GET/PATCH /api/me). On first sign-in the
profile is created from one Clerk lookup; after that it lives in this app's database.
The email is read-only — it is owned by the identity provider, never by the client."""

import logging
import os
from datetime import datetime, timezone

import requests
from fastapi import APIRouter, Depends, HTTPException
from pymongo import ReturnDocument

from clerk_auth import require_user
from lib.db import db
from models.profile import MeProfile, MeUpdate

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/me", tags=["profile"])

_CLERK_API = "https://api.clerk.com/v1"


def _clerk_user(user_id: str) -> dict | None:
    """One Clerk lookup, on first sign-in only, to learn the account's email/name."""
    secret = os.environ.get("CLERK_SECRET_KEY", "")
    if not secret:
        return None
    try:
        res = requests.get(
            f"{_CLERK_API}/users/{user_id}",
            timeout=10,
            headers={"Authorization": f"Bearer {secret}", "User-Agent": "learnmate-app"},
        )
        res.raise_for_status()
        return res.json()
    except Exception as exc:  # noqa: BLE001 - a failed lookup degrades to defaults, retried next sign-in
        logger.warning("Clerk user lookup failed for %s: %s", user_id, exc)
        return None


def _identity_from_clerk(raw: dict | None) -> tuple[str, str]:
    """(email, full name) from a Clerk user object, best effort."""
    if not raw:
        return "", "Student"
    emails = raw.get("email_addresses", []) or []
    primary_id = raw.get("primary_email_address_id", "")
    email = next((e.get("email_address", "") for e in emails if e.get("id") == primary_id), "")
    if not email and emails:
        email = emails[0].get("email_address", "")
    name = " ".join(filter(None, [raw.get("first_name"), raw.get("last_name")])).strip()
    return email, name or "Student"


async def ensure_profile(user_id: str) -> dict:
    """Create the profile document on first sight. Identity fields are stamped from the
    verified Clerk account — never taken from a request body."""
    profile = await db.users.find_one({"user_id": user_id})
    if profile:
        return profile
    email, name = _identity_from_clerk(_clerk_user(user_id))
    doc = {
        "user_id": user_id,
        "email": email,
        "name": name,
        "created_at": datetime.now(timezone.utc),
    }
    await db.users.update_one({"user_id": user_id}, {"$setOnInsert": doc}, upsert=True)
    found = await db.users.find_one({"user_id": user_id})
    return found if found else doc


def _clean(doc: dict) -> dict:
    doc = dict(doc)
    doc.pop("_id", None)
    return doc


@router.get("", response_model=MeProfile)
async def get_me(user: dict = Depends(require_user)):
    profile = await ensure_profile(user["user_id"])
    return MeProfile(**_clean(profile))


@router.patch("", response_model=MeProfile)
async def update_me(body: MeUpdate, user: dict = Depends(require_user)):
    """Whitelisted update: `name` is the only client-editable field."""
    name = body.name.strip()
    if not name:
        raise HTTPException(status_code=422, detail="Name cannot be blank")
    await ensure_profile(user["user_id"])
    profile = await db.users.find_one_and_update(
        {"user_id": user["user_id"]},
        {"$set": {"name": name}},
        projection={"_id": 0},
        return_document=ReturnDocument.AFTER,
    )
    return MeProfile(**profile)
