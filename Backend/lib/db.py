"""Shared Mongo handle — import `client`/`db` from here (server.py, routers, seed.py)."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo import ASCENDING, DESCENDING, IndexModel

load_dotenv(Path(__file__).parent.parent / ".env")

mongo_url = os.environ["MONGO_URL"]
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ["DB_NAME"]]

logger = logging.getLogger(__name__)

# One entry per collection: every field a route filters, sorts, or dedupes on. Applied by ensure_indexes() at startup.
INDEXES: dict[str, list[IndexModel]] = {
    "status_checks": [IndexModel([("timestamp", DESCENDING)], name="timestamp_desc")],
    # LearnMate AI — every index covers a field the routers filter, sort or join on.
    "users": [IndexModel([("user_id", ASCENDING)], name="user_id", unique=True)],
    "subjects": [
        IndexModel([("id", ASCENDING)], name="id", unique=True),
        IndexModel([("owner_id", ASCENDING), ("created_at", ASCENDING)], name="owner_created"),
    ],
    "tasks": [
        IndexModel([("id", ASCENDING)], name="id", unique=True),
        # pending/completed lists: equality on owner+completed, sort on deadline
        IndexModel([("owner_id", ASCENDING), ("completed", ASCENDING), ("deadline", ASCENDING)], name="owner_completed_deadline"),
        IndexModel([("owner_id", ASCENDING), ("subject_id", ASCENDING)], name="owner_subject"),
    ],
    "materials": [
        IndexModel([("id", ASCENDING)], name="id", unique=True),
        IndexModel([("owner_id", ASCENDING), ("uploaded_at", DESCENDING)], name="owner_uploaded"),
        IndexModel([("owner_id", ASCENDING), ("subject_id", ASCENDING)], name="owner_subject"),
    ],
    "activities": [
        IndexModel([("owner_id", ASCENDING), ("created_at", DESCENDING)], name="owner_created"),
    ],
    # Phase 2 — AI Tutor. Every query on these opens with owner_id (isolation boundary).
    "doc_chunks": [
        IndexModel([("owner_id", ASCENDING), ("material_id", ASCENDING)], name="owner_material"),
        IndexModel([("owner_id", ASCENDING), ("subject_id", ASCENDING)], name="owner_subject"),
    ],
    "tutor_conversations": [
        IndexModel([("id", ASCENDING)], name="id", unique=True),
        IndexModel([("owner_id", ASCENDING), ("updated_at", DESCENDING)], name="owner_updated"),
    ],
    "tutor_messages": [
        IndexModel([("owner_id", ASCENDING), ("conversation_id", ASCENDING), ("created_at", ASCENDING)], name="owner_conv_created"),
    ],
    "quizzes": [
        IndexModel([("id", ASCENDING)], name="id", unique=True),
        IndexModel([("owner_id", ASCENDING), ("created_at", DESCENDING)], name="owner_created"),
    ],
}


async def ensure_indexes() -> None:
    for collection, models in INDEXES.items():
        for model in models:  # one at a time so a bad spec skips only itself
            try:
                await db[collection].create_indexes([model])
            except Exception as exc:  # never block boot on an index; the log line names what to fix
                logger.error("ensure_indexes(%s.%s): %s", collection, model.document["name"], exc)
