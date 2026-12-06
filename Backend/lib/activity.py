"""Append-only activity feed. Every meaningful user action writes one event here;
the dashboard's "Recent activities" widget reads them back."""

import logging
import uuid
from datetime import datetime, timezone

from lib.db import db

logger = logging.getLogger(__name__)


async def log_activity(owner_id: str, type: str, message: str) -> None:
    """Record one user-visible event. Must never break the action that triggered it."""
    try:
        await db.activities.insert_one({
            "id": str(uuid.uuid4()),
            "owner_id": owner_id,  # scoped to the student whose action produced it
            "type": type,
            "message": message,
            "created_at": datetime.now(timezone.utc),
        })
    except Exception as exc:  # noqa: BLE001 - feed loss is better than a failed user action
        logger.warning("log_activity(%s): %s", type, exc)
