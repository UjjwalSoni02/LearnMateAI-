"""GridFS access for study-material PDFs: the bytes live in Mongo (they survive
redeploys), while the `materials` collection holds the per-student metadata."""

from motor.motor_asyncio import AsyncIOMotorGridFSBucket

from lib.db import db

BUCKET_NAME = "materials_fs"


def material_bucket() -> AsyncIOMotorGridFSBucket:
    """A fresh GridFS bucket handle (cheap; the client underneath is shared)."""
    return AsyncIOMotorGridFSBucket(db, bucket_name=BUCKET_NAME)
