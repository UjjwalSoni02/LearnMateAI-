"""Study-material library: PDF uploads (max 10 MB) stored in GridFS with per-student
metadata in `materials`. Only PDFs are accepted; the size cap is enforced here on the
server, not just in the browser."""

import logging
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from gridfs.errors import NoFile

from clerk_auth import require_user
from lib.activity import log_activity
from lib.dates import as_utc
from lib.db import db
from lib.files import material_bucket
from lib.indexing import delete_chunks_for_material, schedule_index
from models.materials import Material

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/materials", tags=["materials"])

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB per file


async def _subject_names(owner_id: str) -> dict[str, str]:
    docs = await db.subjects.find({"owner_id": owner_id}, {"id": 1, "name": 1}).to_list(1000)
    return {d["id"]: d["name"] for d in docs}


def to_material(doc: dict, names: dict[str, str]) -> Material:
    return Material(
        id=doc["id"],
        subject_id=doc["subject_id"],
        subject_name=names.get(doc["subject_id"], "Removed subject"),
        filename=doc["filename"],
        size=doc["size"],
        content_type=doc.get("content_type", "application/pdf"),
        uploaded_at=as_utc(doc["uploaded_at"]),
    )


@router.get("", response_model=list[Material])
async def list_materials(user: dict = Depends(require_user), subject_id: str | None = None):
    """The student's materials, newest first, optionally filtered to one subject."""
    owner_id = user["user_id"]
    query: dict = {"owner_id": owner_id}
    if subject_id:
        query["subject_id"] = subject_id
    docs = await db.materials.find(query).sort("uploaded_at", -1).to_list(1000)
    names = await _subject_names(owner_id)
    return [to_material(d, names) for d in docs]


@router.post("", response_model=Material, status_code=201)
async def upload_material(
    subject_id: str = Form(...),
    file: UploadFile = File(...),
    user: dict = Depends(require_user),
):
    """Upload one PDF (<= 10 MB) into a subject. The bytes go to GridFS; only metadata
    is kept in the collection."""
    owner_id = user["user_id"]
    subject = await db.subjects.find_one({"id": subject_id, "owner_id": owner_id})
    if subject is None:
        raise HTTPException(status_code=404, detail="Subject not found")

    filename = (file.filename or "").strip() or "document.pdf"
    content_type = file.content_type or ""
    # Some browsers send a generic/empty content type — accept a .pdf name as proof too.
    if content_type != "application/pdf" and not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are supported")

    data = await file.read()
    if len(data) == 0:
        raise HTTPException(status_code=422, detail="The uploaded file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is larger than the 10 MB limit")

    # Motor's async GridFS API: upload_from_stream accepts raw bytes as the source.
    gridfs_id = await material_bucket().upload_from_stream(
        filename, data, metadata={"owner_id": owner_id, "content_type": "application/pdf"}
    )
    doc = {
        "id": str(uuid.uuid4()),
        "owner_id": owner_id,  # stamped from the verified principal
        "subject_id": subject_id,
        "filename": filename,
        "size": len(data),
        "content_type": "application/pdf",
        "gridfs_id": gridfs_id,  # internal — never serialized into a response
        "uploaded_at": datetime.now(timezone.utc),
    }
    await db.materials.insert_one(doc)
    await log_activity(owner_id, "material_uploaded", f"Uploaded '{filename}' to {subject['name']}")
    schedule_index(owner_id, doc["id"])  # Phase 2: make it searchable by the AI Tutor (background)
    return to_material(doc, {subject_id: subject["name"]})


@router.get("/{material_id}/file")
async def download_material(material_id: str, user: dict = Depends(require_user)):
    """Streams the PDF bytes back. Requires the caller's own session — foreign ids 404."""
    owner_id = user["user_id"]
    doc = await db.materials.find_one({"id": material_id, "owner_id": owner_id})
    if doc is None:
        raise HTTPException(status_code=404, detail="Material not found")
    try:
        stream = await material_bucket().open_download_stream(doc["gridfs_id"])
        data = await stream.read()
    except NoFile:
        logger.warning("download_material: GridFS file missing for %s", material_id)
        raise HTTPException(status_code=404, detail="File data is missing")
    # Content-Disposition headers are ASCII-only; drop anything else from the name.
    safe_name = "".join(ch for ch in doc["filename"] if 32 <= ord(ch) < 127) or "document.pdf"
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
    )


@router.delete("/{material_id}", status_code=204)
async def delete_material(material_id: str, user: dict = Depends(require_user)):
    """Deletes the metadata and the GridFS bytes for one of the student's materials."""
    owner_id = user["user_id"]
    doc = await db.materials.find_one_and_delete({"id": material_id, "owner_id": owner_id})
    if doc is None:
        raise HTTPException(status_code=404, detail="Material not found")
    await delete_chunks_for_material(owner_id, material_id)  # Phase 2: drop its AI Tutor passages
    try:
        await material_bucket().delete(doc["gridfs_id"])
    except NoFile:
        logger.warning("delete_material: GridFS file already missing for %s", material_id)
    await log_activity(owner_id, "material_deleted", f"Deleted '{doc['filename']}'")
