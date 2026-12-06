"""AI Tutor (RAG) endpoints. Everything is owner-scoped: documents, chunks, conversations
and messages are read with {"owner_id": <signed-in student>}; foreign ids answer 404.

Answer flow: retrieve the student's top passages (hybrid search) -> Claude Sonnet 5.5
streams an answer grounded ONLY in those passages, citing [n] -> cited [n] become sources.
"""

import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from clerk_auth import require_user
from lib.dates import as_utc
from lib.db import db
from lib.indexing import schedule_unindexed
from lib.retrieval import search_chunks
from models.tutor import (
    AskQuestion,
    Conversation,
    ConversationDetail,
    SourceRef,
    TutorDocument,
    TutorMessage,
    TutorStatus,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tutor", tags=["tutor"])

LLM_PROVIDER = "anthropic"
LLM_MODEL = "claude-sonnet-5-5"
TOP_K = 6
HISTORY_TURNS = 6  # previous messages replayed for follow-up context

NOT_FOUND_PHRASE = "I couldn't find this in your uploaded study materials."

SYSTEM_PROMPT = f"""You are LearnMate AI Tutor, a patient study assistant for a university student.
You answer ONLY from the numbered passages taken from the student's own uploaded PDFs.

Rules:
1. Use only facts stated in the passages. Do not add facts from general knowledge.
2. Cite every fact with its passage number in square brackets, e.g. [1] or [2][3].
3. If the passages do not contain the answer, reply starting with exactly:
   "{NOT_FOUND_PHRASE}" Then briefly say what the materials do cover, if relevant. Do not guess.
4. If the passages answer only part of the question, answer that part with citations and
   clearly state which part is not covered by the materials.
5. Use the conversation history to understand follow-up questions (e.g. "explain that again").
6. Be clear and well-structured: short paragraphs, "- " bullets for lists, **bold** for key terms.
   No headings, no tables. Keep answers focused (usually under 250 words)."""

NO_DOCS_ANSWER = (
    "You haven't got any readable study materials yet, so I have nothing to answer from. "
    "Upload a PDF in Study Materials (text-based PDFs work best) and ask me again."
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _conversation(doc: dict, count: int = 0) -> Conversation:
    return Conversation(
        id=doc["id"], title=doc["title"], created_at=as_utc(doc["created_at"]),
        updated_at=as_utc(doc["updated_at"]), message_count=count,
    )


def _message(doc: dict) -> TutorMessage:
    return TutorMessage(
        id=doc["id"], conversation_id=doc["conversation_id"], role=doc["role"],
        content=doc["content"], sources=[SourceRef(**s) for s in doc.get("sources", [])],
        created_at=as_utc(doc["created_at"]),
    )


async def _owned_conversation(owner_id: str, conversation_id: str) -> dict:
    doc = await db.tutor_conversations.find_one({"id": conversation_id, "owner_id": owner_id})
    if doc is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return doc


# ---------- documents ----------------------------------------------------------------

@router.get("/status", response_model=TutorStatus)
async def tutor_status(user: dict = Depends(require_user)):
    """The student's PDFs and their AI-readiness. Also queues indexing of any PDF not yet
    processed (e.g. uploaded in Phase 1), so the UI can simply poll this endpoint."""
    owner_id = user["user_id"]
    await schedule_unindexed(owner_id)
    docs = await db.materials.find({"owner_id": owner_id}).sort("uploaded_at", -1).to_list(1000)
    subjects = await db.subjects.find({"owner_id": owner_id}, {"id": 1, "name": 1}).to_list(1000)
    names = {s["id"]: s["name"] for s in subjects}
    out = [
        TutorDocument(
            material_id=d["id"], filename=d["filename"],
            subject_name=names.get(d["subject_id"], "Removed subject"),
            status=d.get("index_status") or "pending",
            pages=d.get("index_pages", 0) or 0, chunks=d.get("index_chunks", 0) or 0,
            error=d.get("index_error"),
        )
        for d in docs
    ]
    return TutorStatus(
        documents=out,
        ready_count=sum(1 for d in out if d.status == "ready"),
        processing_count=sum(1 for d in out if d.status in ("pending", "indexing")),
    )


# ---------- conversations ------------------------------------------------------------

@router.get("/conversations", response_model=list[Conversation])
async def list_conversations(user: dict = Depends(require_user)):
    owner_id = user["user_id"]
    docs = await db.tutor_conversations.find({"owner_id": owner_id}).sort("updated_at", -1).to_list(200)
    counts: dict[str, int] = {}
    async for row in db.tutor_messages.aggregate([
        {"$match": {"owner_id": owner_id}},
        {"$group": {"_id": "$conversation_id", "n": {"$sum": 1}}},
    ]):
        counts[row["_id"]] = row["n"]
    return [_conversation(d, counts.get(d["id"], 0)) for d in docs]


@router.post("/conversations", response_model=Conversation, status_code=201)
async def create_conversation(user: dict = Depends(require_user)):
    now = _now()
    doc = {"id": str(uuid.uuid4()), "owner_id": user["user_id"], "title": "New conversation",
           "created_at": now, "updated_at": now}
    await db.tutor_conversations.insert_one(doc)
    return _conversation(doc)


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(conversation_id: str, user: dict = Depends(require_user)):
    owner_id = user["user_id"]
    conv = await _owned_conversation(owner_id, conversation_id)
    msgs = await db.tutor_messages.find(
        {"owner_id": owner_id, "conversation_id": conversation_id}
    ).sort("created_at", 1).to_list(1000)
    return ConversationDetail(conversation=_conversation(conv, len(msgs)), messages=[_message(m) for m in msgs])


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(conversation_id: str, user: dict = Depends(require_user)):
    owner_id = user["user_id"]
    await _owned_conversation(owner_id, conversation_id)
    await db.tutor_messages.delete_many({"owner_id": owner_id, "conversation_id": conversation_id})
    await db.tutor_conversations.delete_one({"id": conversation_id, "owner_id": owner_id})


# ---------- ask (streaming) ------------------------------------------------------------

def _context_block(passages: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] (source: {p['filename']}, page {p['page']})\n{p['text']}" for i, p in enumerate(passages, start=1)
    )


def _cited_sources(answer: str, passages: list[dict]) -> list[dict]:
    """Map the [n] markers the model actually used to file/page references."""
    if answer.strip().startswith(NOT_FOUND_PHRASE[:30]):
        return []
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(passages)})
    return [
        {"ref": n, "material_id": passages[n - 1]["material_id"], "filename": passages[n - 1]["filename"],
         "page": passages[n - 1]["page"], "snippet": passages[n - 1]["text"][:280]}
        for n in used
    ]


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


@router.post("/conversations/{conversation_id}/messages")
async def ask(conversation_id: str, body: AskQuestion, user: dict = Depends(require_user)):
    """Stream an answer as Server-Sent Events:
    {"type":"delta","text":...}* then {"type":"done","message":{...}} or {"type":"error",...}."""
    owner_id = user["user_id"]
    conv = await _owned_conversation(owner_id, conversation_id)
    question = body.content.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank")

    history = await db.tutor_messages.find(
        {"owner_id": owner_id, "conversation_id": conversation_id}
    ).sort("created_at", -1).limit(HISTORY_TURNS).to_list(HISTORY_TURNS)
    history.reverse()

    now = _now()
    await db.tutor_messages.insert_one({
        "id": str(uuid.uuid4()), "owner_id": owner_id, "conversation_id": conversation_id,
        "role": "user", "content": question, "sources": [], "created_at": now,
    })
    updates: dict = {"updated_at": now}
    if conv["title"] == "New conversation":
        updates["title"] = (question[:60] + "…") if len(question) > 60 else question
    await db.tutor_conversations.update_one({"id": conversation_id, "owner_id": owner_id}, {"$set": updates})

    # Follow-ups ("explain it simpler") carry little search signal alone: blend in the last question.
    last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    passages = await search_chunks(owner_id, f"{question}\n{last_user}".strip(), k=TOP_K)

    async def save_answer(text: str, sources: list[dict]) -> dict:
        doc = {"id": str(uuid.uuid4()), "owner_id": owner_id, "conversation_id": conversation_id,
               "role": "assistant", "content": text, "sources": sources, "created_at": _now()}
        await db.tutor_messages.insert_one(doc)
        await db.tutor_conversations.update_one({"id": conversation_id, "owner_id": owner_id},
                                                {"$set": {"updated_at": doc["created_at"]}})
        return _message(doc).model_dump(mode="json")

    async def events():
        if not passages:
            # No indexed text at all: answer honestly without spending an LLM call.
            yield _sse({"type": "delta", "text": NO_DOCS_ANSWER})
            yield _sse({"type": "done", "message": await save_answer(NO_DOCS_ANSWER, [])})
            return
        api_key = os.environ.get("EMERGENT_LLM_KEY", "")
        if not api_key:
            yield _sse({"type": "error", "message": "The AI Tutor is not configured on the server."})
            return
        try:
            from emergentintegrations.llm.chat import LlmChat, StreamDone, TextDelta, UserMessage

            initial = [{"role": "system", "content": SYSTEM_PROMPT}] + [
                {"role": m["role"], "content": m["content"]} for m in history
            ]
            chat = LlmChat(
                api_key=api_key, session_id=f"tutor-{conversation_id}",
                system_message=SYSTEM_PROMPT, initial_messages=initial,
            ).with_model(LLM_PROVIDER, LLM_MODEL)
            prompt = (
                f"Passages from my study materials:\n\n{_context_block(passages)}\n\n"
                f"My question: {question}"
            )
            parts: list[str] = []
            async for ev in chat.stream_message(UserMessage(text=prompt)):
                if isinstance(ev, TextDelta):
                    parts.append(ev.content)
                    yield _sse({"type": "delta", "text": ev.content})
                elif isinstance(ev, StreamDone):
                    break
            answer = "".join(parts).strip()
            if not answer:
                raise RuntimeError("empty response from model")
            yield _sse({"type": "done", "message": await save_answer(answer, _cited_sources(answer, passages))})
        except Exception as exc:  # noqa: BLE001 - surface a friendly error, keep details in logs
            logger.exception("tutor answer failed: %s", exc)
            msg = str(exc).lower()
            friendly = (
                "The AI service is out of credits right now. Please top up the key balance and try again."
                if "budget" in msg or "credit" in msg or "insufficient" in msg
                else "The AI Tutor couldn't generate an answer just now. Please try again in a moment."
            )
            yield _sse({"type": "error", "message": friendly})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
