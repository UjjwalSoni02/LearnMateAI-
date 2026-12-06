"""Quiz Generator: multiple-choice quizzes written by Claude from ONE of the student's
already-indexed PDFs (reuses Phase 2A doc_chunks). Owner-scoped throughout; grading is
done on the server, and answers are hidden until submission."""

import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException

from clerk_auth import require_user
from lib.dates import as_utc
from lib.db import db
from models.quiz import Quiz, QuizCreate, QuizQuestionPublic, QuizResultItem, QuizSubmit, QuizSummary

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/quizzes", tags=["quizzes"])

LLM_PROVIDER = "anthropic"
LLM_MODEL = "claude-sonnet-5-5"
MAX_PASSAGES = 12
MAX_CONTEXT_CHARS = 10000

SYSTEM_PROMPT = """You write multiple-choice revision quizzes for a university student.
Use ONLY facts stated in the numbered passages from the student's own study material.
Return ONLY a JSON array, no prose, where each item is:
{"question": str, "options": [4 distinct short strings], "answer_index": 0-3,
 "explanation": "one sentence stating the fact from the material (never mention passage numbers)", "passage": <number of the passage used>}
Questions must be answerable from the passages, unambiguous, and varied. Do not invent facts."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_questions(raw: str, passages: list[dict], wanted: int) -> list[dict]:
    """Extract and validate the model's JSON; drop malformed items. Page comes from the
    cited passage, so every question points to a real page in the student's PDF."""
    match = re.search(r"\[.*\]", raw, re.S)
    if not match:
        raise ValueError("no JSON array in model output")
    items = json.loads(match.group(0))
    out = []
    for it in items if isinstance(items, list) else []:
        try:
            opts = [str(o).strip() for o in it["options"]]
            ans = int(it["answer_index"])
            ref = int(it.get("passage", 1))
            if len(opts) != 4 or len(set(opts)) != 4 or not 0 <= ans < 4 or not str(it["question"]).strip():
                continue
            page = passages[ref - 1]["page"] if 1 <= ref <= len(passages) else passages[0]["page"]
            out.append({"question": str(it["question"]).strip(), "options": opts, "answer_index": ans,
                        "explanation": str(it.get("explanation", "")).strip(), "page": page})
        except (KeyError, TypeError, ValueError):
            continue
    return out[:wanted]


def _to_quiz(doc: dict) -> Quiz:
    questions = doc["questions"]
    results = None
    if doc.get("submitted"):
        answers = doc.get("answers", [])
        results = [
            QuizResultItem(
                question=q["question"], options=q["options"], page=q["page"],
                chosen_index=answers[i] if i < len(answers) else None,
                correct_index=q["answer_index"],
                is_correct=i < len(answers) and answers[i] == q["answer_index"],
                explanation=q["explanation"],
            )
            for i, q in enumerate(questions)
        ]
    return Quiz(
        id=doc["id"], material_id=doc["material_id"], filename=doc["filename"],
        created_at=as_utc(doc["created_at"]),
        questions=[QuizQuestionPublic(question=q["question"], options=q["options"], page=q["page"]) for q in questions],
        submitted=bool(doc.get("submitted")), score=doc.get("score"), total=len(questions), results=results,
    )


async def _owned_quiz(owner_id: str, quiz_id: str) -> dict:
    doc = await db.quizzes.find_one({"id": quiz_id, "owner_id": owner_id})
    if doc is None:
        raise HTTPException(status_code=404, detail="Quiz not found")
    return doc


@router.post("", response_model=Quiz, status_code=201)
async def create_quiz(body: QuizCreate, user: dict = Depends(require_user)):
    owner_id = user["user_id"]
    material = await db.materials.find_one({"id": body.material_id, "owner_id": owner_id})
    if material is None:
        raise HTTPException(status_code=404, detail="Material not found")
    if material.get("index_status") != "ready":
        raise HTTPException(status_code=409, detail="This PDF isn't ready yet. Open the AI Tutor to process it, or choose another PDF.")
    chunks = await db.doc_chunks.find(
        {"owner_id": owner_id, "material_id": body.material_id}, {"_id": 0, "page": 1, "text": 1, "chunk_index": 1}
    ).sort("chunk_index", 1).to_list(2000)
    if not chunks:
        raise HTTPException(status_code=409, detail="No readable text was found in this PDF.")
    # Spread passages across the whole document, within the context budget.
    step = max(1, len(chunks) // MAX_PASSAGES)
    passages, total = [], 0
    for c in chunks[::step][:MAX_PASSAGES]:
        if total + len(c["text"]) > MAX_CONTEXT_CHARS and passages:
            break
        passages.append(c)
        total += len(c["text"])
    context = "\n\n".join(f"[{i}] (page {p['page']})\n{p['text']}" for i, p in enumerate(passages, start=1))

    api_key = os.environ.get("EMERGENT_LLM_KEY", "")
    if not api_key:
        raise HTTPException(status_code=503, detail="The Quiz Generator is not configured on the server.")
    try:
        from emergentintegrations.llm.chat import LlmChat, UserMessage

        # Non-streaming on purpose: the output is JSON that must be validated before use.
        chat = LlmChat(api_key=api_key, session_id=f"quiz-{uuid.uuid4()}", system_message=SYSTEM_PROMPT
                       ).with_model(LLM_PROVIDER, LLM_MODEL)
        raw = await chat.send_message(UserMessage(
            text=f"Passages:\n\n{context}\n\nWrite exactly {body.num_questions} questions."))
        questions = _parse_questions(raw or "", passages, body.num_questions)
    except Exception as exc:  # noqa: BLE001
        logger.exception("quiz generation failed: %s", exc)
        raise HTTPException(status_code=502, detail="The quiz couldn't be generated just now. Please try again.")
    if len(questions) < min(3, body.num_questions):
        raise HTTPException(status_code=502, detail="The quiz couldn't be generated just now. Please try again.")

    doc = {"id": str(uuid.uuid4()), "owner_id": owner_id, "material_id": body.material_id,
           "filename": material["filename"], "questions": questions, "submitted": False,
           "answers": [], "score": None, "created_at": _now()}
    await db.quizzes.insert_one(doc)
    return _to_quiz(doc)


@router.get("", response_model=list[QuizSummary])
async def list_quizzes(user: dict = Depends(require_user)):
    docs = await db.quizzes.find({"owner_id": user["user_id"]}).sort("created_at", -1).to_list(100)
    return [QuizSummary(id=d["id"], filename=d["filename"], created_at=as_utc(d["created_at"]),
                        submitted=bool(d.get("submitted")), score=d.get("score"), total=len(d["questions"]))
            for d in docs]


@router.get("/{quiz_id}", response_model=Quiz)
async def get_quiz(quiz_id: str, user: dict = Depends(require_user)):
    return _to_quiz(await _owned_quiz(user["user_id"], quiz_id))


@router.post("/{quiz_id}/submit", response_model=Quiz)
async def submit_quiz(quiz_id: str, body: QuizSubmit, user: dict = Depends(require_user)):
    owner_id = user["user_id"]
    doc = await _owned_quiz(owner_id, quiz_id)
    if doc.get("submitted"):
        raise HTTPException(status_code=409, detail="This quiz has already been submitted.")
    n = len(doc["questions"])
    if len(body.answers) != n or any(a is not None and not 0 <= a < 4 for a in body.answers):
        raise HTTPException(status_code=422, detail=f"Provide one answer (0-3 or null) for each of the {n} questions.")
    score = sum(1 for i, q in enumerate(doc["questions"]) if body.answers[i] == q["answer_index"])
    await db.quizzes.update_one({"id": quiz_id, "owner_id": owner_id},
                                {"$set": {"submitted": True, "answers": body.answers, "score": score, "submitted_at": _now()}})
    doc.update(submitted=True, answers=body.answers, score=score)
    return _to_quiz(doc)
