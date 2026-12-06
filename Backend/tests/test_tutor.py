"""LearnMate Phase 2 — AI Tutor (RAG) tests against the live backend.

Covers: PDF text extraction + chunking (unit), indexing of uploaded PDFs, hybrid retrieval
accuracy across multiple PDFs, grounded answers with page citations, honest "not found",
follow-up questions using history, and strict two-student isolation.
LLM tests make a handful of real Claude calls (small cost on the Emergent key).
"""

import json
import time

import pytest

from lib.pdf_text import chunk_pages, extract_pages
from tests.test_learnmate import SKIPPED, _make_student, _new_subject


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid multi-page text PDF (Helvetica), one string per page.
    Lines are wrapped at ~90 chars so pypdf extracts readable text."""
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objs: list[bytes] = []
    n = len(pages)
    font_id = 3 + 2 * n
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    for i, text in enumerate(pages):
        words, lines, cur = text.split(), [], ""
        for w in words:
            if len(cur) + len(w) + 1 > 90:
                lines.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        lines.append(cur)
        ops = ["BT", "/F1 11 Tf", "14 TL", "50 780 Td"] + [f"({esc(l)}) Tj T*" for l in lines] + ["ET"]
        stream = "\n".join(ops).encode()
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {4 + 2 * i} 0 R >>".encode()
        )
        objs.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for idx, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{idx} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


OS_PDF = make_pdf([
    "Operating Systems Lecture 4. Process scheduling decides which ready process runs next on the CPU. "
    "Round Robin scheduling gives each process a fixed time quantum, typically 10 to 100 milliseconds. "
    "When the quantum expires the process is preempted and moved to the back of the ready queue.",
    "Deadlocks. A deadlock is a situation where a set of processes are blocked because each process holds "
    "a resource and waits for another resource held by another process. The four Coffman conditions for "
    "deadlock are mutual exclusion, hold and wait, no preemption, and circular wait. Preventing any one of "
    "these four conditions prevents deadlock.",
])
DB_PDF = make_pdf([
    "Database Systems Unit 2. Normalization organizes relations to reduce redundancy. "
    "Third Normal Form (3NF) requires that every non-key attribute depends only on the primary key, "
    "with no transitive dependencies. BCNF is a stricter version of 3NF.",
])
SECRET_PDF = make_pdf([
    "Confidential notes of student B. The secret project codename is ZEPHYRQUOKKA and its launch "
    "date is the twelfth of March.",
])


# ---------- unit: extraction + chunking ----------------------------------------------------

def test_extract_pages_keeps_page_numbers():
    pages = extract_pages(OS_PDF)
    assert [p for p, _ in pages] == [1, 2]
    assert "Round Robin" in pages[0][1]
    assert "Coffman" in pages[1][1]


def test_chunking_is_page_bounded_and_overlaps():
    long_page = " ".join(f"Sentence number {i} explains a concept in detail." for i in range(80))
    chunks = chunk_pages([(1, long_page), (2, "Short page two text about indexing in databases.")])
    assert len(chunks) >= 3
    assert all(c["page"] in (1, 2) for c in chunks)
    assert chunks[-1]["page"] == 2 and "indexing" in chunks[-1]["text"]
    assert all(len(c["text"]) <= 1600 for c in chunks)
    p1 = [c for c in chunks if c["page"] == 1]
    last_sentence = p1[0]["text"].split(". ")[-1].strip(".")
    assert last_sentence in p1[1]["text"], "neighbouring chunks should overlap by one sentence"
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_unreadable_pdf_raises_value_error():
    with pytest.raises(ValueError):
        extract_pages(b"this is not a pdf")


# ---------- integration ----------------------------------------------------------------------

pytestmark = pytest.mark.skipif(SKIPPED, reason="CLERK_SECRET_KEY not set")


def _upload(client, headers, subject_id, name, data):
    res = client.post("/materials", headers=headers, data={"subject_id": subject_id},
                      files={"file": (name, data, "application/pdf")})
    assert res.status_code == 201, res.text
    return res.json()


def _wait_ready(client, headers, material_ids, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        docs = {d["material_id"]: d for d in client.get("/tutor/status", headers=headers).json()["documents"]}
        if all(docs.get(m, {}).get("status") in ("ready", "no_text", "failed") for m in material_ids):
            return docs
        time.sleep(1.5)
    raise AssertionError("indexing did not finish in time")


def _ask(client, headers, conv_id, question) -> dict:
    """Send a question, consume the SSE stream, return {"text", "message", "error"}."""
    out = {"text": "", "message": None, "error": None}
    with client.stream("POST", f"/tutor/conversations/{conv_id}/messages", headers=headers,
                       json={"content": question}, timeout=180) as res:
        assert res.status_code == 200, res.read()
        assert res.headers["content-type"].startswith("text/event-stream")
        for line in res.iter_lines():
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[6:])
            if ev["type"] == "delta":
                out["text"] += ev["text"]
            elif ev["type"] == "done":
                out["message"] = ev["message"]
            elif ev["type"] == "error":
                out["error"] = ev["message"]
    return out


@pytest.fixture(scope="module")
def tutor_world(client_module):
    """Student A: two subjects, two PDFs (OS 2 pages, DB 1 page). Student B: one secret PDF."""
    c = client_module
    a, b = _make_student("tutor-a"), _make_student("tutor-b")
    os_sub = _new_subject(c, a["headers"], "Operating Systems")
    db_sub = _new_subject(c, a["headers"], "Databases")
    m_os = _upload(c, a["headers"], os_sub["id"], "os-lecture-4.pdf", OS_PDF)
    m_db = _upload(c, a["headers"], db_sub["id"], "dbms-unit-2.pdf", DB_PDF)
    b_sub = _new_subject(c, b["headers"], "Private")
    m_b = _upload(c, b["headers"], b_sub["id"], "b-secret.pdf", SECRET_PDF)
    _wait_ready(c, a["headers"], [m_os["id"], m_db["id"]])
    _wait_ready(c, b["headers"], [m_b["id"]])
    return {"a": a, "b": b, "m_os": m_os, "m_db": m_db, "m_b": m_b}


@pytest.fixture(scope="module")
def client_module():
    import httpx
    from tests.conftest import API_URL

    with httpx.Client(base_url=API_URL, timeout=60.0) as c:
        yield c


def test_tutor_routes_require_auth(client):
    assert client.get("/tutor/status").status_code == 401
    assert client.get("/tutor/conversations").status_code == 401
    assert client.post("/tutor/conversations").status_code == 401
    assert client.post("/tutor/conversations/x/messages", json={"content": "hi"}).status_code == 401


def test_indexing_status_and_page_counts(client_module, tutor_world):
    docs = _wait_ready(client_module, tutor_world["a"]["headers"], [tutor_world["m_os"]["id"]])
    os_doc = docs[tutor_world["m_os"]["id"]]
    assert os_doc["status"] == "ready" and os_doc["pages"] == 2 and os_doc["chunks"] >= 2
    names = {d["filename"] for d in docs.values()}
    assert "b-secret.pdf" not in names, "student A must not see B's document status"


@pytest.mark.asyncio(loop_scope="module")
async def test_retrieval_accuracy_across_multiple_pdfs(tutor_world):
    from lib.retrieval import search_chunks

    owner = tutor_world["a"]["user_id"]
    hits = await search_chunks(owner, "What are the four conditions necessary for deadlock?", k=3)
    assert hits[0]["filename"] == "os-lecture-4.pdf" and hits[0]["page"] == 2
    hits = await search_chunks(owner, "transitive dependency normal form", k=3)
    assert hits[0]["filename"] == "dbms-unit-2.pdf"
    # semantic match with different wording than the text ("time slice" vs "time quantum")
    hits = await search_chunks(owner, "how long is each time slice in round robin CPU sharing", k=3)
    assert hits[0]["filename"] == "os-lecture-4.pdf" and hits[0]["page"] == 1


@pytest.mark.asyncio(loop_scope="module")
async def test_retrieval_never_crosses_students(tutor_world):
    from lib.retrieval import search_chunks

    hits = await search_chunks(tutor_world["a"]["user_id"], "ZEPHYRQUOKKA secret project codename", k=10)
    assert all(h["filename"] != "b-secret.pdf" for h in hits)
    hits_b = await search_chunks(tutor_world["b"]["user_id"], "deadlock Coffman conditions", k=10)
    assert all(h["filename"] == "b-secret.pdf" for h in hits_b)


def test_answer_grounded_with_sources_then_followup(client_module, tutor_world):
    c, h = client_module, tutor_world["a"]["headers"]
    conv = c.post("/tutor/conversations", headers=h).json()
    r1 = _ask(c, h, conv["id"], "What are the four Coffman conditions for deadlock?")
    assert r1["error"] is None, r1["error"]
    text = r1["text"].lower()
    for term in ("mutual exclusion", "hold and wait", "preemption", "circular wait"):
        assert term in text, f"answer missing '{term}': {r1['text']}"
    sources = r1["message"]["sources"]
    assert any(s["filename"] == "os-lecture-4.pdf" and s["page"] == 2 for s in sources), sources

    # follow-up relies on history ("the last one")
    r2 = _ask(c, h, conv["id"], "Explain the last of those conditions in one sentence.")
    assert r2["error"] is None, r2["error"]
    assert "circular" in r2["text"].lower(), r2["text"]

    detail = c.get(f"/tutor/conversations/{conv['id']}", headers=h).json()
    assert [m["role"] for m in detail["messages"]] == ["user", "assistant", "user", "assistant"]
    assert detail["conversation"]["title"].startswith("What are the four Coffman")


def test_answer_absent_from_documents_is_admitted(client_module, tutor_world):
    c, h = client_module, tutor_world["a"]["headers"]
    conv = c.post("/tutor/conversations", headers=h).json()
    r = _ask(c, h, conv["id"], "Who won the FIFA World Cup in 2014?")
    assert r["error"] is None, r["error"]
    assert "couldn't find" in r["text"].lower(), r["text"]
    assert "germany" not in r["text"].lower(), "must not answer from general knowledge"
    assert r["message"]["sources"] == []


def test_student_b_cannot_get_a_conversation_or_answers(client_module, tutor_world):
    c = client_module
    ah, bh = tutor_world["a"]["headers"], tutor_world["b"]["headers"]
    conv = c.post("/tutor/conversations", headers=ah).json()
    assert c.get(f"/tutor/conversations/{conv['id']}", headers=bh).status_code == 404
    assert c.delete(f"/tutor/conversations/{conv['id']}", headers=bh).status_code == 404
    assert c.post(f"/tutor/conversations/{conv['id']}/messages", headers=bh,
                  json={"content": "hi"}).status_code == 404
    assert all(x["id"] != conv["id"] for x in c.get("/tutor/conversations", headers=bh).json())
    # B asking about A's content gets nothing from A's PDFs
    b_conv = c.post("/tutor/conversations", headers=bh).json()
    r = _ask(c, bh, b_conv["id"], "What are the four Coffman conditions for deadlock?")
    assert r["error"] is None, r["error"]
    assert all(s["filename"] == "b-secret.pdf" for s in r["message"]["sources"])
    assert "hold and wait" not in r["text"].lower(), r["text"]


def test_no_documents_message_without_llm(client_module):
    c = client_module
    fresh = _make_student("tutor-empty")
    conv = c.post("/tutor/conversations", headers=fresh["headers"]).json()
    r = _ask(c, fresh["headers"], conv["id"], "What is a deadlock?")
    assert "upload a pdf" in r["text"].lower()
    status = c.get("/tutor/status", headers=fresh["headers"]).json()
    assert status["documents"] == [] and status["ready_count"] == 0


def test_deleting_material_removes_its_passages(client_module, tutor_world):
    c, h = client_module, tutor_world["a"]["headers"]
    sub = _new_subject(c, h, "Temp")
    m = _upload(c, h, sub["id"], "temp-notes.pdf", make_pdf(["Ephemeral topic: the Xylophonic theorem states nothing."]))
    _wait_ready(c, h, [m["id"]])
    assert c.delete(f"/materials/{m['id']}", headers=h).status_code == 204
    docs = c.get("/tutor/status", headers=h).json()["documents"]
    assert all(d["material_id"] != m["id"] for d in docs)


@pytest.mark.asyncio(loop_scope="module")
async def test_deleted_material_chunks_gone_from_db(tutor_world):
    from lib.db import db

    assert await db.doc_chunks.count_documents({"filename": "temp-notes.pdf",
                                                "owner_id": tutor_world["a"]["user_id"]}) == 0
