"""LearnMate AI backend tests: auth gating, CRUD, persistence, and per-user data isolation.

Runs against the live uvicorn process (see conftest). Clerk dev-instance session tokens
are minted through the Clerk Backend API with the app's sk_test_ key (never printed,
never asserted on failure of unrelated tests).
"""

import os
import random
import string
import json as jsonlib
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError

from dotenv import load_dotenv

load_dotenv(str(Path(__file__).resolve().parents[1] / ".env"))

CLERK_API = "https://api.clerk.com/v1"
SECRET = os.environ.get("CLERK_SECRET_KEY", "")
SKIPPED = not SECRET  # no Clerk keys -> the protected-route suite cannot run

PDF_BYTES = b"%PDF-1.4\n% LearnMate test file\n1 0 obj\n%%EOF\n"


def _bapi(path: str, body: dict) -> dict:
    """POST to the Clerk Backend API (dev instance)."""
    req = urllib.request.Request(
        CLERK_API + path,
        data=jsonlib.dumps(body).encode(),
        method="POST",
        headers={"Authorization": f"Bearer {SECRET}", "Content-Type": "application/json",
                 "User-Agent": "learnmate-test"},
    )
    with urllib.request.urlopen(req, timeout=30) as res:
        return jsonlib.load(res)


def _unique_email(prefix: str) -> str:
    suffix = "".join(random.choices(string.ascii_lowercase + string.digits, k=10))
    return f"{prefix}-{suffix}@example.com"


def _make_student(prefix: str) -> dict:
    """Create a Clerk test user + session token; return auth headers for the API."""
    email = _unique_email(prefix)
    user = _bapi("/users", {
        "email_address": [email],
        "password": "Test-pass-12345!",
        "first_name": prefix.capitalize(),
        "skip_password_checks": True,
    })
    session = _bapi("/sessions", {"user_id": user["id"]})
    token = _bapi(f"/sessions/{session['id']}/tokens", {"expires_in_seconds": 3600})["jwt"]
    return {"user_id": user["id"], "email": email, "token": token,
            "headers": {"Authorization": f"Bearer {token}"}}


import pytest

pytestmark = pytest.mark.skipif(SKIPPED, reason="CLERK_SECRET_KEY not set (Clerk not provisioned)")


@pytest.fixture(scope="session")
def student_a():
    return _make_student("lm-a")


@pytest.fixture(scope="session")
def student_b():
    return _make_student("lm-b")


def _new_subject(client, headers, name: str, description: str = "") -> dict:
    res = client.post("/subjects", json={"name": name, "description": description}, headers=headers)
    assert res.status_code == 201, res.text
    return res.json()


def _future_date(days: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(days=days)).strftime("%Y-%m-%d")


# --- auth gating ---------------------------------------------------------------

def test_protected_routes_reject_anonymous(client):
    """No session token -> 401 on every data route (fail closed)."""
    for method, path in [
        ("get", "/me"), ("get", "/subjects"), ("get", "/tasks"), ("get", "/materials"),
        ("get", "/dashboard"), ("get", "/analytics"),
    ]:
        res = getattr(client, method)(path)
        assert res.status_code == 401, f"{method} {path} -> {res.status_code}"
    assert client.post("/subjects", json={"name": "X"}).status_code == 401
    assert client.post("/tasks", json={}).status_code == 401
    assert client.patch("/subjects/whatever", json={"name": "x"}).status_code == 401


def test_garbage_session_token_rejected(client):
    res = client.get("/subjects", headers={"Authorization": "Bearer not-a-real-jwt"})
    assert res.status_code == 401


# --- profile (registration surface) --------------------------------------------

def test_me_profile_created_and_persistent(client, student_a):
    res = client.get("/me", headers=student_a["headers"])
    assert res.status_code == 200
    body = res.json()
    assert body["email"] == student_a["email"]
    assert body["name"]
    assert body["user_id"] == student_a["user_id"]
    # Second call reads the same stored profile (persistence, not a fresh random doc).
    res2 = client.get("/me", headers=student_a["headers"])
    assert res2.status_code == 200
    assert res2.json()["created_at"] == body["created_at"]


def test_me_name_update(client, student_a):
    res = client.patch("/me", json={"name": "Ada Lovelace"}, headers=student_a["headers"])
    assert res.status_code == 200
    assert res.json()["name"] == "Ada Lovelace"
    # Blank names are rejected server-side.
    assert client.patch("/me", json={"name": "   "}, headers=student_a["headers"]).status_code == 422
    client.patch("/me", json={"name": "Ada"}, headers=student_a["headers"])


# --- subject CRUD ----------------------------------------------------------------

def test_subject_crud_and_persistence(client, student_a):
    headers = student_a["headers"]
    subject = _new_subject(client, headers, "Database Systems", "Normalization, indexing, transactions")
    sid = subject["id"]
    assert subject["name"] == "Database Systems"
    assert subject["task_count"] == 0 and subject["material_count"] == 0

    listed = client.get("/subjects", headers=headers).json()
    assert any(s["id"] == sid for s in listed), "subject did not persist"

    res = client.patch(f"/subjects/{sid}", json={"description": "Updated description"}, headers=headers)
    assert res.status_code == 200
    assert res.json()["description"] == "Updated description"
    assert res.json()["name"] == "Database Systems"

    res = client.patch(f"/subjects/{sid}", json={"name": "DBMS"}, headers=headers)
    assert res.status_code == 200 and res.json()["name"] == "DBMS"

    assert client.delete(f"/subjects/{sid}", headers=headers).status_code == 204
    listed = client.get("/subjects", headers=headers).json()
    assert not any(s["id"] == sid for s in listed)
    # Editing/deleting a missing (or deleted) subject is a 404.
    assert client.patch(f"/subjects/{sid}", json={"name": "Zombie"}, headers=headers).status_code == 404


def test_subject_validation(client, student_a):
    headers = student_a["headers"]
    assert client.post("/subjects", json={"name": ""}, headers=headers).status_code == 422
    assert client.post("/subjects", json={"name": "x" * 121}, headers=headers).status_code == 422
    assert client.post("/subjects", json={"description": "no name"}, headers=headers).status_code == 422


def test_subject_delete_cascades_to_tasks_and_materials(client, student_a):
    headers = student_a["headers"]
    subject = _new_subject(client, headers, "Ephemeral Subject")
    sid = subject["id"]
    task = client.post("/tasks", headers=headers, json={
        "subject_id": sid, "title": "Doomed task", "deadline": _future_date(3), "priority": "low",
    }).json()
    mat = client.post("/materials", headers=headers, data={"subject_id": sid},
                      files={"file": ("doomed.pdf", PDF_BYTES, "application/pdf")}).json()
    assert client.delete(f"/subjects/{sid}", headers=headers).status_code == 204
    task_ids = [t["id"] for t in client.get("/tasks", headers=headers).json()]
    assert task["id"] not in task_ids, "subject delete left an orphan task"
    mat_ids = [m["id"] for m in client.get("/materials", headers=headers).json()]
    assert mat["id"] not in mat_ids, "subject delete left an orphan material"


# --- task CRUD -------------------------------------------------------------------

def test_task_crud_complete_toggle_and_validation(client, student_a):
    headers = student_a["headers"]
    subject = _new_subject(client, headers, "Algorithms", "Graphs and DP")
    sid = subject["id"]

    res = client.post("/tasks", headers=headers, json={
        "subject_id": sid, "title": "Revise dynamic programming",
        "description": "Matrix chain + LIS", "deadline": _future_date(7), "priority": "high",
    })
    assert res.status_code == 201
    task = res.json()
    assert task["priority"] == "high" and task["completed"] is False and task["overdue"] is False
    assert task["subject_name"] == "Algorithms"
    tid = task["id"]

    # Persistence via the pending filter, deadline-ordered.
    pending = client.get("/tasks", headers=headers, params={"status": "pending"}).json()
    assert any(t["id"] == tid for t in pending)

    # Full edit path.
    res = client.patch(f"/tasks/{tid}", headers=headers, json={"title": "Revise DP", "priority": "medium"})
    assert res.status_code == 200
    assert res.json()["title"] == "Revise DP" and res.json()["priority"] == "medium"

    # Complete toggle stamps completed_at server-side.
    res = client.patch(f"/tasks/{tid}", headers=headers, json={"completed": True})
    assert res.status_code == 200 and res.json()["completed"] is True
    assert res.json()["completed_at"]
    completed = client.get("/tasks", headers=headers, params={"status": "completed"}).json()
    assert any(t["id"] == tid for t in completed)
    pending = client.get("/tasks", headers=headers, params={"status": "pending"}).json()
    assert not any(t["id"] == tid for t in pending)

    # Un-completing clears the timestamp.
    res = client.patch(f"/tasks/{tid}", headers=headers, json={"completed": False})
    assert res.json()["completed_at"] is None

    # Validation: bad priority, malformed deadline, unknown subject.
    assert client.post("/tasks", headers=headers, json={
        "subject_id": sid, "title": "x", "deadline": _future_date(1), "priority": "urgent",
    }).status_code == 422
    assert client.post("/tasks", headers=headers, json={
        "subject_id": sid, "title": "x", "deadline": "January 5", "priority": "low",
    }).status_code == 422
    assert client.post("/tasks", headers=headers, json={
        "subject_id": "no-such-subject", "title": "x", "deadline": _future_date(1),
    }).status_code == 404

    assert client.delete(f"/tasks/{tid}", headers=headers).status_code == 204
    assert client.patch(f"/tasks/{tid}", json={"completed": True}, headers=headers).status_code == 404


# --- materials -------------------------------------------------------------------

def test_material_upload_download_delete(client, student_a):
    headers = student_a["headers"]
    subject = _new_subject(client, headers, "Operating Systems")
    sid = subject["id"]

    res = client.post("/materials", headers=headers, data={"subject_id": sid},
                      files={"file": ("lecture-01.pdf", PDF_BYTES, "application/pdf")})
    assert res.status_code == 201, res.text
    mat = res.json()
    assert mat["filename"] == "lecture-01.pdf"
    assert mat["size"] == len(PDF_BYTES)
    assert mat["subject_name"] == "Operating Systems"
    mid = mat["id"]

    # Bytes survive the round trip through GridFS.
    res = client.get(f"/materials/{mid}/file", headers=headers)
    assert res.status_code == 200
    assert res.content == PDF_BYTES
    assert res.headers["content-type"].startswith("application/pdf")

    # Only PDFs are accepted.
    res = client.post("/materials", headers=headers, data={"subject_id": sid},
                      files={"file": ("notes.txt", b"plain text", "text/plain")})
    assert res.status_code == 415

    # The 10 MB cap is enforced server-side.
    oversized = b"x" * (10 * 1024 * 1024 + 1)
    res = client.post("/materials", headers=headers, data={"subject_id": sid},
                      files={"file": ("too-big.pdf", oversized, "application/pdf")})
    assert res.status_code == 413

    # Subject filter returns the material under its subject and not others.
    other = _new_subject(client, headers, "Networks")
    filtered = client.get("/materials", headers=headers, params={"subject_id": sid}).json()
    assert [m["id"] for m in filtered] == [mid]

    assert client.delete(f"/materials/{mid}", headers=headers).status_code == 204
    assert client.get(f"/materials/{mid}/file", headers=headers).status_code == 404
    assert client.delete(f"/materials/{mid}", headers=headers).status_code == 404


# --- dashboard + analytics (real data) -------------------------------------------

def test_dashboard_counts_are_real(client, student_a):
    headers = student_a["headers"]
    stats = client.get("/dashboard", headers=headers).json()
    listed = client.get("/subjects", headers=headers).json()
    assert stats["total_subjects"] == len(listed)
    total_tasks = stats["pending_tasks"] + stats["completed_tasks"]
    expected_percent = round(stats["completed_tasks"] * 100 / total_tasks) if total_tasks else 0
    assert stats["progress"]["percent"] == expected_percent
    for key in ("upcoming_tasks", "recent_materials", "recent_activities", "subject_progress"):
        assert key in stats

    analytics = client.get("/analytics", headers=headers).json()
    assert len(analytics["weekly"]) == 7
    assert sum(p["completed"] for p in analytics["weekly"]) <= stats["completed_tasks"]
    assert analytics["totals"]["total_subjects"] == len(listed)


# --- user data isolation ----------------------------------------------------------

def test_user_data_isolation(client, student_a, student_b):
    """B must not see, edit, delete or download anything of A's — by list, by id, 404."""
    ah, bh = student_a["headers"], student_b["headers"]
    subject = _new_subject(client, ah, "Secret Subject A", "Only A can see this")
    task = client.post("/tasks", headers=ah, json={
        "subject_id": subject["id"], "title": "A's private task",
        "deadline": _future_date(2), "priority": "high",
    }).json()
    mat = client.post("/materials", headers=ah, data={"subject_id": subject["id"]},
                      files={"file": ("a-private.pdf", PDF_BYTES, "application/pdf")}).json()

    assert client.get("/subjects", headers=bh).json() == []
    assert client.get("/tasks", headers=bh).json() == []
    assert client.get("/materials", headers=bh).json() == []
    b_stats = client.get("/dashboard", headers=bh).json()
    assert b_stats["total_subjects"] == 0 and b_stats["total_materials"] == 0
    assert b_stats["pending_tasks"] == 0 and b_stats["completed_tasks"] == 0

    # B reaching for A's records by id: 404 (never 403 — that would leak existence).
    assert client.patch(f"/subjects/{subject['id']}", json={"name": "hijacked"}, headers=bh).status_code == 404
    assert client.delete(f"/subjects/{subject['id']}", headers=bh).status_code == 404
    assert client.patch(f"/tasks/{task['id']}", json={"completed": True}, headers=bh).status_code == 404
    assert client.delete(f"/tasks/{task['id']}", headers=bh).status_code == 404
    assert client.get(f"/materials/{mat['id']}/file", headers=bh).status_code == 404
    assert client.delete(f"/materials/{mat['id']}", headers=bh).status_code == 404

    # A still sees everything intact after B's failed attempts.
    a_subjects = client.get("/subjects", headers=ah).json()
    assert any(s["id"] == subject["id"] and s["name"] == "Secret Subject A" for s in a_subjects)
    a_tasks = client.get("/tasks", headers=ah).json()
    assert any(t["id"] == task["id"] and t["completed"] is False for t in a_tasks)

    # A's own data is still downloadable.
    assert client.get(f"/materials/{mat['id']}/file", headers=ah).status_code == 200
