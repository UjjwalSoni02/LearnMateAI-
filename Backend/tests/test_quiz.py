"""Quiz Generator tests (live backend, 1 real Claude call). Reuses the Phase 2A fixtures."""

import pytest

from tests.test_learnmate import SKIPPED, _make_student, _new_subject
from tests.test_tutor import OS_PDF, _upload, _wait_ready, client_module  # noqa: F401 (fixture)

pytestmark = pytest.mark.skipif(SKIPPED, reason="CLERK_SECRET_KEY not set")


@pytest.fixture(scope="module")
def quiz_world(client_module):  # noqa: F811
    c = client_module
    a, b = _make_student("quiz-a"), _make_student("quiz-b")
    sub = _new_subject(c, a["headers"], "Operating Systems")
    m = _upload(c, a["headers"], sub["id"], "os-lecture-4.pdf", OS_PDF)
    _wait_ready(c, a["headers"], [m["id"]])
    res = c.post("/quizzes", headers=a["headers"], json={"material_id": m["id"], "num_questions": 5}, timeout=180)
    assert res.status_code == 201, res.text
    return {"a": a, "b": b, "material": m, "quiz": res.json()}


def test_quiz_requires_auth(client):
    assert client.get("/quizzes").status_code == 401
    assert client.post("/quizzes", json={"material_id": "x"}).status_code == 401


def test_generated_quiz_shape_hides_answers(quiz_world):
    q = quiz_world["quiz"]
    assert q["total"] >= 3 and q["submitted"] is False and q["results"] is None
    for item in q["questions"]:
        assert len(item["options"]) == 4 and item["page"] in (1, 2)
        assert "answer_index" not in item


def test_submit_grades_on_server_and_locks(client_module, quiz_world):
    c, h, q = client_module, quiz_world["a"]["headers"], quiz_world["quiz"]
    assert c.post(f"/quizzes/{q['id']}/submit", headers=h, json={"answers": [0]}).status_code == 422
    res = c.post(f"/quizzes/{q['id']}/submit", headers=h, json={"answers": [0] * q["total"]})
    assert res.status_code == 200
    body = res.json()
    assert body["submitted"] is True and len(body["results"]) == q["total"]
    assert body["score"] == sum(1 for r in body["results"] if r["is_correct"])
    assert c.post(f"/quizzes/{q['id']}/submit", headers=h, json={"answers": [0] * q["total"]}).status_code == 409
    listed = c.get("/quizzes", headers=h).json()
    assert any(x["id"] == q["id"] and x["score"] == body["score"] for x in listed)


def test_quiz_isolation_between_students(client_module, quiz_world):
    c, bh = client_module, quiz_world["b"]["headers"]
    qid, mid = quiz_world["quiz"]["id"], quiz_world["material"]["id"]
    assert c.get(f"/quizzes/{qid}", headers=bh).status_code == 404
    assert c.post(f"/quizzes/{qid}/submit", headers=bh, json={"answers": [0] * 5}).status_code == 404
    assert c.post("/quizzes", headers=bh, json={"material_id": mid}).status_code == 404
    assert c.get("/quizzes", headers=bh).json() == []


def test_explanations_never_mention_passage_numbers(client_module, quiz_world):
    import re
    c, h, q = client_module, quiz_world["a"]["headers"], quiz_world["quiz"]
    res = c.get(f"/quizzes/{q['id']}", headers=h)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["submitted"] is True and body["results"] is not None and len(body["results"]) == q["total"]
    bad_pattern = re.compile(r"(?i)passage|\[\d+\]")
    for item in body["results"]:
        assert item["explanation"], f"empty explanation: {item}"
        assert not bad_pattern.search(item["explanation"]), f"forbidden reference found: {item['explanation']!r}"
        assert "page" in item and item["page"] is not None


def test_quiz_validation(client_module, quiz_world):
    c, h = client_module, quiz_world["a"]["headers"]
    assert c.post("/quizzes", headers=h, json={"material_id": quiz_world["material"]["id"], "num_questions": 50}).status_code == 422
    assert c.post("/quizzes", headers=h, json={"material_id": "missing"}).status_code == 404
