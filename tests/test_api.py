"""API tests. The embedding model and Ollama are swapped for fakes so the
tests run offline and fast."""
import json
import zlib
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIXTURE = ROOT / "tests" / "fixtures" / "os_notes.pdf"


class FakeEmbedder:
    """Bag-of-words hashing - crude, but enough to rank the right page first."""
    dim = 512

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                if len(w) > 3:
                    out[i, zlib.crc32(w.encode()) % self.dim] += 1
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


def fake_chat(prompt, system="", json_mode=False, temperature=0.2):
    if "multiple-choice" in prompt:
        return "```json\n" + json.dumps({"questions": [
            {"question": "Which condition is NOT a Coffman condition?",
             "options": ["Mutual exclusion", "Preemption", "Hold and wait", "Circular wait"],
             "answer": 1, "explanation": "It's *no* preemption."},
            {"question": "broken", "options": ["a"], "answer": 5},
        ]}) + "\n```"
    if "flashcards" in prompt:
        return json.dumps({"cards": [{"front": "Deadlock", "back": "Processes waiting on each other forever."}]})
    return "Round Robin gives each process a fixed time quantum [1]."


@pytest.fixture()
def client(tmp_path, monkeypatch):
    os.environ["EXAM_PREP_DATA"] = str(tmp_path)
    for m in [m for m in sys.modules if m.startswith("backend")]:
        del sys.modules[m]

    from fastapi.testclient import TestClient
    from backend.services import llm, rag_service
    from backend import main

    rag_service._store = rag_service.VectorStore(embedder=FakeEmbedder())
    monkeypatch.setattr(llm, "chat", fake_chat)
    with TestClient(main.app) as c:
        yield c


def upload(client):
    with open(FIXTURE, "rb") as f:
        return client.post("/documents/upload", files={"file": ("os_notes.pdf", f, "application/pdf")})


def test_health(client):
    assert client.get("/").json() == {"message": "Backend is running"}


def test_upload_and_list(client):
    r = upload(client)
    assert r.status_code == 200 and r.json()["chunks"] >= 3
    assert client.get("/documents").json()[0]["name"] == "os_notes.pdf"
    assert upload(client).status_code == 409  # duplicate


def test_rejects_non_pdf(client):
    r = client.post("/documents/upload", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_ask_needs_notes(client):
    assert client.post("/qa/ask", json={"question": "what is paging?"}).status_code == 404


def test_ask_returns_answer_with_sources(client):
    upload(client)
    r = client.post("/qa/ask", json={"question": "How does round robin scheduling work?", "k": 2})
    body = r.json()
    assert r.status_code == 200
    assert "[1]" in body["answer"]
    assert body["sources"][0]["page"] == 1  # scheduling is on page 1


def test_search_ranks_relevant_page(client):
    upload(client)
    from backend.services.rag_service import get_store
    hit = get_store().search("Coffman conditions circular wait deadlock", k=1)[0]
    assert hit["page"] == 2


def test_quiz_drops_invalid_questions(client):
    upload(client)
    r = client.post("/quiz", json={"topic": "deadlocks", "n": 5})
    qs = r.json()["questions"]
    assert len(qs) == 1 and qs[0]["answer"] == 1


def test_flashcards(client):
    upload(client)
    cards = client.post("/flashcards", json={"topic": "deadlocks", "n": 3}).json()["cards"]
    assert cards[0]["front"] == "Deadlock"


def test_progress_tracking(client):
    client.post("/progress", json={"topic": "Deadlocks", "score": 1, "total": 5})
    client.post("/progress", json={"topic": "paging", "score": 4, "total": 5})
    assert client.post("/progress", json={"topic": "x", "score": 6, "total": 5}).status_code == 400
    prog = client.get("/progress").json()
    assert prog["weak_topics"] == ["deadlocks"]
    assert len(prog["history"]) == 2


def test_delete_document(client):
    upload(client)
    assert client.delete("/documents/os_notes.pdf").status_code == 200
    assert client.get("/documents").json() == []
    assert client.delete("/documents/os_notes.pdf").status_code == 404
