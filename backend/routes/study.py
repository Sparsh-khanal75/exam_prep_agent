"""Quiz + flashcard generation from the notes, and progress tracking."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.routes.qa import format_context
from backend.services import llm, progress
from backend.services.rag_service import VectorStore, get_store

router = APIRouter(tags=["study"])


class GenRequest(BaseModel):
    topic: str = Field(min_length=2)
    n: int = Field(5, ge=1, le=15)
    document: str | None = None


class QuizResult(BaseModel):
    topic: str
    score: int = Field(ge=0)
    total: int = Field(gt=0)


QUIZ_PROMPT = """Using ONLY the notes below, write {n} multiple-choice questions about "{topic}".
Return JSON: {{"questions": [{{"question": str, "options": [4 strings], "answer": index 0-3, "explanation": str}}]}}

Notes:
{context}"""

CARDS_PROMPT = """Using ONLY the notes below, write {n} flashcards about "{topic}".
Keep fronts short (a term or question) and backs to 1-2 sentences.
Return JSON: {{"cards": [{{"front": str, "back": str}}]}}

Notes:
{context}"""


def _context(store, req: GenRequest) -> str:
    # pull a few more chunks than for Q&A so questions aren't all from one paragraph
    hits = store.search(req.topic, k=min(req.n + 3, 10), source=req.document)
    if not hits:
        raise HTTPException(404, "No notes uploaded yet - upload a PDF first")
    return format_context(hits)


def _generate(prompt: str, key: str) -> list:
    try:
        data = llm.parse_json(llm.chat(prompt, json_mode=True, temperature=0.5))
    except llm.LLMError as e:
        raise HTTPException(503, str(e))
    items = data.get(key, []) if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise HTTPException(502, "Unexpected response from the model")
    return items


def _valid_question(q) -> bool:
    return (isinstance(q, dict) and isinstance(q.get("options"), list) and len(q["options"]) >= 2
            and isinstance(q.get("answer"), int) and 0 <= q["answer"] < len(q["options"]))


@router.post("/quiz")
def make_quiz(req: GenRequest, store: VectorStore = Depends(get_store)):
    prompt = QUIZ_PROMPT.format(n=req.n, topic=req.topic, context=_context(store, req))
    questions = [q for q in _generate(prompt, "questions") if _valid_question(q)]
    if not questions:
        raise HTTPException(502, "Model returned no usable questions, try again")
    return {"topic": req.topic, "questions": questions[: req.n]}


@router.post("/flashcards")
def make_flashcards(req: GenRequest, store: VectorStore = Depends(get_store)):
    prompt = CARDS_PROMPT.format(n=req.n, topic=req.topic, context=_context(store, req))
    cards = [c for c in _generate(prompt, "cards")
             if isinstance(c, dict) and c.get("front") and c.get("back")]
    return {"topic": req.topic, "cards": cards[: req.n]}


@router.post("/progress")
def save_result(r: QuizResult):
    if r.score > r.total:
        raise HTTPException(400, "score can't be more than total")
    progress.record(r.topic, r.score, r.total)
    return {"saved": True}


@router.get("/progress")
def get_progress():
    return progress.summary()
