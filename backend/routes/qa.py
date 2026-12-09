from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.config import TOP_K
from backend.services import llm
from backend.services.rag_service import VectorStore, get_store

router = APIRouter(prefix="/qa", tags=["qa"])

SYSTEM = (
    "You are a study assistant. Answer ONLY from the notes provided. "
    "Cite the sources you used like [1], [2]. If the notes don't contain the answer, "
    "say you couldn't find it in the notes instead of guessing."
)


class Question(BaseModel):
    question: str = Field(min_length=3)
    k: int = Field(TOP_K, ge=1, le=10)
    document: str | None = None


def format_context(hits: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] ({h['source']}, p.{h['page']})\n{h['text']}" for i, h in enumerate(hits, 1)
    )


@router.post("/ask")
def ask(q: Question, store: VectorStore = Depends(get_store)):
    hits = store.search(q.question, k=q.k, source=q.document)
    if not hits:
        raise HTTPException(404, "No notes uploaded yet - upload a PDF first")

    prompt = f"Notes:\n{format_context(hits)}\n\nQuestion: {q.question}"
    try:
        answer = llm.chat(prompt, system=SYSTEM)
    except llm.LLMError as e:
        raise HTTPException(503, str(e))

    sources = [{"id": i, "source": h["source"], "page": h["page"], "score": h["score"],
                "snippet": h["text"][:300]} for i, h in enumerate(hits, 1)]
    return {"answer": answer, "sources": sources}
