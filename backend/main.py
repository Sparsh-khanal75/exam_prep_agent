from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.routes import documents, qa, study
from backend.services import llm, progress
from backend.services.rag_service import get_store

@asynccontextmanager
async def lifespan(app):
    progress.init()
    yield


app = FastAPI(title="Exam Prep Agent", lifespan=lifespan)
app.include_router(documents.router)
app.include_router(qa.router)
app.include_router(study.router)


@app.get("/")
def read_root():
    return {"message": "Backend is running"}


@app.get("/health")
def health():
    return {
        "backend": True,
        "ollama": llm.is_up(),
        "documents": len(get_store().documents()),
    }
