# Exam Prep Agent

An AI study companion that answers questions from your own notes, generates quizzes and flashcards, and tracks your progress. It's a **retrieval-augmented generation (RAG)** app that runs fully locally: a **FastAPI** backend, a **Streamlit** frontend, **FAISS** for vector search, and **Ollama** for a local LLM, so your notes never leave your machine.

## Architecture

![Architecture diagram](architechture/diagram-export-9-7-2025-10_22_40-AM.png)

```
Streamlit UI  ──REST──►  FastAPI backend
                          ├─ services/pdf_loader.py   PyPDF → LangChain text splitter (chunks keep their page number)
                          ├─ services/rag_service.py  Hugging Face embeddings (all-MiniLM-L6-v2) → FAISS index, saved to disk
                          ├─ services/llm.py          Ollama client (Llama 3)
                          ├─ services/progress.py     quiz results in SQLite
                          ├─ routes/documents.py      upload / list / delete PDFs
                          ├─ routes/qa.py             question + retrieved chunks → answer with [1] [2] citations
                          └─ routes/study.py          quiz + flashcard generation, progress
```

## Features

- **Upload PDFs** - text is chunked, embedded and added to a FAISS index. The index is saved, so notes survive a restart.
- **Ask questions** - the top matching chunks are sent to the LLM, which answers only from your notes and cites sources by file and page. If it isn't in the notes it says so instead of making something up.
- **Quizzes** - multiple-choice questions on a topic, with explanations. Malformed questions from the model are filtered out.
- **Flashcards** - flip through cards generated for a topic.
- **Progress** - every quiz score is stored; accuracy per topic is shown, and topics under 60% are flagged for revision.
- You can search across all notes or limit everything to one document.

## Roadmap

- [x] **Phase 1:** FastAPI backend and Streamlit frontend with a connectivity check
- [x] **Phase 2:** PDF upload, chunking, embeddings and a FAISS index
- [x] **Phase 3:** question answering grounded in your notes, with source citations, via Ollama
- [x] **Phase 4:** quiz and flashcard generation, plus progress tracking

## Setup

You need [Ollama](https://ollama.com) installed.

```bash
ollama pull llama3
pip install -r requirements.txt

ollama serve                                      # terminal 1 (skip if it's already running)
uvicorn backend.main:app --reload --port 8000     # terminal 2
streamlit run frontend/app.py                     # terminal 3
```

The embedding model downloads automatically on the first upload.

Settings can be changed with environment variables: `OLLAMA_MODEL` (default `llama3`), `OLLAMA_URL`, `EMBED_MODEL`, `EXAM_PREP_DATA` (where the index and progress DB are stored, default `data/`), and `API_URL` for the frontend.

## API

| Method | Endpoint | |
|---|---|---|
| GET | `/health` | backend / Ollama status, number of documents |
| POST | `/documents/upload` | upload a PDF (multipart `file`) |
| GET | `/documents` | list uploaded documents |
| DELETE | `/documents/{name}` | remove a document from the index |
| POST | `/qa/ask` | `{"question", "k", "document"}` → answer + sources |
| POST | `/quiz` | `{"topic", "n", "document"}` → MCQs |
| POST | `/flashcards` | `{"topic", "n", "document"}` → cards |
| POST | `/progress` | `{"topic", "score", "total"}` |
| GET | `/progress` | per-topic accuracy, history, weak topics |

Interactive docs at `http://localhost:8000/docs`.

## Tests

```bash
pytest
```

The tests swap the embedding model and Ollama for fakes, so they run offline in about a second. They cover upload, retrieval ranking, Q&A, quiz validation, flashcards, progress and deletion, using a sample OS notes PDF in `tests/fixtures/`.

## Project structure

```
backend/main.py                   FastAPI app
backend/config.py                 paths + settings
backend/routes/                   documents, qa, study (quiz/flashcards/progress)
backend/services/                 pdf_loader, rag_service, llm, progress
frontend/app.py                   Streamlit UI
tests/                            API tests + sample PDF
architechture/                    architecture diagrams
```

## Author

**Sparsh Khanal** · [GitHub](https://github.com/Sparsh-khanal75) · [LinkedIn](https://www.linkedin.com/in/Sparsh-khanal75)
