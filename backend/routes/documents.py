from fastapi import APIRouter, Depends, HTTPException, UploadFile

from backend.config import UPLOAD_DIR
from backend.services.pdf_loader import load_pdf
from backend.services.rag_service import VectorStore, get_store

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload")
async def upload(file: UploadFile, store: VectorStore = Depends(get_store)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    if any(d["name"] == file.filename for d in store.documents()):
        raise HTTPException(409, f"{file.filename} is already uploaded")

    path = UPLOAD_DIR / file.filename
    path.write_bytes(await file.read())
    try:
        chunks = load_pdf(path)
    except Exception as e:
        path.unlink(missing_ok=True)
        raise HTTPException(400, f"Could not read PDF: {e}")
    if not chunks:
        path.unlink(missing_ok=True)
        raise HTTPException(400, "No text found in the PDF (is it a scanned image?)")

    added = store.add(chunks)
    return {"name": file.filename, "chunks": added}


@router.get("")
def list_documents(store: VectorStore = Depends(get_store)):
    return store.documents()


@router.delete("/{name}")
def delete_document(name: str, store: VectorStore = Depends(get_store)):
    if not store.remove(name):
        raise HTTPException(404, "Document not found")
    (UPLOAD_DIR / name).unlink(missing_ok=True)
    return {"deleted": name}
