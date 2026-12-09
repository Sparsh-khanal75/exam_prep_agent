"""Read a PDF and split it into overlapping chunks, keeping the page number."""
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from backend.config import CHUNK_OVERLAP, CHUNK_SIZE


@dataclass
class Chunk:
    text: str
    source: str
    page: int


_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def load_pdf(path: Path) -> list[Chunk]:
    reader = PdfReader(str(path))
    chunks = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue  # scanned / image-only page
        for piece in _splitter.split_text(text):
            chunks.append(Chunk(text=piece, source=path.name, page=page_no))
    return chunks
