"""Turn uploaded files into page-aware, de-duplicatable chunks."""
from __future__ import annotations

import hashlib
import io
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


class UnsupportedFileError(ValueError):
    pass


@dataclass
class Page:
    text: str
    page: int | None  # 1-based page number, None for formats without pages


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class ParsedDocument:
    doc_id: str
    filename: str
    pages: list[Page]

    @property
    def num_pages(self) -> int:
        return len(self.pages)


def content_hash(data: bytes) -> str:
    """Stable id for a file's contents, so re-uploads are detected as duplicates."""
    return hashlib.sha256(data).hexdigest()[:16]


def _read_pdf(data: bytes) -> list[Page]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return [Page(text=p.extract_text() or "", page=i + 1) for i, p in enumerate(reader.pages)]


def _read_docx(data: bytes) -> list[Page]:
    try:
        import docx  # python-docx
    except ImportError as e:  # pragma: no cover - depends on env
        raise UnsupportedFileError("Install python-docx to read .docx files") from e
    document = docx.Document(io.BytesIO(data))
    text = "\n\n".join(p.text for p in document.paragraphs if p.text.strip())
    return [Page(text=text, page=None)]


def _read_text(data: bytes) -> list[Page]:
    return [Page(text=data.decode("utf-8", errors="replace"), page=None)]


_READERS = {".pdf": _read_pdf, ".docx": _read_docx, ".txt": _read_text, ".md": _read_text}


def parse_file(filename: str, data: bytes) -> ParsedDocument:
    ext = Path(filename).suffix.lower()
    if ext not in _READERS:
        raise UnsupportedFileError(
            f"Unsupported file type '{ext or filename}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    try:
        pages = _READERS[ext](data)
    except UnsupportedFileError:
        raise
    except Exception as e:  # pypdf and python-docx raise many unrelated types on bad input
        raise UnsupportedFileError(
            f"Could not read '{filename}': the file is damaged or password-protected"
        ) from e
    if not any(p.text.strip() for p in pages):
        raise UnsupportedFileError(
            f"No extractable text in '{filename}' (scanned PDFs need OCR first)"
        )
    return ParsedDocument(doc_id=content_hash(data), filename=Path(filename).name, pages=pages)


def chunk_document(
    doc: ParsedDocument,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    max_tokens: int | None = None,
    count_tokens: Callable[[str], int] | None = None,
) -> list[Chunk]:
    """Split into chunks of at most ``chunk_size`` characters and ``max_tokens`` tokens.

    Embedding models silently ignore text past their token limit, so without the
    second limit the end of a dense chunk could never be found by vector search.
    """

    def length(text: str) -> int:
        if not max_tokens or count_tokens is None:
            return len(text)
        # Scale tokens to characters, so whichever limit is closer decides the split.
        return max(len(text), math.ceil(count_tokens(text) * chunk_size / max_tokens))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=length,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for page in doc.pages:
        for piece in splitter.split_text(page.text):
            if not piece.strip():
                continue
            meta = {"doc_id": doc.doc_id, "source": doc.filename, "chunk": len(chunks)}
            if page.page is not None:
                meta["page"] = page.page  # Chroma metadata can't hold None
            chunks.append(Chunk(id=f"{doc.doc_id}:{len(chunks)}", text=piece, metadata=meta))
    return chunks
