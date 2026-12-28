"""Persistent document library on top of ChromaDB.

Each uploaded file becomes a *document* (id = hash of its bytes) made of many
*chunks* (id = ``<doc_id>:<n>``). Using deterministic ids means re-uploading
the same file is a no-op instead of silently duplicating every chunk.
"""
from __future__ import annotations

import copy
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings

from .ingestion import Chunk, chunk_document, parse_file

_BATCH = 256


class Embedder(Protocol):
    max_tokens: int | None  # longest text the model reads in full; None = no limit

    def count_tokens(self, text: str) -> int: ...
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Local embeddings via sentence-transformers (no API key needed)."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        # A private copy: tokenizers are not safe to share between a thread that
        # counts (no truncation) and one that embeds a query (truncation on).
        self._tokenizer = copy.deepcopy(self.model.tokenizer)
        limit = self.model.max_seq_length
        special = self._tokenizer.num_special_tokens_to_add()  # e.g. [CLS] and [SEP]
        self.max_tokens = limit - special if limit else None

    def count_tokens(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False, truncation=False, verbose=False))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True, batch_size=32).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(text, normalize_embeddings=True).tolist()


@dataclass
class DocumentInfo:
    doc_id: str
    filename: str
    num_pages: int
    num_chunks: int
    added_at: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class IngestResult:
    document: DocumentInfo
    duplicate: bool


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


def doc_filter(doc_ids: list[str] | None) -> dict | None:
    if not doc_ids:
        return None
    if len(doc_ids) == 1:
        return {"doc_id": doc_ids[0]}
    return {"doc_id": {"$in": list(doc_ids)}}


# Write the search index to disk on every change. By default Chroma waits for 1,000 chunks, but it
# also drops indexes from memory when many collections are open. A small library dropped before it
# was saved can never be searched again ("Error creating hnsw segment reader: Nothing found on
# disk", seen in 1.5.9 with 40 collections). 2 is the smallest value Chroma accepts, so
# vector_search() handles a single chunk itself. tests/test_ingestion_store.py covers this.
_INDEX = {"hnsw:space": "cosine", "hnsw:batch_size": 2, "hnsw:sync_threshold": 2}


def open_client(persist_dir: Path | str) -> ClientAPI:
    return chromadb.PersistentClient(path=str(persist_dir), settings=ChromaSettings(anonymized_telemetry=False))


class DocumentStore:
    def __init__(
        self, persist_dir: Path | str, collection_name: str, embedder: Embedder, client: ClientAPI | None = None
    ):
        """Pass ``client`` to open several stores in the same folder."""
        self.embedder = embedder
        self._client = client or open_client(persist_dir)
        self._col = self._client.get_or_create_collection(
            collection_name, metadata=_INDEX, embedding_function=None
        )
        self._lock = threading.Lock()
        self._version = 0  # bumped on every write; lets caches (BM25) know to rebuild

    # ------------------------------------------------------------------ state
    @property
    def version(self) -> tuple[int, int]:
        # count() covers writes made by another process sharing the same directory
        return self._version, self._col.count()

    def count(self) -> int:
        return self._col.count()

    def has_document(self, doc_id: str) -> bool:
        return bool(self._col.get(where={"doc_id": doc_id}, limit=1)["ids"])

    def get_document(self, doc_id: str) -> DocumentInfo | None:
        return next((d for d in self.list_documents() if d.doc_id == doc_id), None)

    def list_documents(self) -> list[DocumentInfo]:
        metas = self._col.get(include=["metadatas"])["metadatas"] or []
        docs: dict[str, DocumentInfo] = {}
        for m in metas:
            info = docs.get(m["doc_id"])
            if info is None:
                docs[m["doc_id"]] = DocumentInfo(
                    doc_id=m["doc_id"],
                    filename=m["source"],
                    num_pages=m.get("num_pages", 0),
                    num_chunks=1,
                    added_at=m.get("added_at", ""),
                )
            else:
                info.num_chunks += 1
        return sorted(docs.values(), key=lambda d: d.added_at, reverse=True)

    # ----------------------------------------------------------------- writes
    def ingest(self, filename: str, data: bytes, chunk_size: int = 1000, chunk_overlap: int = 200) -> IngestResult:
        """Parse, chunk, embed and store a file. Idempotent per file contents.

        All or nothing: a failure part-way removes the chunks already written. If the
        process was killed before it could, the next upload sees fewer chunks than
        ``total_chunks`` and starts again instead of reporting a duplicate.
        """
        doc = parse_file(filename, data)
        with self._lock:
            stored = self._col.get(where={"doc_id": doc.doc_id}, include=["metadatas"])["metadatas"]
            if stored:
                if len(stored) >= stored[0].get("total_chunks", 0):
                    return IngestResult(document=self.get_document(doc.doc_id), duplicate=True)
                self._delete_chunks(doc.doc_id)

            chunks = chunk_document(
                doc, chunk_size, chunk_overlap, self.embedder.max_tokens, self.embedder.count_tokens
            )
            added_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for c in chunks:
                c.metadata.update(num_pages=doc.num_pages, added_at=added_at, total_chunks=len(chunks))

            try:
                for start in range(0, len(chunks), _BATCH):
                    batch = chunks[start : start + _BATCH]
                    texts = [c.text for c in batch]
                    self._col.add(
                        ids=[c.id for c in batch],
                        documents=texts,
                        metadatas=[c.metadata for c in batch],
                        embeddings=self.embedder.embed_documents(texts),
                    )
            except BaseException:  # including Ctrl+C in the CLI
                self._delete_chunks(doc.doc_id)
                raise
            self._version += 1
        info = DocumentInfo(doc.doc_id, doc.filename, doc.num_pages, len(chunks), added_at)
        return IngestResult(document=info, duplicate=False)

    def delete_document(self, doc_id: str) -> bool:
        with self._lock:
            if not self.has_document(doc_id):
                return False
            self._delete_chunks(doc_id)
            return True

    def _delete_chunks(self, doc_id: str) -> None:
        self._col.delete(where={"doc_id": doc_id})
        self._version += 1

    def drop(self) -> None:
        """Delete the whole collection. The store can't be used afterwards."""
        with self._lock:
            self._client.delete_collection(self._col.name)

    def clear(self) -> None:
        with self._lock:
            ids = self._col.get()["ids"]
            for start in range(0, len(ids), 5000):
                self._col.delete(ids=ids[start : start + 5000])
            self._version += 1

    # ------------------------------------------------------------------ reads
    def all_chunks(self) -> list[Chunk]:
        return self._chunks(None)

    def document_chunks(self, doc_id: str) -> list[Chunk]:
        """One document's chunks, in reading order."""
        return sorted(self._chunks({"doc_id": doc_id}), key=lambda c: c.metadata["chunk"])

    def _chunks(self, where: dict | None) -> list[Chunk]:
        res = self._col.get(where=where, include=["documents", "metadatas"])
        return [
            Chunk(id=i, text=t, metadata=m)
            for i, t, m in zip(res["ids"], res["documents"], res["metadatas"])
        ]

    def vector_search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[ScoredChunk]:
        n = self.count()
        if n == 0:
            return []
        vector = self.embedder.embed_query(query)
        if n == 1:  # too small for a saved index (see _INDEX), and it needs none
            chunks = self._chunks(doc_filter(doc_ids))
            return [
                ScoredChunk(c, score=sum(a * b for a, b in zip(vector, self.embedder.embed_documents([c.text])[0])))
                for c in chunks
            ]
        res = self._col.query(
            query_embeddings=[vector],
            n_results=min(k, n),
            where=doc_filter(doc_ids),
            include=["documents", "metadatas", "distances"],
        )
        return [
            ScoredChunk(Chunk(id=i, text=t, metadata=m), score=1.0 - d)  # cosine similarity
            for i, t, m, d in zip(
                res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
            )
        ]
