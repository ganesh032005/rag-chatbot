"""One private document library per user, and background processing of uploads."""
from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from langchain_core.language_models import BaseChatModel

from ragbot import CrossEncoderReranker, DocumentStore, HybridRetriever, Settings, UnsupportedFileError, options_from
from ragbot.describe import describe_document
from ragbot.store import Embedder, open_client

from .db import Database

log = logging.getLogger("ragbot.uploads")


class Workspaces:
    """Gives each user their own Chroma collection.

    Separate collections, instead of one collection with a user filter, mean a forgotten
    filter can't leak documents. The embedding and reranking models are shared.
    """

    def __init__(self, settings: Settings, embedder: Embedder, reranker: CrossEncoderReranker, max_open: int = 200):
        self._settings, self._embedder, self._reranker = settings, embedder, reranker
        self._client = open_client(settings.chroma_dir)
        self._open: OrderedDict[str, HybridRetriever] = OrderedDict()
        self._max_open = max_open
        self._lock = threading.Lock()

    def get(self, user_id: str) -> HybridRetriever:
        with self._lock:
            retriever = self._open.get(user_id)
            if retriever is None:
                store = DocumentStore(self._settings.chroma_dir, f"user_{user_id}", self._embedder, self._client)
                retriever = self._open[user_id] = HybridRetriever(store, self._reranker)
                if len(self._open) > self._max_open:
                    self._open.popitem(last=False)  # closes the least recently used; data stays on disk
            self._open.move_to_end(user_id)
            return retriever

    def delete(self, user_id: str) -> None:
        self.get(user_id).store.drop()
        with self._lock:
            self._open.pop(user_id, None)


class UploadProcessor:
    """Reads uploads one at a time in the background, so the upload request returns at once."""

    def __init__(self, settings: Settings, db: Database, workspaces: Workspaces, get_llm: Callable[[], BaseChatModel]):
        self._settings, self._db, self._workspaces, self._get_llm = settings, db, workspaces, get_llm
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="upload")

    def submit(self, user_id: str, doc_id: str, filename: str, data: bytes) -> None:
        self._pool.submit(self._process, user_id, doc_id, filename, data)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _process(self, user_id: str, doc_id: str, filename: str, data: bytes) -> None:
        s = self._settings
        try:
            retriever = self._workspaces.get(user_id)
            info = retriever.store.ingest(filename, data, s.chunk_size, s.chunk_overlap).document
            summary, questions = self._describe(retriever, doc_id)
            self._db.finish_document(user_id, doc_id, info.num_pages, info.num_chunks, summary, questions)
            log.info("indexed doc=%s pages=%d chunks=%d", doc_id, info.num_pages, info.num_chunks)
        except UnsupportedFileError as e:
            self._db.fail_document(user_id, doc_id, str(e))
        except Exception:
            log.exception("indexing failed doc=%s", doc_id)
            self._db.fail_document(user_id, doc_id, "Something went wrong while reading this file. Try again.")

    def _describe(self, retriever: HybridRetriever, doc_id: str) -> tuple[str | None, list[str]]:
        """A summary and example questions are nice to have: never fail an upload because of them."""
        try:
            summary, questions = describe_document(self._get_llm(), retriever.store.document_chunks(doc_id))
            opts = options_from(self._settings)
            return summary, [q for q in questions if retriever.retrieve(q, opts, [doc_id])]
        except Exception as e:
            log.warning("no summary for doc=%s: %s", doc_id, type(e).__name__)
            return None, []
