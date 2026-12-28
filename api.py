"""REST API for the RAG chatbot.

Run:  uvicorn api:app --reload      Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import json
import threading
import uuid
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

from ragbot import (
    HybridRetriever,
    RAGPipeline,
    Settings,
    UnsupportedFileError,
    build_retriever,
    get_settings,
    options_from,
)
from ragbot.llm import LLMConfigError, make_llm
from ragbot.pipeline import cited_indices

MAX_SESSIONS = 500
MAX_HISTORY = 40


# ---------------------------------------------------------------- schemas
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(None, description="Omit to start a new conversation")
    doc_ids: list[str] | None = Field(None, description="Restrict search to these documents")
    top_k: int | None = Field(None, ge=1, le=20)
    hybrid: bool | None = None
    rerank: bool | None = None


class LegacyQuestion(BaseModel):
    question: str


class SessionStore:
    """In-memory, size-bounded conversation histories (LRU)."""

    def __init__(self, max_sessions: int = MAX_SESSIONS):
        self._data: OrderedDict[str, list[dict]] = OrderedDict()
        self._max = max_sessions
        self._lock = threading.Lock()

    def get(self, sid: str) -> list[dict]:
        with self._lock:
            if sid in self._data:
                self._data.move_to_end(sid)
            return list(self._data.get(sid, []))

    def append(self, sid: str, question: str, answer: str) -> None:
        with self._lock:
            history = self._data.setdefault(sid, [])
            history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
            del history[:-MAX_HISTORY]
            self._data.move_to_end(sid)
            while len(self._data) > self._max:
                self._data.popitem(last=False)

    def delete(self, sid: str) -> bool:
        with self._lock:
            return self._data.pop(sid, None) is not None


def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# ---------------------------------------------------------------- app
def create_app(
    settings: Settings | None = None,
    retriever: HybridRetriever | None = None,
    llm_factory: Callable[[], BaseChatModel] | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    state: dict = {"retriever": retriever, "llm": None}
    sessions = SessionStore()
    llm_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["retriever"] is None:
            state["retriever"] = build_retriever(settings)  # loads the embedding model once
        yield

    app = FastAPI(title="RAG Chatbot API", version="2.0.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    def store():
        return state["retriever"].store

    def pipeline(req: ChatRequest | None = None) -> RAGPipeline:
        with llm_lock:
            if state["llm"] is None:
                try:
                    state["llm"] = llm_factory() if llm_factory else make_llm(settings)
                except LLMConfigError as e:
                    raise HTTPException(503, str(e)) from e
        overrides = {} if req is None else {"top_k": req.top_k, "hybrid": req.hybrid, "rerank": req.rerank}
        return RAGPipeline(
            state["retriever"], state["llm"], options_from(settings, **overrides), settings.history_turns
        )

    def ingest(file: UploadFile) -> dict:
        limit = settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, f"{file.filename} exceeds {settings.max_upload_mb} MB")
        try:
            result = store().ingest(file.filename or "upload", data, settings.chunk_size, settings.chunk_overlap)
        except UnsupportedFileError as e:
            raise HTTPException(415, str(e)) from e
        return {
            "status": "duplicate" if result.duplicate else "added",
            "document": result.document.to_dict(),
        }

    # ------------------------------------------------------------ health
    @app.get("/")
    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "documents": len(store().list_documents()),
            "chunks": store().count(),
            "llm": f"{settings.llm_provider}:{settings.llm_model}",
        }

    # ------------------------------------------------------------ documents
    @app.get("/documents")
    def list_documents():
        return [d.to_dict() for d in store().list_documents()]

    @app.post("/documents", status_code=201)
    def upload_documents(files: list[UploadFile] = File(...)):
        results = []
        for f in files:
            try:
                results.append({"filename": f.filename, **ingest(f)})
            except HTTPException as e:
                results.append({"filename": f.filename, "status": "error", "error": e.detail})
        return {"results": results}

    @app.delete("/documents/{doc_id}", status_code=204)
    def delete_document(doc_id: str):
        if not store().delete_document(doc_id):
            raise HTTPException(404, "Document not found")
        return Response(status_code=204)

    # ------------------------------------------------------------ chat
    @app.post("/chat")
    def chat(req: ChatRequest):
        sid = req.session_id or uuid.uuid4().hex
        answer = pipeline(req).answer(req.question, sessions.get(sid), req.doc_ids)
        sessions.append(sid, req.question, answer.answer)
        return {"session_id": sid, **answer.to_dict()}

    @app.post("/chat/stream")
    def chat_stream(req: ChatRequest):
        """Server-Sent Events: one `sources` event, many `token` events, then `done`."""
        sid = req.session_id or uuid.uuid4().hex
        result = pipeline(req).stream(req.question, sessions.get(sid), req.doc_ids)

        def events() -> Iterator[str]:
            yield _sse("sources", {
                "session_id": sid,
                "standalone_question": result.standalone_question,
                "sources": [s.to_dict() for s in result.sources],
            })
            parts: list[str] = []
            try:
                for token in result.tokens:
                    parts.append(token)
                    yield _sse("token", token)
            except Exception as e:  # surface LLM errors to the client instead of a dropped stream
                yield _sse("error", str(e))
                return
            answer = "".join(parts)
            sessions.append(sid, req.question, answer)
            yield _sse("done", {"session_id": sid, "cited": sorted(cited_indices(answer, len(result.sources)))})

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str):
        return {"session_id": session_id, "messages": sessions.get(session_id)}

    @app.delete("/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str):
        if not sessions.delete(session_id):
            raise HTTPException(404, "Session not found")
        return Response(status_code=204)

    # ------------------------------------------------------------ v1 compatibility
    @app.post("/upload", deprecated=True)
    def legacy_upload(file: UploadFile = File(...)):
        res = ingest(file)
        return {**res, "status": "PDF processed", "filename": file.filename}

    @app.post("/ask", deprecated=True)
    def legacy_ask(q: LegacyQuestion):
        answer = pipeline().answer(q.question)
        return {"question": q.question, "answer": answer.answer, "sources": [s.to_dict() for s in answer.sources]}

    return app


app = create_app()
