"""HTTP API and web interface. ``create_app`` takes fakes in tests; see ``api.py`` for running it."""
import json
import logging
import re
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field, StringConstraints, field_validator
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from ragbot import (
    SUPPORTED_EXTENSIONS,
    CrossEncoderReranker,
    RAGPipeline,
    SentenceTransformerEmbedder,
    Settings,
    get_settings,
    options_from,
)
from ragbot.ingestion import content_hash
from ragbot.llm import LLMConfigError, make_llm
from ragbot.pipeline import cited_indices
from ragbot.store import Embedder

from .auth import COOKIE, DUMMY_HASH, hash_password, hash_token, new_token, verify_password
from .db import Database, EmailTakenError
from .limits import RateLimiter
from .middleware import RequestMiddleware
from .workspaces import UploadProcessor, Workspaces

log = logging.getLogger("ragbot.api")
WEB_DIR = Path(__file__).resolve().parents[1] / "web"
MAX_FILES = 10
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


# -------------------------------------------------------------------- schemas
Password = Annotated[str, Field(min_length=8, max_length=128)]
Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class Login(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=128)

    @field_validator("email")
    @classmethod
    def _email(cls, v: str) -> str:
        v = v.strip().lower()
        if not _EMAIL.fullmatch(v):
            raise ValueError("Enter a valid email address")
        return v


class Signup(Login):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=60)]
    password: Password


class PasswordChange(BaseModel):
    current: str = Field(max_length=128)
    new: Password


class PasswordConfirm(BaseModel):
    password: str = Field(max_length=128)


class Rename(BaseModel):
    title: Title


class Feedback(BaseModel):
    value: Literal[-1, 0, 1]


class Chat(BaseModel):
    question: str = Field("", max_length=4000)
    conversation_id: str | None = Field(None, description="Omit to start a new conversation")
    doc_ids: list[str] | None = Field(None, max_length=50, description="Search only these documents")
    regenerate: bool = Field(False, description="Ask the conversation's last question again")


# -------------------------------------------------------------------- helpers
def _sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _make_title(question: str) -> str:
    text = " ".join(question.split())
    return text if len(text) <= 60 else text[:60].rsplit(" ", 1)[0] + "…"


def _llm_error_message(e: Exception) -> str:
    """What the user may see. Details go to the log, never to the browser."""
    status = getattr(e, "status_code", None)
    if status == 429:
        return "The AI service is busy right now. Wait a moment and try again."
    if status in (401, 403):
        return "The AI service rejected this app's API key. Ask the administrator to check it."
    return "Something went wrong while answering. Try again."


def _too_many(wait: int, what: str) -> HTTPException:
    return HTTPException(429, f"Too many {what}. Try again in {wait} seconds.", {"Retry-After": str(wait)})


# ------------------------------------------------------------------------ app
def create_app(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    reranker: CrossEncoderReranker | None = None,
    llm_factory: Callable[[], BaseChatModel] | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    chat_limit = RateLimiter(settings.chat_per_minute, 60)
    login_limit = RateLimiter(10, 300)
    signup_limit = RateLimiter(10, 3600)
    llm_lock = threading.Lock()
    llm: BaseChatModel | None = None

    def get_llm() -> BaseChatModel:
        nonlocal llm
        with llm_lock:
            if llm is None:
                llm = llm_factory() if llm_factory else make_llm(settings)
            return llm

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.db = db = Database(settings.database_path)
        db.fail_interrupted_documents()
        app.state.workspaces = Workspaces(
            settings,
            embedder or SentenceTransformerEmbedder(settings.embed_model),  # loaded once, shared by everyone
            reranker or CrossEncoderReranker(settings.rerank_model),
        )
        app.state.uploads = UploadProcessor(settings, db, app.state.workspaces, get_llm)
        yield
        app.state.uploads.close()

    app = FastAPI(title=f"{settings.app_name} API", version="3.0.0", lifespan=lifespan)
    app.add_middleware(RequestMiddleware, max_body=(settings.max_upload_mb * MAX_FILES + 1) * 1024 * 1024)

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        request_id = request.state.request_id
        log.error("unhandled error id=%s", request_id, exc_info=exc)
        return JSONResponse({"detail": f"Something went wrong. Reference: {request_id}"}, 500)

    # ------------------------------------------------------------- health
    @app.get("/health", tags=["health"])
    def health():
        """The process is running."""
        return {"status": "ok"}

    @app.get("/ready", tags=["health"])
    def ready():
        """The app can answer questions: database reachable and LLM configured."""
        try:
            app.state.db.ping()
            get_llm()
        except Exception as e:
            log.warning("not ready: %s", e)
            raise HTTPException(503, "Not ready") from e
        return {"status": "ready"}

    # --------------------------------------------------------------- auth
    api = APIRouter(prefix="/api")

    def token_of(request: Request) -> str:
        return hash_token(request.cookies.get(COOKIE, ""))

    def current_user(request: Request) -> dict:
        user = app.state.db.user_by_login(token_of(request), time.time())
        if user is None:
            raise HTTPException(401, "Sign in to continue")
        return user

    # FastAPI must see this name at runtime, so this file has no `from __future__ import annotations`.
    User = Annotated[dict, Depends(current_user)]

    def client_ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def start_login(request: Request, response: Response, user_id: str) -> None:
        token, max_age = new_token(), settings.session_days * 86400
        app.state.db.add_login(hash_token(token), user_id, time.time() + max_age, time.time())
        response.set_cookie(
            COOKIE, token, max_age=max_age, httponly=True, samesite="lax",
            secure=settings.cookie_secure or request.url.scheme == "https",
        )

    def check_password(user: dict, password: str) -> None:
        if wait := login_limit.hit(f"user:{user['id']}"):
            raise _too_many(wait, "attempts")
        if not verify_password(password, app.state.db.user_by_email(user["email"])["password_hash"]):
            raise HTTPException(403, "That password is incorrect")

    @api.get("/config", tags=["account"])
    def config():
        return {
            "app_name": settings.app_name, "allow_signup": settings.allow_signup,
            "max_upload_mb": settings.max_upload_mb, "max_files": MAX_FILES,
            "extensions": sorted(SUPPORTED_EXTENSIONS),
        }

    @api.post("/auth/signup", status_code=201, tags=["account"])
    def signup(body: Signup, request: Request, response: Response):
        if not settings.allow_signup:
            raise HTTPException(403, "Sign-up is turned off. Ask the administrator for an account.")
        if wait := signup_limit.hit(client_ip(request)):
            raise _too_many(wait, "sign-ups")
        try:
            user = app.state.db.create_user(body.email, body.name, hash_password(body.password))
        except EmailTakenError as e:
            raise HTTPException(409, "An account with this email already exists") from e
        start_login(request, response, user["id"])
        return user

    @api.post("/auth/login", tags=["account"])
    def login(body: Login, request: Request, response: Response):
        # Limited by address and by account, so neither one machine nor many can guess freely.
        for key in (f"ip:{client_ip(request)}", f"email:{body.email}"):
            if wait := login_limit.hit(key):
                raise _too_many(wait, "sign-in attempts")
        user = app.state.db.user_by_email(body.email)
        ok = verify_password(body.password, user["password_hash"] if user else DUMMY_HASH)
        if not user or not ok:
            raise HTTPException(401, "Email or password is incorrect")
        start_login(request, response, user["id"])
        return {k: user[k] for k in ("id", "email", "name")}

    @api.post("/auth/logout", status_code=204, tags=["account"])
    def logout(request: Request, response: Response):
        app.state.db.delete_login(token_of(request))
        response.delete_cookie(COOKIE)

    @api.get("/auth/me", tags=["account"])
    def me(user: User):
        return user

    @api.post("/auth/password", status_code=204, tags=["account"])
    def change_password(body: PasswordChange, request: Request, user: User):
        check_password(user, body.current)
        app.state.db.set_password(user["id"], hash_password(body.new), keep_token=token_of(request))

    @api.post("/auth/delete-account", status_code=204, tags=["account"])
    def delete_account(body: PasswordConfirm, response: Response, user: User):
        check_password(user, body.password)
        if any(d["status"] == "processing" for d in app.state.db.list_documents(user["id"])):
            raise HTTPException(409, "Wait until your documents have finished processing")
        app.state.workspaces.delete(user["id"])
        app.state.db.delete_user(user["id"])
        response.delete_cookie(COOKIE)

    # ---------------------------------------------------------- documents
    @api.get("/documents", tags=["documents"])
    def list_documents(user: User):
        return app.state.db.list_documents(user["id"])

    @api.post("/documents", status_code=202, tags=["documents"])
    def upload_documents(user: User, files: list[UploadFile] = File(...)):
        """Accepts files and returns at once. Poll ``GET /api/documents`` for their status."""
        if len(files) > MAX_FILES:
            raise HTTPException(413, f"Upload up to {MAX_FILES} files at a time")
        return {"results": [{"filename": f.filename, **accept(user["id"], f)} for f in files]}

    def accept(user_id: str, file: UploadFile) -> dict:
        def error(message: str) -> dict:
            return {"status": "error", "error": message}

        name = Path(file.filename or "").name[:200]
        if Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
            return error(f"This file type isn't supported. Use {', '.join(sorted(SUPPORTED_EXTENSIONS))}.")
        limit = settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        if len(data) > limit:
            return error(f"This file is larger than {settings.max_upload_mb} MB")
        if not data:
            return error("This file is empty")
        doc_id = content_hash(data)
        existing = app.state.db.get_document(user_id, doc_id)
        if existing is None and len(app.state.db.list_documents(user_id)) >= settings.max_documents:
            return error(f"Your library is full ({settings.max_documents} documents). Delete one first.")
        if not app.state.db.start_document(user_id, doc_id, name, len(data)):
            return {"status": "duplicate", "doc_id": doc_id}
        app.state.uploads.submit(user_id, doc_id, name, data)
        return {"status": "processing", "doc_id": doc_id}

    @api.delete("/documents/{doc_id}", status_code=204, tags=["documents"])
    def delete_document(doc_id: str, user: User):
        doc = app.state.db.get_document(user["id"], doc_id)
        if doc is None:
            raise HTTPException(404, "Document not found")
        if doc["status"] == "processing":
            raise HTTPException(409, "Wait until this document has finished processing")
        app.state.workspaces.get(user["id"]).store.delete_document(doc_id)
        app.state.db.delete_document(user["id"], doc_id)

    # ------------------------------------------------------ conversations
    def conversation(user: dict, conv_id: str) -> dict:
        conv = app.state.db.get_conversation(user["id"], conv_id)
        if conv is None:  # the same answer for "missing" and "someone else's"
            raise HTTPException(404, "Conversation not found")
        return conv

    @api.get("/conversations", tags=["chat"])
    def list_conversations(user: User):
        return app.state.db.list_conversations(user["id"])

    @api.get("/conversations/{conv_id}", tags=["chat"])
    def get_conversation(conv_id: str, user: User):
        return {**conversation(user, conv_id), "messages": app.state.db.list_messages(conv_id)}

    @api.patch("/conversations/{conv_id}", status_code=204, tags=["chat"])
    def rename_conversation(conv_id: str, body: Rename, user: User):
        if not app.state.db.rename_conversation(user["id"], conv_id, body.title):
            raise HTTPException(404, "Conversation not found")

    @api.delete("/conversations/{conv_id}", status_code=204, tags=["chat"])
    def delete_conversation(conv_id: str, user: User):
        if not app.state.db.delete_conversation(user["id"], conv_id):
            raise HTTPException(404, "Conversation not found")

    @api.post("/messages/{message_id}/feedback", status_code=204, tags=["chat"])
    def feedback(message_id: int, body: Feedback, user: User):
        if not app.state.db.set_feedback(user["id"], message_id, body.value):
            raise HTTPException(404, "Message not found")

    # --------------------------------------------------------------- chat
    @api.post("/chat", tags=["chat"])
    def chat(body: Chat, request: Request, user: User):
        """Server-Sent Events: ``start``, ``sources``, many ``token``, then ``done`` or ``error``."""
        db: Database = app.state.db
        if wait := chat_limit.hit(user["id"]):
            raise _too_many(wait, "questions")
        try:
            model = get_llm()
        except LLMConfigError as e:
            log.error("LLM not configured: %s", e)
            raise HTTPException(503, "The AI service isn't set up yet. Ask the administrator.") from e

        conv = conversation(user, body.conversation_id) if body.conversation_id else None
        if body.regenerate:
            question = db.take_last_question(conv["id"]) if conv else None
        else:
            question = body.question.strip()
        if not question:
            raise HTTPException(422, "Ask a question first")

        conv = conv or db.create_conversation(user["id"], _make_title(question))
        history = db.recent_messages(conv["id"], settings.history_turns)
        db.add_message(conv["id"], "user", question)
        pipeline = RAGPipeline(
            app.state.workspaces.get(user["id"]), model, options_from(settings), settings.history_turns
        )

        async def events() -> AsyncIterator[str]:
            started = time.perf_counter()
            parts: list[str] = []
            sources: list[dict] = []
            standalone = question
            saved = False

            def save(status: str) -> dict:
                nonlocal saved
                saved = True
                answer = "".join(parts)
                cited = sorted(cited_indices(answer, len(sources)))
                latency = int((time.perf_counter() - started) * 1000)
                message_id = db.add_message(
                    conv["id"], "assistant", answer, sources=sources, cited=cited,
                    standalone=standalone if standalone != question else None, status=status, latency_ms=latency,
                )
                return {"message_id": message_id, "cited": cited, "latency_ms": latency}

            try:
                yield _sse("start", {"conversation": conv, "question": question})
                # Blocking work (search, LLM) runs in threads so other users aren't held up.
                result = await run_in_threadpool(pipeline.stream, question, history, body.doc_ids)
                sources = [s.to_dict() for s in result.sources]
                standalone = result.standalone_question
                yield _sse("sources", {
                    "sources": sources, "standalone": standalone if standalone != question else None,
                })
                async for token in iterate_in_threadpool(result.tokens):
                    if token:
                        parts.append(token)
                        yield _sse("token", token)
                if not parts:
                    raise RuntimeError("the LLM returned an empty answer")
                yield _sse("done", save("complete"))
            except Exception as e:
                log.error("chat failed id=%s", request.state.request_id, exc_info=e)
                yield _sse("error", _llm_error_message(e))
            finally:
                # Also reached when the user presses Stop, which closes the connection:
                # keep what was written so far, as the user has already read it.
                if parts and not saved:
                    save("stopped")

        return StreamingResponse(events(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    app.include_router(api)

    @app.api_route("/api/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"], include_in_schema=False)
    def unknown_api(path: str):
        raise HTTPException(404, "Not found")

    if WEB_DIR.is_dir():
        app.mount("/", StaticFiles(directory=WEB_DIR, html=True))
    return app
