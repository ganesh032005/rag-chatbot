"""Central configuration, read from environment variables / .env.

Every field can be overridden with an env var of the same name in upper case,
e.g. ``LLM_MODEL=llama-3.3-70b-versatile`` or ``RERANK=true``.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- storage -----------------------------------------------------------
    chroma_dir: Path = Path("chroma_db")
    collection_name: str = "documents"
    max_upload_mb: int = 25

    # --- ingestion ---------------------------------------------------------
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # --- retrieval ---------------------------------------------------------
    top_k: int = Field(8, ge=1, le=20, description="Chunks passed to the LLM")
    fetch_k: int = Field(20, ge=1, le=100, description="Candidates per retriever before fusion")
    hybrid: bool = True  # BM25 + vector search fused with reciprocal rank fusion
    rerank: bool = False  # reorder the shortlist with the cross-encoder below (~90MB download)
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Off-topic questions get "couldn't find anything" instead of unrelated passages.
    # Clear matches pass on cosine similarity; doubtful ones are judged by rerank_model.
    # The two cut-offs were measured for the default models: re-tune them if you change those.
    relevance_check: bool = True
    confident_similarity: float = 0.35
    min_rerank_score: float = -10.0

    # --- generation --------------------------------------------------------
    llm_provider: Literal["groq", "ollama"] = "groq"
    llm_model: str = "openai/gpt-oss-20b"
    temperature: float = Field(0.1, ge=0.0, le=1.0)
    groq_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    history_turns: int = Field(6, ge=0, description="Past messages used to rewrite follow-ups")

    # --- web app (server/) -------------------------------------------------
    app_name: str = "Ask Docs"
    database_path: Path = Path("chroma_db/app.db")  # accounts, chats and document list
    allow_signup: bool = True
    session_days: int = Field(7, ge=1)
    cookie_secure: bool = False  # always on for https requests; force it if a proxy hides https
    chat_per_minute: int = Field(20, ge=1, description="Questions per user per minute")
    max_documents: int = Field(50, ge=1, description="Documents per user")
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()


# Shown in the Streamlit model picker; any Groq model id also works via LLM_MODEL.
# (Groq retires models often; `llama-3.1-8b-instant` used by v1 of this app is gone.)
GROQ_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b"]
