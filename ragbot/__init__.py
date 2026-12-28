"""ragbot: conversational, multi-document RAG with hybrid retrieval and citations."""
from __future__ import annotations

from .config import Settings, get_settings
from .ingestion import SUPPORTED_EXTENSIONS, UnsupportedFileError
from .pipeline import Answer, RAGPipeline, Source, StreamingAnswer
from .retrieval import CrossEncoderReranker, HybridRetriever, RetrievalOptions
from .store import DocumentInfo, DocumentStore, SentenceTransformerEmbedder

__all__ = [
    "Answer", "CrossEncoderReranker", "DocumentInfo", "DocumentStore", "HybridRetriever",
    "RAGPipeline", "RetrievalOptions", "SUPPORTED_EXTENSIONS", "SentenceTransformerEmbedder",
    "Settings", "Source", "StreamingAnswer", "UnsupportedFileError", "build_retriever",
    "get_settings", "options_from",
]


def options_from(settings: Settings, **overrides) -> RetrievalOptions:
    opts = RetrievalOptions(
        top_k=settings.top_k, fetch_k=settings.fetch_k, hybrid=settings.hybrid, rerank=settings.rerank,
        relevance_check=settings.relevance_check, confident_similarity=settings.confident_similarity,
        min_rerank_score=settings.min_rerank_score,
    )
    for k, v in overrides.items():
        if v is not None:
            setattr(opts, k, v)
    return opts


def build_retriever(settings: Settings) -> HybridRetriever:
    """Wire the default embedder + Chroma store + (lazy) reranker from settings."""
    store = DocumentStore(
        settings.chroma_dir, settings.collection_name, SentenceTransformerEmbedder(settings.embed_model)
    )
    return HybridRetriever(store, CrossEncoderReranker(settings.rerank_model))
