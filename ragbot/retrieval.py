"""Hybrid retrieval: dense vectors + BM25 keywords, fused, optionally reranked.

Dense embeddings are good at paraphrases ("ML model that groups data" ->
clustering) but weak on exact terms, acronyms and identifiers; BM25 is the
opposite. Reciprocal Rank Fusion combines both rankings without needing their
scores to be on the same scale. A cross-encoder can then rescore the shortlist
by reading query and passage together, which is slower but more precise.

Vector search always returns its nearest chunks, however far away they are, so a
relevance check decides whether the question is covered by the documents at all.
"""
from __future__ import annotations

import logging
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass

from .ingestion import Chunk
from .store import DocumentStore, ScoredChunk

_log = logging.getLogger(__name__)
_CHECK_N = 5  # passages the cross-encoder reads to judge a doubtful question

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from how in is it its of on or that the this to was "
    "what when where which who why with does do did can i you your me my we our".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    """Okapi BM25 over a fixed set of chunks."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._tfs = [Counter(tokenize(c.text)) for c in chunks]
        self._lens = [sum(tf.values()) for tf in self._tfs]
        self._avgdl = (sum(self._lens) / len(self._lens)) if chunks else 0.0
        df: Counter[str] = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        n = len(chunks)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[ScoredChunk]:
        terms = [t for t in set(tokenize(query)) if t in self._idf]
        if not terms:
            return []
        allowed = set(doc_ids) if doc_ids else None
        scored: list[ScoredChunk] = []
        for chunk, tf, dl in zip(self.chunks, self._tfs, self._lens):
            if allowed is not None and chunk.metadata.get("doc_id") not in allowed:
                continue
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * dl / (self._avgdl or 1))
            for t in terms:
                f = tf.get(t)
                if f:
                    score += self._idf[t] * f * (self.k1 + 1) / (f + norm)
            if score > 0:
                scored.append(ScoredChunk(chunk, score))
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:k]


def reciprocal_rank_fusion(rankings: list[list[ScoredChunk]], k: int = 60) -> list[ScoredChunk]:
    """Merge rankings: score(d) = sum over lists of 1 / (k + rank(d))."""
    fused: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, sc in enumerate(ranking, start=1):
            fused[sc.chunk.id] = fused.get(sc.chunk.id, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(sc.chunk.id, sc.chunk)
    order = sorted(fused, key=fused.get, reverse=True)
    return [ScoredChunk(by_id[cid], fused[cid]) for cid in order]


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        if not candidates:
            return []
        scores = self._load().predict([(query, c.chunk.text) for c in candidates])
        rescored = [ScoredChunk(c.chunk, float(s)) for c, s in zip(candidates, scores)]
        rescored.sort(key=lambda s: s.score, reverse=True)
        return rescored[:top_n]


@dataclass
class RetrievalOptions:
    top_k: int = 8
    fetch_k: int = 20
    hybrid: bool = True
    rerank: bool = False
    relevance_check: bool = True
    confident_similarity: float = 0.35
    min_rerank_score: float = -10.0


class HybridRetriever:
    def __init__(self, store: DocumentStore, reranker: CrossEncoderReranker | None = None):
        self.store = store
        self.reranker = reranker
        self._bm25: BM25Index | None = None
        self._bm25_version = None
        self._lock = threading.Lock()

    def _bm25_index(self) -> BM25Index:
        with self._lock:
            version = self.store.version
            if self._bm25 is None or self._bm25_version != version:
                self._bm25 = BM25Index(self.store.all_chunks())
                self._bm25_version = version
            return self._bm25

    def retrieve(
        self, query: str, opts: RetrievalOptions, doc_ids: list[str] | None = None
    ) -> list[ScoredChunk]:
        dense = self.store.vector_search(query, opts.fetch_k, doc_ids)
        if opts.hybrid:
            sparse = self._bm25_index().search(query, opts.fetch_k, doc_ids)
            candidates = reciprocal_rank_fusion([dense, sparse])
        else:
            candidates = dense
        best = None
        if opts.rerank and self.reranker is not None:
            candidates = self.reranker.rerank(query, candidates[: opts.fetch_k], opts.top_k)
            best = candidates[0].score if candidates else None
        if opts.relevance_check and not self._is_relevant(query, dense, candidates, best, opts):
            return []
        return candidates[: opts.top_k]

    def _is_relevant(
        self,
        query: str,
        dense: list[ScoredChunk],
        candidates: list[ScoredChunk],
        best: float | None,
        opts: RetrievalOptions,
    ) -> bool:
        """Whether the documents cover the question. ``best`` is the top rerank score, if known."""
        if not candidates:
            return False
        if dense and dense[0].score >= opts.confident_similarity:
            return True  # clear match: skip the slower cross-encoder
        if best is None:
            if self.reranker is None:
                return True
            try:
                best = self.reranker.rerank(query, candidates[:_CHECK_N], 1)[0].score
            except Exception:  # e.g. model not downloaded and no internet: answer rather than fail
                _log.warning("Relevance check skipped: could not run the reranker", exc_info=True)
                return True
        return best >= opts.min_rerank_score
