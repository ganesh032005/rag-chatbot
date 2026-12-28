from conftest import COOKING_TEXT, ML_TEXT, ScriptedLLM

from ragbot.ingestion import Chunk
from ragbot.pipeline import NO_CONTEXT_ANSWER, RAGPipeline, cited_indices
from ragbot.retrieval import BM25Index, CrossEncoderReranker, HybridRetriever, RetrievalOptions, reciprocal_rank_fusion
from ragbot.store import ScoredChunk


def _chunk(i, text, doc="d"):
    return Chunk(id=str(i), text=text, metadata={"doc_id": doc})


def test_bm25_prefers_rare_exact_terms():
    idx = BM25Index([
        _chunk(0, "the model uses regularization"),
        _chunk(1, "Lasso regression uses L1 regularization"),
        _chunk(2, "the model the model the model"),
    ])
    hits = idx.search("What is Lasso?", 3)
    assert [h.chunk.id for h in hits] == ["1"]
    assert idx.search("the of and", 3) == []  # stopwords only


def test_bm25_doc_filter():
    idx = BM25Index([_chunk(0, "kmeans clustering", "a"), _chunk(1, "kmeans clustering", "b")])
    assert [h.chunk.id for h in idx.search("kmeans", 5, doc_ids=["b"])] == ["1"]


def test_rrf_rewards_agreement():
    a, b, c = (ScoredChunk(_chunk(i, t), 0) for i, t in enumerate("abc"))
    fused = reciprocal_rank_fusion([[a, b], [c, b]])
    # b is 2nd in both lists, which beats a and c (each 1st in one list, absent from the other)
    assert [s.chunk.id for s in fused] == ["1", "0", "2"]


def test_hybrid_finds_keyword_match_dense_might_miss(retriever):
    retriever.store.ingest("ml.txt", ML_TEXT.encode(), 120, 0)
    retriever.store.ingest("cooking.txt", COOKING_TEXT.encode(), 120, 0)
    hits = retriever.retrieve("Lasso", RetrievalOptions(top_k=2, fetch_k=10, hybrid=True))
    assert "Lasso" in hits[0].chunk.text


def test_bm25_cache_rebuilds_after_new_upload(retriever):
    retriever.store.ingest("ml.txt", ML_TEXT.encode(), 120, 0)
    opts = RetrievalOptions(top_k=1, fetch_k=5)
    retriever.retrieve("sourdough", opts)
    retriever.store.ingest("cooking.txt", COOKING_TEXT.encode(), 120, 0)
    assert "sourdough" in retriever.retrieve("sourdough starter", opts)[0].chunk.text


def test_reranker_reorders(retriever):
    retriever.store.ingest("a.txt", b"silver medal winner\n\nbronze medal\n\ngold gold gold medal", 25, 0)
    hits = retriever.retrieve("medal", RetrievalOptions(top_k=1, fetch_k=5, rerank=True))
    assert hits[0].chunk.text.startswith("gold")


def test_answer_includes_numbered_context_and_sources(retriever):
    retriever.store.ingest("ml.txt", ML_TEXT.encode(), 200, 20)
    llm = ScriptedLLM(responses=["Clustering groups similar points [1]."])
    ans = RAGPipeline(retriever, llm, RetrievalOptions(top_k=2)).answer("What is clustering?")

    assert ans.answer == "Clustering groups similar points [1]."
    assert len(llm.calls) == 1  # no history -> no condense call
    system_prompt = llm.calls[0][0].content
    assert "[1] (ml.txt)" in system_prompt and "Clustering is an unsupervised" in system_prompt
    assert ans.sources[0].source == "ml.txt"
    assert [s.index for s in ans.cited_sources] == [1]
    assert ans.to_dict()["cited"] == [1]


def test_follow_up_is_condensed_before_retrieval(retriever):
    retriever.store.ingest("ml.txt", ML_TEXT.encode(), 200, 20)
    retriever.store.ingest("cooking.txt", COOKING_TEXT.encode(), 200, 20)
    llm = ScriptedLLM(responses=["How long should sourdough dough proof?", "Overnight [1]."])
    history = [
        {"role": "user", "content": "How do I bake sourdough?"},
        {"role": "assistant", "content": "Use flour, water, salt and starter [1]."},
    ]
    ans = RAGPipeline(retriever, llm, RetrievalOptions(top_k=1)).answer("how long should it rest?", history)

    assert ans.standalone_question == "How long should sourdough dough proof?"
    assert ans.sources[0].source == "cooking.txt"
    # the answer prompt still sees the conversation so the reply reads naturally
    answer_prompt = [m.content for m in llm.calls[1]]
    assert "How do I bake sourdough?" in answer_prompt
    assert answer_prompt[-1] == "how long should it rest?"


def test_history_is_truncated(retriever):
    retriever.store.ingest("ml.txt", ML_TEXT.encode(), 200, 20)
    llm = ScriptedLLM(responses=["q", "a"])
    history = [{"role": "user", "content": f"m{i}"} for i in range(20)]
    RAGPipeline(retriever, llm, history_turns=4).answer("next?", history)
    contents = [m.content for m in llm.calls[1]]
    assert "m19" in contents and "m15" not in contents


def test_doc_scope_restricts_sources(retriever):
    ml = retriever.store.ingest("ml.txt", ML_TEXT.encode(), 200, 20).document
    retriever.store.ingest("cooking.txt", COOKING_TEXT.encode(), 200, 20)
    ans = RAGPipeline(retriever, ScriptedLLM(), RetrievalOptions(top_k=5)).answer("bread flour", doc_ids=[ml.doc_id])
    assert ans.sources and {s.source for s in ans.sources} == {"ml.txt"}


class FixedReranker(CrossEncoderReranker):
    """Gives every passage the same score, or fails if the score is None."""

    def __init__(self, score):
        super().__init__("fake")
        self.score, self.calls = score, 0

    def rerank(self, query, candidates, top_n):
        self.calls += 1
        if self.score is None:
            raise OSError("model not available")
        return [ScoredChunk(c.chunk, self.score) for c in candidates][:top_n]


def test_off_topic_question_gets_no_sources_and_skips_llm(store):
    store.ingest("ml.txt", ML_TEXT.encode(), 200, 20)
    llm = ScriptedLLM()
    for rerank in (False, True):
        pipeline = RAGPipeline(HybridRetriever(store, FixedReranker(-11.0)), llm, RetrievalOptions(rerank=rerank))
        ans = pipeline.answer("best hotels in Goa")
        assert ans.answer == NO_CONTEXT_ANSWER and ans.sources == []
    assert llm.calls == []


def test_doubtful_question_passes_when_reranker_approves(store):
    store.ingest("ml.txt", ML_TEXT.encode(), 200, 20)
    assert HybridRetriever(store, FixedReranker(-5.0)).retrieve("zebra quantum", RetrievalOptions())


def test_clear_match_skips_the_reranker(store):
    store.ingest("ml.txt", ML_TEXT.encode(), 200, 20)
    reranker = FixedReranker(-11.0)
    hits = HybridRetriever(store, reranker).retrieve(
        "clustering algorithm groups similar data points", RetrievalOptions())
    assert hits and reranker.calls == 0


def test_relevance_check_can_be_off_or_unavailable(store):
    store.ingest("ml.txt", ML_TEXT.encode(), 200, 20)
    off = RetrievalOptions(relevance_check=False)
    assert HybridRetriever(store, FixedReranker(-11.0)).retrieve("zebra quantum", off)
    assert HybridRetriever(store, FixedReranker(None)).retrieve("zebra quantum", RetrievalOptions())
    assert HybridRetriever(store).retrieve("zebra quantum", RetrievalOptions())


def test_empty_library_skips_llm(retriever):
    llm = ScriptedLLM()
    result = RAGPipeline(retriever, llm).stream("anything?")
    assert "".join(result.tokens) == NO_CONTEXT_ANSWER
    assert result.sources == [] and llm.calls == []


def test_stream_yields_answer(retriever):
    retriever.store.ingest("ml.txt", ML_TEXT.encode(), 200, 20)
    result = RAGPipeline(retriever, ScriptedLLM(responses=["K-means [1]."])).stream("clustering algorithm?")
    assert result.sources
    assert "".join(result.tokens) == "K-means [1]."


def test_other_citation_brackets_are_normalised(retriever):
    retriever.store.ingest("ml.txt", ML_TEXT.encode(), 200, 20)
    pipeline = RAGPipeline(retriever, ScriptedLLM(responses=["K-means 【1】."] * 2))
    assert pipeline.answer("clustering algorithm?").answer == "K-means [1]."
    assert "".join(pipeline.stream("clustering algorithm?").tokens) == "K-means [1]."


def test_cited_indices():
    assert cited_indices("a [1] b [2][3] c [12]", 12) == {1, 2, 3, 12}
    assert cited_indices("real [2], invented [9] and [0]", 5) == {2}
