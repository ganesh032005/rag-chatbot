import io

import pytest
from conftest import COOKING_TEXT, ML_TEXT, HashEmbedder, make_pdf

from ragbot.ingestion import UnsupportedFileError, chunk_document, parse_file
from ragbot.store import DocumentStore, open_client


def test_pdf_pages_are_numbered():
    doc = parse_file("notes.pdf", make_pdf(["First page about clustering", "Second page about regression"]))
    assert doc.num_pages == 2
    chunks = chunk_document(doc)
    assert [c.metadata["page"] for c in chunks] == [1, 2]
    assert "regression" in chunks[1].text
    assert chunks[0].id == f"{doc.doc_id}:0"


def test_docx_and_markdown_supported():
    import docx

    d = docx.Document()
    d.add_paragraph("Gradient descent minimises a loss function.")
    buf = io.BytesIO()
    d.save(buf)
    assert "Gradient descent" in parse_file("a.docx", buf.getvalue()).pages[0].text
    assert parse_file("readme.MD", b"# Title\nbody").pages[0].page is None


@pytest.mark.parametrize("name,data", [("x.exe", b"MZ"), ("empty.txt", b"   \n")])
def test_rejects_unsupported_or_empty(name, data):
    with pytest.raises(UnsupportedFileError):
        parse_file(name, data)


def test_chunking_respects_size_and_overlap():
    doc = parse_file("long.txt", (" ".join(f"word{i}" for i in range(2000))).encode())
    chunks = chunk_document(doc, chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 5
    assert all(len(c.text) <= 300 for c in chunks)
    tail = chunks[0].text.split()[-1]
    assert tail in chunks[1].text  # overlap carries context across chunk boundaries


def test_chunks_fit_the_embedding_models_token_limit():
    words = [f"w{i}" for i in range(500)]
    doc = parse_file("dense.txt", " ".join(words).encode())
    chunks = chunk_document(doc, 1000, 200, max_tokens=40, count_tokens=lambda t: len(t.split()))
    assert all(len(c.text.split()) <= 40 for c in chunks)
    assert {w for c in chunks for w in c.text.split()} == set(words)  # nothing lost


def test_store_passes_the_embedder_limit_to_the_chunker(tmp_path):
    embedder = HashEmbedder()
    embedder.max_tokens = 10
    store = DocumentStore(tmp_path / "db", "test", embedder)
    store.ingest("ml.txt", ML_TEXT.encode())
    assert all(embedder.count_tokens(c.text) <= 10 for c in store.all_chunks())


@pytest.mark.parametrize("name", ["broken.pdf", "broken.docx"])
def test_damaged_files_are_rejected_cleanly(name):
    with pytest.raises(UnsupportedFileError, match="damaged"):
        parse_file(name, b"this is not a real document")


def test_filename_path_components_are_stripped():
    assert parse_file("../../etc/evil.txt", b"hello").filename == "evil.txt"


def test_ingest_is_idempotent(store):
    first = store.ingest("ml.txt", ML_TEXT.encode(), chunk_size=200, chunk_overlap=20)
    n = store.count()
    second = store.ingest("renamed-copy.txt", ML_TEXT.encode(), chunk_size=200, chunk_overlap=20)
    assert not first.duplicate and second.duplicate
    assert second.document.doc_id == first.document.doc_id
    assert store.count() == n  # the old version of this app duplicated every chunk here


class FailsOnSecondBatch(HashEmbedder):
    calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("out of memory")
        return super().embed_documents(texts)


def test_failed_ingest_leaves_nothing_behind_and_can_be_retried(tmp_path):
    store = DocumentStore(tmp_path / "db", "test", FailsOnSecondBatch())
    data = " ".join(f"word{i}" for i in range(3000)).encode()  # more than one batch of chunks
    with pytest.raises(RuntimeError):
        store.ingest("big.txt", data, 60, 0)
    assert store.count() == 0

    retry = store.ingest("big.txt", data, 60, 0)
    assert not retry.duplicate and store.count() == retry.document.num_chunks > 256


def test_half_saved_document_is_repaired_on_next_upload(store):
    first = store.ingest("ml.txt", ML_TEXT.encode(), 100, 0).document
    store._col.delete(ids=[f"{first.doc_id}:1"])  # as if the process was killed while saving
    again = store.ingest("ml.txt", ML_TEXT.encode(), 100, 0)
    assert not again.duplicate and store.count() == first.num_chunks


def test_documents_saved_by_older_versions_still_count_as_duplicates(store):
    doc = parse_file("ml.txt", ML_TEXT.encode())
    store._col.add(ids=[f"{doc.doc_id}:0"], documents=["old"], embeddings=[store.embedder.embed_query("old")],
                   metadatas=[{"doc_id": doc.doc_id, "source": "ml.txt", "num_pages": 1, "added_at": ""}])
    assert store.ingest("ml.txt", ML_TEXT.encode()).duplicate


def test_list_and_delete_documents(store):
    a = store.ingest("ml.txt", ML_TEXT.encode(), 200, 20).document
    b = store.ingest("cooking.txt", COOKING_TEXT.encode(), 200, 20).document
    docs = {d.doc_id: d for d in store.list_documents()}
    assert set(docs) == {a.doc_id, b.doc_id}
    assert docs[a.doc_id].num_chunks == a.num_chunks
    assert docs[a.doc_id].filename == "ml.txt"

    assert store.delete_document(a.doc_id)
    assert not store.delete_document(a.doc_id)
    assert [d.doc_id for d in store.list_documents()] == [b.doc_id]


def test_vector_search_filters_by_document(store):
    ml = store.ingest("ml.txt", ML_TEXT.encode(), 200, 20).document
    cook = store.ingest("cooking.txt", COOKING_TEXT.encode(), 200, 20).document
    hits = store.vector_search("clustering groups data", 3)
    assert hits[0].chunk.metadata["doc_id"] == ml.doc_id
    scoped = store.vector_search("clustering groups data", 3, doc_ids=[cook.doc_id])
    assert scoped and all(h.chunk.metadata["doc_id"] == cook.doc_id for h in scoped)


@pytest.mark.parametrize("text", [ML_TEXT, "clustering groups similar data"], ids=["several chunks", "one chunk"])
def test_many_open_libraries_stay_searchable(tmp_path, text):
    """Chroma lost small libraries once about 40 were open. See _INDEX in store.py."""
    client = open_client(tmp_path)
    stores = [DocumentStore(tmp_path, f"user_{i}", HashEmbedder(), client) for i in range(60)]
    for i, s in enumerate(stores):
        s.ingest("a.txt", f"{text} {i}".encode(), 200, 20)
    for s in stores:
        assert len(s.vector_search("clustering groups data", 3)) == min(3, s.count())
    stores[0].ingest("b.txt", COOKING_TEXT.encode(), 60, 0)  # a library can still grow afterwards
    assert "flour" in " ".join(h.chunk.text for h in stores[0].vector_search("flour water salt", 3))


def test_empty_store_search(store):
    assert store.vector_search("anything", 5) == []
