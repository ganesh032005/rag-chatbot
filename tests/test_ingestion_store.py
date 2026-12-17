import io

import pytest
from conftest import COOKING_TEXT, ML_TEXT, make_pdf

from ragbot.ingestion import UnsupportedFileError, chunk_document, parse_file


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


def test_filename_path_components_are_stripped():
    assert parse_file("../../etc/evil.txt", b"hello").filename == "evil.txt"


def test_ingest_is_idempotent(store):
    first = store.ingest("ml.txt", ML_TEXT.encode(), chunk_size=200, chunk_overlap=20)
    n = store.count()
    second = store.ingest("renamed-copy.txt", ML_TEXT.encode(), chunk_size=200, chunk_overlap=20)
    assert not first.duplicate and second.duplicate
    assert second.document.doc_id == first.document.doc_id
    assert store.count() == n  # the old version of this app duplicated every chunk here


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


def test_empty_store_search(store):
    assert store.vector_search("anything", 5) == []
