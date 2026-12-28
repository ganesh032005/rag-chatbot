import json

import pytest
from conftest import COOKING_TEXT, ML_TEXT, ScriptedLLM, make_pdf
from fastapi.testclient import TestClient

from api import create_app
from ragbot.config import Settings


@pytest.fixture
def llm():
    return ScriptedLLM()


@pytest.fixture
def client(retriever, llm, tmp_path):
    settings = Settings(_env_file=None, chroma_dir=tmp_path, max_upload_mb=1, chunk_size=200, chunk_overlap=20)
    with TestClient(create_app(settings, retriever, lambda: llm)) as c:
        yield c


def upload(client, *files):
    return client.post("/documents", files=[("files", f) for f in files])


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_upload_list_delete(client):
    r = upload(client, ("ml.txt", ML_TEXT.encode()), ("notes.pdf", make_pdf(["Page one", "Page two"])),
               ("ml-copy.txt", ML_TEXT.encode()), ("bad.exe", b"MZ"))
    assert r.status_code == 201
    statuses = [x["status"] for x in r.json()["results"]]
    assert statuses == ["added", "added", "duplicate", "error"]

    docs = client.get("/documents").json()
    assert {d["filename"] for d in docs} == {"ml.txt", "notes.pdf"}
    pdf = next(d for d in docs if d["filename"] == "notes.pdf")
    assert pdf["num_pages"] == 2

    assert client.delete(f"/documents/{pdf['doc_id']}").status_code == 204
    assert client.delete(f"/documents/{pdf['doc_id']}").status_code == 404
    assert len(client.get("/documents").json()) == 1


def test_damaged_file_does_not_fail_the_other_uploads(client):
    r = upload(client, ("ml.txt", ML_TEXT.encode()), ("broken.pdf", b"nope"), ("cooking.txt", COOKING_TEXT.encode()))
    assert r.status_code == 201
    results = r.json()["results"]
    assert [x["status"] for x in results] == ["added", "error", "added"]
    assert "damaged" in results[1]["error"]


def test_upload_too_large(client):
    r = upload(client, ("big.txt", b"x " * 600_000))
    assert r.json()["results"][0]["status"] == "error"
    assert "exceeds" in r.json()["results"][0]["error"]


def test_chat_keeps_session_history(client, llm):
    upload(client, ("ml.txt", ML_TEXT.encode()), ("cooking.txt", COOKING_TEXT.encode()))
    llm.responses += ["Clustering groups data [1].", "What algorithm is used for clustering?", "K-means [1]."]

    r1 = client.post("/chat", json={"question": "What is clustering?"}).json()
    sid = r1["session_id"]
    assert r1["cited"] == [1] and r1["sources"][0]["label"] == "ml.txt"

    r2 = client.post("/chat", json={"question": "Which algorithm?", "session_id": sid}).json()
    assert r2["standalone_question"] == "What algorithm is used for clustering?"
    assert r2["answer"] == "K-means [1]."

    history = client.get(f"/sessions/{sid}").json()["messages"]
    assert [m["role"] for m in history] == ["user", "assistant"] * 2
    assert client.delete(f"/sessions/{sid}").status_code == 204


def test_chat_stream_sse(client, llm):
    upload(client, ("ml.txt", ML_TEXT.encode()))
    llm.responses.append("Lasso zeroes weights [1].")
    with client.stream("POST", "/chat/stream", json={"question": "What is Lasso?"}) as r:
        body = r.read().decode()
    events = [
        (block.split("\n")[0][7:], json.loads(block.split("\n")[1][6:]))
        for block in body.strip().split("\n\n")
    ]
    names = [e[0] for e in events]
    assert names[0] == "sources" and names[-1] == "done" and "token" in names
    assert "".join(d for n, d in events if n == "token") == "Lasso zeroes weights [1]."
    assert events[-1][1]["cited"] == [1]


def test_made_up_citations_are_not_reported(client, llm):
    upload(client, ("ml.txt", ML_TEXT.encode()))
    llm.responses += ["Clustering [1][99].", "Clustering [1][99]."]
    assert client.post("/chat", json={"question": "What is clustering?"}).json()["cited"] == [1]
    body = client.post("/chat/stream", json={"question": "What is clustering?"}).text
    assert json.loads(body.strip().split("data: ")[-1])["cited"] == [1]


def test_chat_validation(client):
    assert client.post("/chat", json={"question": ""}).status_code == 422
    assert client.post("/chat", json={"question": "q", "top_k": 99}).status_code == 422


def test_missing_api_key_returns_503(retriever, tmp_path):
    from ragbot.llm import LLMConfigError

    def no_key():
        raise LLMConfigError("GROQ_API_KEY is not set")

    with TestClient(create_app(Settings(_env_file=None, chroma_dir=tmp_path), retriever, no_key)) as c:
        r = c.post("/chat", json={"question": "hi"})
    assert r.status_code == 503 and "GROQ_API_KEY" in r.json()["detail"]


def test_legacy_endpoints(client, llm):
    r = client.post("/upload", files={"file": ("ml.txt", ML_TEXT.encode())})
    assert r.json()["status"] == "PDF processed"
    llm.responses.append("legacy [1]")
    assert client.post("/ask", json={"question": "clustering?"}).json()["answer"] == "legacy [1]"
