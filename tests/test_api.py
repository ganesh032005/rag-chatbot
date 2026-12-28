import json
import time

import pytest
from conftest import COOKING_TEXT, ML_TEXT, HashEmbedder, KeywordReranker, ScriptedLLM, make_pdf
from fastapi.testclient import TestClient

from ragbot.config import Settings
from ragbot.llm import LLMConfigError
from ragbot.pipeline import NO_CONTEXT_ANSWER
from server.app import create_app

PASSWORD = "correct horse"
DESCRIPTION = json.dumps({"summary": "About things.", "questions": ["What is clustering?"]})


class SmartLLM(ScriptedLLM):
    """Describes documents by itself, so ``responses`` only holds the chat replies."""

    def _generate(self, messages, **kwargs):
        if "library page" in messages[0].content:
            from langchain_core.messages import AIMessage
            from langchain_core.outputs import ChatGeneration, ChatResult
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=DESCRIPTION))])
        return super()._generate(messages, **kwargs)


@pytest.fixture(autouse=True)
def fast_password_hashing(monkeypatch):
    monkeypatch.setattr("server.auth._N", 2**4)  # the real setting takes about 0.4 s per login


@pytest.fixture
def llm():
    return SmartLLM()


def make_settings(tmp_path, **kw):
    return Settings(_env_file=None, **{
        "chroma_dir": tmp_path / "db", "database_path": tmp_path / "app.db", "max_upload_mb": 1,
        "chunk_size": 200, "chunk_overlap": 20, **kw})


@pytest.fixture
def app(tmp_path, llm):
    app = create_app(make_settings(tmp_path), HashEmbedder(), KeywordReranker(), lambda: llm)
    with TestClient(app):  # runs startup once; tests open their own clients on the same app
        yield app


def signed_up(app, email="ana@example.com"):
    c = TestClient(app, raise_server_exceptions=False)
    r = c.post("/api/auth/signup", json={"name": "Ana", "email": email, "password": PASSWORD})
    assert r.status_code == 201, r.text
    return c


@pytest.fixture
def client(app):
    return signed_up(app)


def upload(client, *files, wait=True):
    results = client.post("/api/documents", files=[("files", f) for f in files]).json()["results"]
    deadline = time.time() + 20
    while wait and any(d["status"] == "processing" for d in client.get("/api/documents").json()):
        assert time.time() < deadline, "processing took too long"
        time.sleep(0.02)
    return results


def ask(client, question="", **body):
    r = client.post("/api/chat", json={"question": question, **body})
    assert r.status_code == 200, r.text
    events = []
    for block in r.text.strip().split("\n\n"):
        event, data = block.split("\n")
        events.append((event[7:], json.loads(data[6:])))
    return events, dict(events)


# ------------------------------------------------------------------- accounts
def test_everything_private_needs_a_login(app):
    c = TestClient(app)
    for method, path in [("GET", "/api/documents"), ("POST", "/api/documents"), ("DELETE", "/api/documents/x"),
                         ("GET", "/api/conversations"), ("GET", "/api/conversations/x"), ("POST", "/api/chat"),
                         ("POST", "/api/messages/1/feedback"), ("GET", "/api/auth/me"),
                         ("POST", "/api/auth/delete-account")]:
        assert c.request(method, path).status_code == 401, path


def test_signup_login_logout(app, client):
    assert client.get("/api/auth/me").json()["email"] == "ana@example.com"
    cookie = client.cookies["session"]
    assert client.post("/api/auth/logout").status_code == 204
    # the token itself is dead, not just forgotten by this browser
    assert TestClient(app, cookies={"session": cookie}).get("/api/auth/me").status_code == 401

    login = {"email": " ANA@example.com ", "password": PASSWORD}
    r = client.post("/api/auth/login", json=login)
    assert r.status_code == 200 and "password_hash" not in r.json()
    assert "httponly" in r.headers["set-cookie"].lower() and "samesite=lax" in r.headers["set-cookie"].lower()


def test_login_errors_do_not_reveal_which_emails_exist(app, client):
    c = TestClient(app)
    wrong = c.post("/api/auth/login", json={"email": "ana@example.com", "password": "wrong"})
    unknown = c.post("/api/auth/login", json={"email": "bob@example.com", "password": "wrong"})
    assert wrong.status_code == unknown.status_code == 401 and wrong.json() == unknown.json()


def test_login_attempts_are_limited(app, client):
    c = TestClient(app)
    codes = [c.post("/api/auth/login", json={"email": "x@y.zz", "password": "bad"}).status_code for _ in range(11)]
    assert codes == [401] * 10 + [429]


def test_signup_validation(app, client):
    c = TestClient(app)
    good = {"name": "Bo", "email": "bo@example.com", "password": PASSWORD}
    assert c.post("/api/auth/signup", json={**good, "email": "Ana@Example.com"}).status_code == 409
    for bad in ({"email": "nope"}, {"password": "short"}, {"name": "  "}):
        assert c.post("/api/auth/signup", json={**good, **bad}).status_code == 422


def test_signup_can_be_turned_off(tmp_path):
    app = create_app(make_settings(tmp_path, allow_signup=False), HashEmbedder(), KeywordReranker(), ScriptedLLM)
    with TestClient(app) as c:
        r = c.post("/api/auth/signup", json={"name": "A", "email": "a@b.cc", "password": PASSWORD})
        assert r.status_code == 403


def test_changing_password_signs_out_other_devices(app, client):
    other = TestClient(app)
    other.post("/api/auth/login", json={"email": "ana@example.com", "password": PASSWORD})
    assert client.post("/api/auth/password", json={"current": "wrong", "new": "another one"}).status_code == 403
    assert client.post("/api/auth/password", json={"current": PASSWORD, "new": "another one"}).status_code == 204
    assert client.get("/api/auth/me").status_code == 200
    assert other.get("/api/auth/me").status_code == 401


def test_deleting_an_account_removes_its_data(app, client):
    upload(client, ("ml.txt", ML_TEXT.encode()))
    assert client.post("/api/auth/delete-account", json={"password": "wrong"}).status_code == 403
    assert client.post("/api/auth/delete-account", json={"password": PASSWORD}).status_code == 204
    assert client.get("/api/auth/me").status_code == 401
    assert signed_up(app).get("/api/documents").json() == []


# -------------------------------------------------------------------- privacy
def test_users_cannot_reach_each_others_data(app, client, llm):
    upload(client, ("ml.txt", ML_TEXT.encode()))
    llm.responses.append("Clustering groups data [1].")
    _, ev = ask(client, "What is clustering?")
    conv, message = ev["start"]["conversation"]["id"], ev["done"]["message_id"]
    doc = client.get("/api/documents").json()[0]["doc_id"]

    eve = signed_up(app, "eve@example.com")
    assert eve.get("/api/documents").json() == [] and eve.get("/api/conversations").json() == []
    assert eve.get(f"/api/conversations/{conv}").status_code == 404
    assert eve.patch(f"/api/conversations/{conv}", json={"title": "x"}).status_code == 404
    assert eve.delete(f"/api/conversations/{conv}").status_code == 404
    assert eve.delete(f"/api/documents/{doc}").status_code == 404
    assert eve.post(f"/api/messages/{message}/feedback", json={"value": 1}).status_code == 404
    assert eve.post("/api/chat", json={"question": "hi", "conversation_id": conv}).status_code == 404
    # searching finds nothing, even when naming the other user's document
    _, ev = ask(eve, "What is clustering?", doc_ids=[doc])
    assert ev["sources"]["sources"] == []
    # the same file can be in both libraries, and deleting one leaves the other
    assert upload(eve, ("ml.txt", ML_TEXT.encode()))[0]["status"] == "processing"
    assert eve.delete(f"/api/documents/{doc}").status_code == 204
    _, ev = ask(client, "What is clustering?")
    assert ev["sources"]["sources"]


def test_cross_site_writes_are_blocked(client):
    r = client.post("/api/auth/logout", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403 and client.get("/api/auth/me").status_code == 200
    assert client.post("/api/auth/logout", headers={"Origin": "http://testserver"}).status_code == 204


# ------------------------------------------------------------------ documents
def test_upload_is_processed_and_described(client):
    results = upload(client, ("notes.pdf", make_pdf(["Clustering groups similar data", "Page two"])),
                     ("bad.exe", b"MZ"), ("empty.txt", b""), ("big.txt", b"x " * 600_000))
    assert [r["status"] for r in results] == ["processing", "error", "error", "error"]
    [doc] = client.get("/api/documents").json()
    assert (doc["status"], doc["num_pages"], doc["num_chunks"]) == ("ready", 2, 2)
    assert doc["summary"] == "About things." and doc["questions"] == ["What is clustering?"]
    assert upload(client, ("copy.pdf", make_pdf(["Clustering groups similar data", "Page two"])))[0][
        "status"] == "duplicate"


def test_damaged_file_fails_with_a_reason_and_can_be_removed(client):
    upload(client, ("broken.pdf", b"nope"), ("ml.txt", ML_TEXT.encode()))
    docs = {d["filename"]: d for d in client.get("/api/documents").json()}
    assert docs["ml.txt"]["status"] == "ready" and docs["broken.pdf"]["status"] == "failed"
    assert "damaged" in docs["broken.pdf"]["error"]
    assert upload(client, ("broken.pdf", b"nope"))[0]["status"] == "processing"  # failed files can be retried
    assert client.delete(f"/api/documents/{docs['broken.pdf']['doc_id']}").status_code == 204


def test_library_size_is_limited(tmp_path, llm):
    app = create_app(make_settings(tmp_path, max_documents=1), HashEmbedder(), KeywordReranker(), lambda: llm)
    with TestClient(app):
        c = signed_up(app)
        r = upload(c, ("a.txt", ML_TEXT.encode()), ("b.txt", COOKING_TEXT.encode()))
        assert r[0]["status"] == "processing" and "full" in r[1]["error"]


def test_uploads_cut_off_by_a_restart_are_marked_failed(tmp_path, llm):
    from server.db import Database
    db = Database(tmp_path / "app.db")
    user = db.create_user("a@b.cc", "A", "x")
    db.start_document(user["id"], "d1", "a.pdf", 10)
    app = create_app(make_settings(tmp_path), HashEmbedder(), KeywordReranker(), lambda: llm)
    with TestClient(app):
        assert db.get_document(user["id"], "d1")["status"] == "failed"


# ----------------------------------------------------------------------- chat
def test_chat_streams_and_is_saved(client, llm):
    upload(client, ("ml.txt", ML_TEXT.encode()), ("cooking.txt", COOKING_TEXT.encode()))
    llm.responses += ["Clustering groups data [1][99].", "What algorithm is used for clustering?", "K-means [1]."]
    events, ev = ask(client, "What is clustering?")
    assert [e[0] for e in events][:2] == ["start", "sources"] and events[-1][0] == "done"
    assert "".join(d for n, d in events if n == "token") == "Clustering groups data [1][99]."
    assert ev["done"]["cited"] == [1]  # 99 was made up

    conv = ev["start"]["conversation"]["id"]
    _, ev = ask(client, "Which algorithm?", conversation_id=conv)
    assert ev["sources"]["standalone"] == "What algorithm is used for clustering?"

    saved = client.get(f"/api/conversations/{conv}").json()
    assert saved["title"] == "What is clustering?"
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant"] * 2
    assert saved["messages"][1]["cited"] == [1] and saved["messages"][1]["sources"][0]["label"] == "ml.txt"


def test_regenerate_replaces_the_last_answer(client, llm):
    upload(client, ("ml.txt", ML_TEXT.encode()))
    llm.responses += ["First [1].", "Second [1]."]
    _, ev = ask(client, "What is clustering?")
    conv = ev["start"]["conversation"]["id"]
    ask(client, conversation_id=conv, regenerate=True)
    messages = client.get(f"/api/conversations/{conv}").json()["messages"]
    assert [m["content"] for m in messages] == ["What is clustering?", "Second [1]."]


def test_rename_delete_and_feedback(client):
    _, ev = ask(client, "Hello there?")
    assert "".join(ev["token"]) == NO_CONTEXT_ANSWER  # empty library
    conv = ev["start"]["conversation"]["id"]
    assert client.patch(f"/api/conversations/{conv}", json={"title": " New name "}).status_code == 204
    assert client.get("/api/conversations").json()[0]["title"] == "New name"
    message = ev["done"]["message_id"]
    assert client.post(f"/api/messages/{message}/feedback", json={"value": -1}).status_code == 204
    assert client.get(f"/api/conversations/{conv}").json()["messages"][1]["feedback"] == -1
    assert client.delete(f"/api/conversations/{conv}").status_code == 204
    assert client.get(f"/api/conversations/{conv}").status_code == 404


def test_llm_failure_is_reported_without_details(client, llm, monkeypatch):
    upload(client, ("ml.txt", ML_TEXT.encode()))

    def boom(self, *a, **k):
        raise RuntimeError("secret key gsk_123 rejected")

    monkeypatch.setattr(SmartLLM, "_generate", boom)
    events, ev = ask(client, "What is clustering?")
    assert events[-1][0] == "error" and "gsk_123" not in json.dumps(events)
    conv = ev["start"]["conversation"]["id"]
    assert len(client.get(f"/api/conversations/{conv}").json()["messages"]) == 1  # the question is kept for a retry


def test_chat_limits_and_validation(tmp_path, llm):
    app = create_app(make_settings(tmp_path, chat_per_minute=2), HashEmbedder(), KeywordReranker(), lambda: llm)
    with TestClient(app):
        c = signed_up(app)
        assert c.post("/api/chat", json={"question": "  "}).status_code == 422
        ask(c, "one")
        r = c.post("/api/chat", json={"question": "two"})
        assert r.status_code == 429 and int(r.headers["retry-after"]) > 0


def test_missing_api_key(tmp_path):
    def no_key():
        raise LLMConfigError("GROQ_API_KEY is not set")

    app = create_app(make_settings(tmp_path), HashEmbedder(), KeywordReranker(), no_key)
    with TestClient(app) as c:
        assert c.get("/health").status_code == 200 and c.get("/ready").status_code == 503
        user = signed_up(app)
        upload(user, ("ml.txt", ML_TEXT.encode()))  # documents still work, only without a summary
        assert user.get("/api/documents").json()[0]["status"] == "ready"
        assert user.post("/api/chat", json={"question": "hi"}).status_code == 503


def test_security_headers(client):
    r = client.get("/api/auth/me")
    assert r.headers["cache-control"] == "no-store" and "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert r.headers["x-request-id"] and client.get("/api/nothing").status_code == 404
