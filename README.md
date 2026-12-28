# RAG Chatbot: chat with your documents

A conversational retrieval-augmented generation (RAG) app that answers questions about your PDFs, Word files and notes, **cites the exact page** each claim comes from, and remembers what you were talking about.

**Live demo of the simple Streamlit version:** https://rag-chatbot-bkzrhn3bfq3aitcze3ajnr.streamlit.app (hosted on Streamlit Community Cloud; the app may need a minute to wake up, and uploaded documents reset when it restarts)

The main interface is a web app with accounts: each person has their own private documents and chats.

**Stack:** FastAPI · SQLite · ChromaDB · sentence-transformers · LangChain · Groq (or local Ollama) · plain JavaScript (no build step) · Streamlit for the demo

## Features

| | |
|---|---|
| **Accounts and privacy** | Sign up and sign in. Every document, chat and search belongs to one user; tests check that one user cannot reach another's data. |
| **Web app** | Streaming answers, saved chats, stop and retry, a source panel that highlights the closest sentence, feedback, drag-and-drop upload, automatic summaries and starter questions, light and dark themes, phone layout. |
| **Document library** | Upload many PDF / DOCX / MD / TXT files; list, scope, and delete them. Files are identified by content hash, so re-uploading never creates duplicate chunks, and a failed upload never leaves half a file behind. |
| **Hybrid retrieval** | Dense vector search + BM25 keyword search, merged with Reciprocal Rank Fusion. Catches both paraphrases *and* exact terms (acronyms, names, formulas). |
| **Cross-encoder reranking** | Optional second stage that rescores the shortlist by reading query and passage together. Slower on a CPU; toggle in the UI or `RERANK=true`. |
| **Conversational memory** | Follow-ups like *"what are its weaknesses?"* are rewritten into standalone queries (*"What are the weaknesses of k-means?"*) before searching. |
| **Grounded, cited answers** | Every claim is cited inline `[1]`, `[2]` with file + page; the UI shows which retrieved passages were actually cited, ignoring citation numbers the LLM made up. |
| **Off-topic check** | Questions the documents don't cover get a clear "couldn't find anything" instead of unrelated passages. Clear matches pass on vector similarity; doubtful ones are judged by the cross-encoder. |
| **Streaming** | Tokens stream in the UI, the CLI, and over Server-Sent Events in the API. |
| **Other interfaces** | A REST API, a CLI, and a simple Streamlit demo with one shared library and no accounts. |
| **Tested** | 58 offline tests (fake embedder + scripted LLM), run on GitHub for every pull request; no API key or model download needed. |

## How it works

```
upload ─► parse (per page) ─► chunk ─► embed ─► ChromaDB   (id = sha256(file) : chunk#)

question ─► condense with chat history ─► ┬─ vector search (top 20) ─┐
                                          └─ BM25 search   (top 20) ─┴─► RRF fusion
          ─► [cross-encoder rerank] ─► off-topic check
          ─► top-k numbered passages ─► LLM ─► streamed answer + citations
```

## Quick start

```bash
python -m venv venv && venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                              # then put your GROQ_API_KEY in it

uvicorn api:app                                     # web app → http://localhost:8000
streamlit run app.py                                # simple demo → http://localhost:8501
```

### CLI

```bash
python cli.py ingest data/*.pdf
python cli.py list
python cli.py ask "What is clustering?" --rerank
python cli.py chat                                  # interactive, with memory
python cli.py delete <doc_id>
```

### Docker

```bash
docker build -t ragbot .
docker run -p 8000:8000 --env-file .env -v ragbot-data:/app/chroma_db ragbot
```

The volume holds everything: accounts, chats and documents. Back it up, and mount it again after an update.

## Running it for other people

- Serve it over **HTTPS** behind a reverse proxy, and set `COOKIE_SECURE=true`. Set the `FORWARDED_ALLOW_IPS` environment variable to the proxy's address so sign-in limits see the real client.
- Run **one worker process**. Rate limits and the upload queue live in memory, so several workers would each have their own.
- Set `ALLOW_SIGNUP=false` once your users have accounts, or anyone who finds the address can join and use your Groq quota.
- `/health` says the process is up. `/ready` says the database and models are ready.
- Each request is logged with an id, status and duration. The same id is in the `X-Request-ID` response header.

How accounts are protected: passwords are stored as scrypt hashes; the sign-in cookie is `HttpOnly` and `SameSite=Lax`, and only a hash of its token is stored; requests from other sites are rejected; sign-in, sign-up and questions are rate limited; a strict Content Security Policy blocks foreign scripts.

Not included: email verification, "forgot password" emails, single sign-on and an admin page.

## API

| Method | Path | |
|---|---|---|
| `POST` | `/api/auth/signup`, `login`, `logout`, `password`, `delete-account` | accounts; signing in sets a cookie |
| `GET` | `/api/auth/me` | the signed-in user |
| `GET` / `POST` | `/api/documents` | list, or upload files (`files` multipart field). Uploads return at once and are read in the background |
| `DELETE` | `/api/documents/{id}` | remove a document and its chunks |
| `GET` | `/api/conversations` | saved chats |
| `GET` / `PATCH` / `DELETE` | `/api/conversations/{id}` | read, rename or delete a chat |
| `POST` | `/api/chat` | `{question, conversation_id?, doc_ids?, regenerate?}` → Server-Sent Events `start` → `sources` → `token`… → `done` or `error` |
| `POST` | `/api/messages/{id}/feedback` | `{value}`: 1, 0 or -1 |
| `GET` | `/health`, `/ready` | status checks |

```bash
curl -c jar -H "Content-Type: application/json" -d '{"email":"you@example.com","password":"..."}' localhost:8000/api/auth/login
curl -b jar -F "files=@report.pdf" localhost:8000/api/documents
curl -b jar -N -H "Content-Type: application/json" -d '{"question":"What is k-means?"}' localhost:8000/api/chat
```

## Configuration

Everything lives in [`ragbot/config.py`](ragbot/config.py) and can be set via environment or `.env` (see [`.env.example`](.env.example)). The most useful settings:

- `LLM_MODEL`: default `openai/gpt-oss-20b`. Groq retires models regularly; list the ones your key can use with `python -c "from groq import Groq; print([m.id for m in Groq().models.list().data])"`.
- `LLM_PROVIDER=ollama` + `LLM_MODEL=llama3.2`: run fully offline (`pip install langchain-ollama`).
- `TOP_K`, `FETCH_K`, `HYBRID`, `RERANK`: retrieval tuning.
- `RELEVANCE_CHECK`: on by default; downloads the ~90 MB cross-encoder the first time a question is doubtful. `CONFIDENT_SIMILARITY` and `MIN_RERANK_SCORE` are its cut-offs. They were measured for the default models, so re-tune them if you change `EMBED_MODEL` or `RERANK_MODEL`.
- `APP_NAME`, `ALLOW_SIGNUP`, `CHAT_PER_MINUTE`, `MAX_DOCUMENTS`: the web app's name and limits.
- `CHUNK_SIZE`, `CHUNK_OVERLAP`: in characters, for newly ingested documents. Chunks are also kept within the embedding model's token limit, so dense text gets smaller chunks.

## Project layout

```
ragbot/
  config.py      settings (pydantic-settings)
  ingestion.py   PDF/DOCX/MD/TXT parsing, page-aware chunking, content hashing
  store.py       ChromaDB document library: ingest, dedupe, list, delete, vector search
  retrieval.py   BM25, reciprocal rank fusion, cross-encoder reranker, HybridRetriever
  pipeline.py    question condensing, prompt, cited answers, streaming
  describe.py    summary and starter questions for a new document
  llm.py         Groq / Ollama factory
server/
  app.py         FastAPI routes: accounts, documents, chats, streaming answers
  db.py          SQLite: users, sign-ins, documents, chats
  auth.py        password hashing and session tokens
  middleware.py  request log, security headers, cross-site and size checks
  workspaces.py  one vector collection per user, background upload queue
  limits.py      rate limiter
web/             the interface: HTML, CSS and JavaScript modules
api.py           starts the web app (uvicorn api:app)
app.py           simple Streamlit demo
cli.py           command-line interface
tests/           pytest suite: pip install -r requirements-dev.txt && pytest
```

## Notes

- The v1 app's `langchain` collection in `chroma_db/` is ignored and can be deleted.
- The Streamlit demo and the CLI share one library (`documents`). The web app keeps a separate collection for each user, so documents don't move between them.
- Searches read only the best 8 passages (`TOP_K`), so a comparison of two topics can miss one of them. Asking about each topic separately helps.
- Highlighting in the source panel is word matching between the claim and the passage. It is a pointer for checking, not proof.
- Documents indexed before the token limit was added keep their old chunks. Delete and re-upload them to benefit.
- Very general questions ("who is the author?", "tell me more") may be treated as off-topic, because no single passage answers them.
- Scanned PDFs without a text layer are rejected; run OCR first.
