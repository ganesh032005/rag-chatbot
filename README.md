# 📚 RAG Chatbot: chat with your documents

A conversational retrieval-augmented generation (RAG) app that answers questions about your PDFs, Word files and notes, **cites the exact page** each claim comes from, and remembers what you were talking about.

**Live demo:** https://rag-chatbot-bkzrhn3bfq3aitcze3ajnr.streamlit.app (hosted on Streamlit Community Cloud; the app may need a minute to wake up, and uploaded documents reset when it restarts)

**Stack:** ChromaDB · sentence-transformers · LangChain · Groq (or local Ollama) · Streamlit · FastAPI

## Features

| | |
|---|---|
| **Document library** | Upload many PDF / DOCX / MD / TXT files; list, scope, and delete them. Files are identified by content hash, so re-uploading never creates duplicate chunks, and a failed upload never leaves half a file behind. |
| **Hybrid retrieval** | Dense vector search + BM25 keyword search, merged with Reciprocal Rank Fusion. Catches both paraphrases *and* exact terms (acronyms, names, formulas). |
| **Cross-encoder reranking** | Optional second stage that rescores the shortlist by reading query and passage together. Slower on a CPU; toggle in the UI or `RERANK=true`. |
| **Conversational memory** | Follow-ups like *"what are its weaknesses?"* are rewritten into standalone queries (*"What are the weaknesses of k-means?"*) before searching. |
| **Grounded, cited answers** | Every claim is cited inline `[1]`, `[2]` with file + page; the UI shows which retrieved passages were actually cited, ignoring citation numbers the LLM made up. |
| **Off-topic check** | Questions the documents don't cover get a clear "couldn't find anything" instead of unrelated passages. Clear matches pass on vector similarity; doubtful ones are judged by the cross-encoder. |
| **Streaming** | Tokens stream in the UI, the CLI, and over Server-Sent Events in the API. |
| **Three interfaces** | Streamlit UI, REST API (OpenAPI docs at `/docs`), and a CLI. |
| **Tested** | 44 offline tests (fake embedder + scripted LLM); no API key or model download needed. |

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

streamlit run app.py                                # UI  → http://localhost:8501
uvicorn api:app --reload                            # API → http://localhost:8000/docs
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
docker run -p 8501:8501 --env-file .env -v ragbot-data:/app/chroma_db ragbot
docker run -p 8000:8000 --env-file .env -v ragbot-data:/app/chroma_db ragbot uvicorn api:app --host 0.0.0.0
```

## API

| Method | Path | |
|---|---|---|
| `GET` | `/health` | status, document and chunk counts, model |
| `GET` | `/documents` | list the library |
| `POST` | `/documents` | upload one or more files (`files` multipart field) |
| `DELETE` | `/documents/{doc_id}` | remove a document and its chunks |
| `POST` | `/chat` | `{question, session_id?, doc_ids?, top_k?, hybrid?, rerank?}` → answer, sources, cited indices, `session_id` |
| `POST` | `/chat/stream` | same body; SSE events `sources` → `token`… → `done` |
| `GET` / `DELETE` | `/sessions/{id}` | inspect or reset a conversation |
| `POST` | `/upload`, `/ask` | v1 endpoints, kept for compatibility |

```bash
curl -F "files=@data/machine-learning-cheat-sheet.pdf" localhost:8000/documents
curl -X POST localhost:8000/chat -H "Content-Type: application/json" -d '{"question":"What is k-means?"}'
# pass the returned session_id on the next request to ask follow-ups
```

## Configuration

Everything lives in [`ragbot/config.py`](ragbot/config.py) and can be set via environment or `.env` (see [`.env.example`](.env.example)). The most useful settings:

- `LLM_MODEL`: default `openai/gpt-oss-20b`. Groq retires models regularly; list the ones your key can use with `python -c "from groq import Groq; print([m.id for m in Groq().models.list().data])"`.
- `LLM_PROVIDER=ollama` + `LLM_MODEL=llama3.2`: run fully offline (`pip install langchain-ollama`).
- `TOP_K`, `FETCH_K`, `HYBRID`, `RERANK`: retrieval tuning.
- `RELEVANCE_CHECK`: on by default; downloads the ~90 MB cross-encoder the first time a question is doubtful. `CONFIDENT_SIMILARITY` and `MIN_RERANK_SCORE` are its cut-offs. They were measured for the default models, so re-tune them if you change `EMBED_MODEL` or `RERANK_MODEL`.
- `CHUNK_SIZE`, `CHUNK_OVERLAP`: in characters, for newly ingested documents. Chunks are also kept within the embedding model's token limit, so dense text gets smaller chunks.

## Project layout

```
ragbot/
  config.py      settings (pydantic-settings)
  ingestion.py   PDF/DOCX/MD/TXT parsing, page-aware chunking, content hashing
  store.py       ChromaDB document library: ingest, dedupe, list, delete, vector search
  retrieval.py   BM25, reciprocal rank fusion, cross-encoder reranker, HybridRetriever
  pipeline.py    question condensing, prompt, cited answers, streaming
  llm.py         Groq / Ollama factory
app.py           Streamlit UI
api.py           FastAPI app (create_app factory)
cli.py           command-line interface
tests/           pytest suite: pip install -r requirements-dev.txt && pytest
```

## Notes

- Documents are stored in the `documents` collection of `chroma_db/`. The v1 app's `langchain` collection is ignored and can be deleted.
- The library is shared by everyone using the same deployment; API chat sessions are kept in memory and reset on restart.
- Documents indexed before the token limit was added keep their old chunks. Delete and re-upload them to benefit.
- Very general questions ("who is the author?", "tell me more") may be treated as off-topic, because no single passage answers them.
- Scanned PDFs without a text layer are rejected; run OCR first.
