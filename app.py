"""Streamlit chat UI.  Run:  streamlit run app.py"""
from __future__ import annotations

from datetime import datetime

import streamlit as st

from ragbot import SUPPORTED_EXTENSIONS, RAGPipeline, UnsupportedFileError, build_retriever, get_settings, options_from
from ragbot.config import GROQ_MODELS
from ragbot.llm import LLMConfigError, make_llm
from ragbot.pipeline import cited_indices

st.set_page_config(page_title="RAG Chatbot", page_icon="📚", layout="wide")
settings = get_settings()


@st.cache_resource(show_spinner="Loading embedding model…")
def get_retriever():
    return build_retriever(settings)


@st.cache_resource
def get_llm(model: str, temperature: float):
    return make_llm(settings, model=model, temperature=temperature)


retriever = get_retriever()
store = retriever.store

ss = st.session_state
ss.setdefault("messages", [])  # {"role", "content", "sources"?, "standalone"?}
ss.setdefault("ingested_uploads", set())


def export_markdown() -> str:
    lines = [f"# Chat export — {datetime.now():%Y-%m-%d %H:%M}\n"]
    for m in ss.messages:
        lines.append(f"**{'You' if m['role'] == 'user' else 'Assistant'}:** {m['content']}\n")
        for s in m.get("sources", []):
            lines.append(f"> [{s['index']}] {s['label']}")
        lines.append("")
    return "\n".join(lines)


def render_sources(sources: list[dict], answer: str, standalone: str | None = None) -> None:
    if not sources:
        return
    cited = cited_indices(answer)
    label = f"📎 Sources ({len(cited) or len(sources)} cited of {len(sources)} retrieved)"
    with st.expander(label):
        if standalone:
            st.caption(f"🔎 Searched for: *{standalone}*")
        for s in sources:
            mark = "✅" if s["index"] in cited else "▫️"
            st.markdown(f"{mark} **[{s['index']}] {s['label']}** · score `{s['score']}`")
            st.text(s["text"][:700] + ("…" if len(s["text"]) > 700 else ""))


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("📚 Document library")

    uploads = st.file_uploader(
        "Add documents",
        type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
        help="PDF, Word, Markdown or text. Re-uploading the same file is detected and skipped.",
    )
    for up in uploads or []:
        key = getattr(up, "file_id", None) or f"{up.name}:{up.size}"
        if key in ss.ingested_uploads:
            continue
        ss.ingested_uploads.add(key)
        if up.size > settings.max_upload_mb * 1024 * 1024:
            st.error(f"{up.name} is larger than {settings.max_upload_mb} MB")
            continue
        with st.spinner(f"Indexing {up.name}…"):
            try:
                res = store.ingest(up.name, up.getvalue(), settings.chunk_size, settings.chunk_overlap)
            except UnsupportedFileError as e:
                st.error(str(e))
                continue
        if res.duplicate:
            st.info(f"{up.name} is already in the library")
        else:
            st.success(f"Indexed {up.name}: {res.document.num_chunks} chunks")

    docs = store.list_documents()
    if not docs:
        st.caption("No documents yet. Upload one to get started.")
    for d in docs:
        c1, c2 = st.columns([5, 1])
        pages = f"{d.num_pages} pp · " if d.num_pages > 1 else ""
        c1.markdown(f"**{d.filename}**  \n<small>{pages}{d.num_chunks} chunks</small>", unsafe_allow_html=True)
        if c2.button("🗑️", key=f"del-{d.doc_id}", help=f"Remove {d.filename}"):
            store.delete_document(d.doc_id)
            st.rerun()

    names = {d.doc_id: d.filename for d in docs}
    scope = st.multiselect(
        "Search only in", options=list(names), format_func=names.get,
        placeholder="All documents",
    )

    st.divider()
    with st.expander("⚙️ Settings"):
        if settings.llm_provider == "groq":
            models = GROQ_MODELS if settings.llm_model in GROQ_MODELS else [settings.llm_model, *GROQ_MODELS]
            model = st.selectbox("Model", models, index=models.index(settings.llm_model))
        else:
            model = st.text_input("Ollama model", settings.llm_model)
        temperature = st.slider("Temperature", 0.0, 1.0, settings.temperature, 0.05)
        top_k = st.slider("Passages per answer", 1, 12, settings.top_k)
        hybrid = st.toggle("Hybrid search (BM25 + vectors)", settings.hybrid)
        rerank = st.toggle(
            "Cross-encoder reranking", settings.rerank,
            help="More accurate ordering; downloads a ~90 MB model on first use.",
        )

    c1, c2 = st.columns(2)
    if c1.button("🧹 Clear chat", width="stretch"):
        ss.messages = []
        st.rerun()
    c2.download_button(
        "⬇️ Export", export_markdown(), file_name="chat.md", mime="text/markdown",
        width="stretch", disabled=not ss.messages,
    )

# ------------------------------------------------------------------ chat
st.title("📚 Chat with your documents")
st.caption("Hybrid retrieval · cited answers · follows up on previous questions")

try:
    llm = get_llm(model, temperature)
except LLMConfigError as e:
    llm = None
    st.error(str(e))

for msg in ss.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            render_sources(msg.get("sources", []), msg["content"], msg.get("standalone"))

placeholder = "Ask a question about your documents…" if docs else "Upload a document first"
if question := st.chat_input(placeholder, disabled=not docs or llm is None):
    history = [{"role": m["role"], "content": m["content"]} for m in ss.messages]
    ss.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    pipeline = RAGPipeline(
        retriever, llm,
        options_from(settings, top_k=top_k, hybrid=hybrid, rerank=rerank),
        settings.history_turns,
    )
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your documents…"):
                result = pipeline.stream(question, history, scope or None)
            answer = st.write_stream(result.tokens)
        except Exception as e:  # network / rate-limit / model errors
            st.error(f"Something went wrong: {e}")
            ss.messages.pop()
            st.stop()
        sources = [s.to_dict() for s in result.sources]
        standalone = result.standalone_question if result.standalone_question != question else None
        render_sources(sources, answer, standalone)

    ss.messages.append({"role": "assistant", "content": answer, "sources": sources, "standalone": standalone})
