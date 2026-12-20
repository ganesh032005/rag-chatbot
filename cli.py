"""Command-line interface.

    python cli.py ingest data/*.pdf
    python cli.py list
    python cli.py ask "What is clustering?"
    python cli.py chat                     # interactive, remembers the conversation
    python cli.py delete <doc_id>
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

from ragbot import RAGPipeline, UnsupportedFileError, build_retriever, get_settings, options_from
from ragbot.llm import make_llm


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG chatbot CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest", help="Add files to the library")
    p.add_argument("paths", nargs="+")
    sub.add_parser("list", help="List documents")
    p = sub.add_parser("delete", help="Remove a document")
    p.add_argument("doc_id")
    for name in ("ask", "chat"):
        p = sub.add_parser(name, help="Ask one question" if name == "ask" else "Interactive chat")
        if name == "ask":
            p.add_argument("question")
        p.add_argument("--top-k", type=int)
        p.add_argument("--no-hybrid", action="store_true")
        p.add_argument("--rerank", action="store_true")
        p.add_argument("--doc", action="append", dest="doc_ids", help="Restrict to doc id (repeatable)")
    args = parser.parse_args(argv)

    settings = get_settings()
    retriever = build_retriever(settings)
    store = retriever.store

    if args.cmd == "ingest":
        paths = [p for pattern in args.paths for p in (glob.glob(pattern) or [pattern])]
        for path in paths:
            try:
                res = store.ingest(Path(path).name, Path(path).read_bytes(), settings.chunk_size, settings.chunk_overlap)
            except (OSError, UnsupportedFileError) as e:
                print(f"✗ {path}: {e}", file=sys.stderr)
                continue
            d = res.document
            print(f"{'=' if res.duplicate else '+'} {d.filename} [{d.doc_id}] {d.num_chunks} chunks"
                  + (" (already indexed)" if res.duplicate else ""))
        return 0

    if args.cmd == "list":
        docs = store.list_documents()
        for d in docs:
            print(f"{d.doc_id}  {d.num_chunks:>5} chunks  {d.num_pages:>4} pages  {d.filename}")
        print(f"{len(docs)} documents, {store.count()} chunks")
        return 0

    if args.cmd == "delete":
        ok = store.delete_document(args.doc_id)
        print("deleted" if ok else "not found")
        return 0 if ok else 1

    opts = options_from(settings, top_k=args.top_k, rerank=args.rerank or None,
                        hybrid=False if args.no_hybrid else None)
    pipeline = RAGPipeline(retriever, make_llm(settings), opts, settings.history_turns)

    def respond(question: str, history: list[dict]) -> str:
        result = pipeline.stream(question, history, args.doc_ids)
        if result.standalone_question != question:
            print(f"  (searching for: {result.standalone_question})")
        parts = []
        for token in result.tokens:
            parts.append(token)
            print(token, end="", flush=True)
        print()
        for s in result.sources:
            print(f"  [{s.index}] {s.label}  (score {s.score})")
        return "".join(parts)

    if args.cmd == "ask":
        respond(args.question, [])
        return 0

    history: list[dict] = []
    print("Chat with your documents. Empty line or Ctrl+C to quit.")
    try:
        while question := input("\nYou: ").strip():
            print("Bot: ", end="")
            answer = respond(question, history)
            history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    except (KeyboardInterrupt, EOFError):
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
