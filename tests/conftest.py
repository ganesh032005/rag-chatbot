from __future__ import annotations

import hashlib
import math
import re
import sys
from pathlib import Path

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ragbot.retrieval import CrossEncoderReranker, HybridRetriever  # noqa: E402
from ragbot.store import DocumentStore  # noqa: E402

DIM = 256


class HashEmbedder:
    """Deterministic bag-of-words embeddings: similar words -> similar vectors, no model download."""

    max_tokens = None

    def count_tokens(self, text):
        return len(text.split())

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * DIM
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIM] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class ScriptedLLM(BaseChatModel):
    """Returns queued responses in order and records every prompt it receives."""

    responses: list[str] = Field(default_factory=list)
    calls: list = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        text = self.responses.pop(0) if self.responses else "Default answer [1]."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


class KeywordReranker(CrossEncoderReranker):
    """Stand-in cross-encoder: scores by how many times the word 'gold' appears."""

    def __init__(self):
        super().__init__("fake")

    def _load(self):
        class M:
            def predict(self, pairs):
                return [p[1].lower().count("gold") for p in pairs]

        return M()


def make_pdf(pages: list[str]) -> bytes:
    """Build a small valid PDF with one line of text per page (no extra dependencies)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET"
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        content_ref = len(objs)
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                    f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_ref} 0 R >>")
        kids.append(f"{len(objs)} 0 R")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{o:010d} 00000 n \n" for o in offsets).encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return out


@pytest.fixture
def store(tmp_path):
    return DocumentStore(tmp_path / "db", "test", HashEmbedder())


@pytest.fixture
def retriever(store):
    return HybridRetriever(store, KeywordReranker())


ML_TEXT = (
    "Clustering is an unsupervised learning technique that groups similar data points together. "
    "K-means is the most popular clustering algorithm.\n\n"
    "Linear regression predicts a continuous target from input features using a straight line.\n\n"
    "Sparse linear models such as the Lasso use L1 regularization so many weights become exactly zero."
)
COOKING_TEXT = (
    "To bake sourdough bread you need flour, water, salt and an active starter.\n\n"
    "Proof the dough overnight in the fridge for better flavour."
)
