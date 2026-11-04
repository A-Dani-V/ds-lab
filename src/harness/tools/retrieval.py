"""The ``search_knowledge_base`` tool and the knowledge-base backends behind it.

The model always sees one tool; ``--db <name>`` picks the knowledge base it searches. Each knowledge base is a
folder of Markdown files in ``Data/knowledge_base/<name>/``, searched with :class:`MarkdownBM25Backend`. For
another kind of search (e.g. embeddings), implement :class:`RetrievalBackend`.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import bm25s

from harness.config import DATA_DIR
from harness.tools.base import QUERY_PARAMETERS, Tool

KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
#: Names accepted by ``--db``: the folders in ``Data/knowledge_base/``.
KNOWLEDGE_BASES = sorted(p.name for p in KNOWLEDGE_BASE_DIR.iterdir() if p.is_dir()) if KNOWLEDGE_BASE_DIR.is_dir() else []


@dataclass(frozen=True)
class Document:
    """A retrieved passage and where it came from (file and section), for citation."""

    text: str
    source: str


class RetrievalBackend(ABC):
    """Interface every knowledge-base backend implements."""

    #: Short name of the knowledge base, shown to the model in the tool description.
    name: str

    @abstractmethod
    def search(self, query: str, k: int = 5) -> list[Document]:
        """Return up to ``k`` documents relevant to ``query``, best first."""


class MarkdownBM25Backend(RetrievalBackend):
    """BM25 search over the Markdown files in one folder.

    Every ``##``-``######`` section is a passage; long sections are split at line breaks into passages of at most
    ``MAX_CHARS``, so the model sees exactly the text that matched. A passage's file title and heading are
    indexed twice, since they are the strongest relevance signal. The index and the passages are saved in the
    folder's ``.bm25/`` on first use; delete that folder to rebuild after changing the files.
    """

    STOPWORDS = list(bm25s.stopwords.STOPWORDS_EN_PLUS) + list(bm25s.stopwords.STOPWORDS_GERMAN)
    MAX_CHARS = 2000

    def __init__(self, root: Path) -> None:
        self.root, self.name = root, root.name
        self._retriever: bm25s.BM25 | None = None

    def _tokens(self, texts: list[str], **kwargs):
        return bm25s.tokenize(texts, stopwords=self.STOPWORDS, show_progress=False, **kwargs)

    def _passages(self, path: Path) -> Iterator[tuple[str, dict[str, str]]]:
        """Yield (text to index, passage) for each passage of one Markdown file."""
        text = path.read_text(encoding="utf-8")
        title = text.split("\n", 1)[0].removeprefix("# ").strip() if text.startswith("# ") else path.stem
        parts = re.split(r"(?m)^#{2,6} (.+)$", text)  # [lead, heading, body, heading, body, ...]
        for heading, body in [("", parts[0]), *zip(parts[1::2], parts[2::2])]:
            source = path.relative_to(self.root).as_posix() + (f"#{heading.strip()}" if heading else "")
            chunks = [""]
            for line in re.sub(r"^# .*\n", "", body).strip().split("\n"):
                if chunks[-1] and len(chunks[-1]) + len(line) > self.MAX_CHARS:
                    chunks.append("")
                chunks[-1] = f"{chunks[-1]}\n{line}".strip()
            for chunk in (c[:self.MAX_CHARS] for c in chunks if len(c) >= 80):
                yield f"{title} {heading} " * 2 + chunk, {"source": source, "text": chunk}

    def search(self, query: str, k: int = 5) -> list[Document]:
        if self._retriever is None:
            cache = self.root / ".bm25"
            if not cache.exists():
                items = [item for path in sorted(self.root.rglob("*.md")) for item in self._passages(path)]
                if not items:
                    raise FileNotFoundError(f"knowledge base {self.name!r} has no Markdown files: {self.root}")
                retriever = bm25s.BM25()
                retriever.index(self._tokens([index_text for index_text, _ in items]), show_progress=False)
                retriever.save(cache, corpus=[passage for _, passage in items])
            self._retriever = bm25s.BM25.load(cache, load_corpus=True, mmap=True)
        docs, scores = self._retriever.retrieve(self._tokens([query], return_ids=False),
                                                k=min(k, len(self._retriever.corpus)), show_progress=False)
        return [Document(**doc) for doc, score in zip(docs[0], scores[0]) if score > 0]


def format_documents(docs: list[Document]) -> str:
    """Render documents as a numbered, source-annotated block for the model."""
    if not docs:
        return "No relevant documents found."
    return "\n\n".join(f"[{i}] (source: {doc.source})\n{doc.text}" for i, doc in enumerate(docs, start=1))


def make_retrieval_tool(backend: RetrievalBackend) -> Tool:
    """Wrap a backend as the ``search_knowledge_base`` tool (five documents per search)."""

    def search_knowledge_base(query: str) -> str:
        return format_documents(backend.search(query))

    return Tool(
        name="search_knowledge_base",
        description=(
            f"Search the '{backend.name}' Earth & Planetary Sciences knowledge base "
            "for passages relevant to a query. Use it to look up definitions, "
            "formulas, constants and facts before answering. Most passages are in English, "
            "so search with English keywords."
        ),
        parameters=QUERY_PARAMETERS,
        func=search_knowledge_base,
    )
