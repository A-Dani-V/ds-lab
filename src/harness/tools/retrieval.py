"""The ``search_knowledge_base`` tool and the knowledge-base backends behind it.

The model always sees one tool; ``--db <name>`` picks the knowledge base it searches. Each knowledge base is a
folder of Markdown files in ``Data/knowledge_base/<name>/``, searched with :class:`MarkdownBM25Backend`. For
another kind of search (e.g. embeddings), implement :class:`RetrievalBackend`.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import bm25s

from harness.config import DATA_DIR
from harness.tools.base import QUERY_PARAMETERS, Tool

KNOWLEDGE_BASE_DIR = DATA_DIR / "knowledge_base"
#: Names accepted by ``--db``: the folders in ``Data/knowledge_base/`` (not index caches such as ``.bm25_scopes``).
KNOWLEDGE_BASES = sorted(p.name for p in KNOWLEDGE_BASE_DIR.iterdir()
                         if p.is_dir() and not p.name.startswith(".")) if KNOWLEDGE_BASE_DIR.is_dir() else []
#: Knowledge-base files that overlap with exam questions or solutions, as paths relative to ``Data/knowledge_base/``.
#: Every search leaves them out.
BLOCKLIST = DATA_DIR / "meta_harness" / "kb_blocklist.json"


def blocked_files(root: Path, kb_dir: Path = KNOWLEDGE_BASE_DIR, blocklist: Path = BLOCKLIST) -> set[Path]:
    """The blocklisted files inside knowledge base ``root``."""
    if not blocklist.exists():
        return set()
    blocked = {kb_dir / p for p in json.loads(blocklist.read_text())}
    return {p for p in blocked if p.is_relative_to(root)}


def knowledge_base(root: Path, paths: list[Path] | None = None, scope: str | None = None,
                   kb_dir: Path = KNOWLEDGE_BASE_DIR, blocklist: Path = BLOCKLIST) -> MarkdownBM25Backend:
    """Search over knowledge base ``root`` (optionally limited to ``paths``) without its blocklisted files.

    With blocked files the index is kept under the scope ``<scope>-clean`` (or ``clean``), apart from any index
    built before the blocklist applied; the name shown to the model stays ``<kb>`` or ``<kb>/<scope>``.
    """
    blocked = blocked_files(root, kb_dir, blocklist)
    if not blocked:
        return MarkdownBM25Backend(root, paths, scope=scope)
    backend = MarkdownBM25Backend(root, paths, scope=f"{scope}-clean" if scope else "clean", exclude=blocked)
    backend.name = f"{root.name}/{scope}" if scope else root.name
    return backend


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

    def __init__(self, root: Path, paths: list[Path] | None = None, scope: str | None = None,
                 exclude: set[Path] | None = None) -> None:
        """Search the Markdown files in ``root``, or only those in ``paths`` (folders or files inside ``root``).

        A search limited to ``paths`` or with files to ``exclude`` keeps its own index in
        ``root/.bm25_scopes/<scope>/``; ``scope`` names it, e.g. the course, and is required then.
        """
        if (paths is not None or exclude) and not scope:
            raise ValueError("a search limited to some paths needs a scope name for its index")
        self.root, self.paths, self.exclude = root, paths, exclude or set()
        self.name = f"{root.name}/{scope}" if scope else root.name
        self._cache = root / ".bm25_scopes" / scope if scope else root / ".bm25"
        self._retriever: bm25s.BM25 | None = None

    def _files(self) -> list[Path]:
        """The Markdown files to index, in a fixed order."""
        roots = self.paths if self.paths is not None else [self.root]
        return sorted({f for r in roots if r.exists() for f in ([r] if r.is_file() else r.rglob("*.md"))
                       if not any(part.startswith(".bm25") for part in f.relative_to(self.root).parts)
                       and f not in self.exclude})

    @classmethod
    def _lines(cls, body: str) -> Iterator[str]:
        """Yield the lines of ``body``, with lines longer than ``MAX_CHARS`` split after a sentence (or at a space)."""
        for line in body.split("\n"):
            while len(line) > cls.MAX_CHARS:
                window = line[:cls.MAX_CHARS]
                cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
                space = window.rfind(" ")
                cut = cut + 1 if cut > cls.MAX_CHARS // 2 else (space if space > 0 else cls.MAX_CHARS)
                yield line[:cut].strip()
                line = line[cut:].strip()
            yield line

    #: LaTeX commands (``\\frac``, ``\\alpha``) and sub/superscript markers. They are not words, and in a corpus that
    #: is mostly prose they are rare enough to outweigh the real terms of a query that contains a formula.
    _NOT_WORDS = re.compile(r"\\[A-Za-z]+|[_^{}]")

    def _tokens(self, texts: list[str], **kwargs):
        texts = [self._NOT_WORDS.sub(" ", text) for text in texts]
        return bm25s.tokenize(texts, stopwords=self.STOPWORDS, show_progress=False, **kwargs)

    def _passages(self, path: Path) -> Iterator[tuple[str, dict[str, str]]]:
        """Yield (text to index, passage) for each passage of one Markdown file."""
        text = path.read_text(encoding="utf-8")
        title = text.split("\n", 1)[0].removeprefix("# ").strip() if text.startswith("# ") else path.stem
        parts = re.split(r"(?m)^#{2,6} (.+)$", text)  # [lead, heading, body, heading, body, ...]
        for heading, body in [("", parts[0]), *zip(parts[1::2], parts[2::2])]:
            source = path.relative_to(self.root).as_posix() + (f"#{heading.strip()}" if heading else "")
            chunks = [""]
            for line in self._lines(re.sub(r"^# .*\n", "", body).strip()):
                if chunks[-1] and len(chunks[-1]) + len(line) > self.MAX_CHARS:
                    chunks.append("")
                chunks[-1] = f"{chunks[-1]}\n{line}".strip()
            for chunk in (c[:self.MAX_CHARS] for c in chunks if len(c) >= 80):
                yield f"{title} {heading} " * 2 + chunk, {"source": source, "text": chunk}

    def search(self, query: str, k: int = 5) -> list[Document]:
        if self._retriever is None:
            if not self._cache.exists():
                items = [item for path in self._files() for item in self._passages(path)]
                if not items:
                    raise FileNotFoundError(f"knowledge base {self.name!r} has no Markdown files: {self.root}")
                retriever = bm25s.BM25()
                retriever.index(self._tokens([index_text for index_text, _ in items]), show_progress=False)
                retriever.save(self._cache, corpus=[passage for _, passage in items])
            self._retriever = bm25s.BM25.load(self._cache, load_corpus=True, mmap=True)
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
            "formulas, constants and facts before answering. Passages are in English and German; "
            "search with the keywords you expect in the material (try both languages if a search finds little)."
        ),
        parameters=QUERY_PARAMETERS,
        func=search_knowledge_base,
    )
