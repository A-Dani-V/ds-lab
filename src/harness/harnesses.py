"""Harness types: what a student model gets besides the exam paper.

A :class:`Harness` combines four independent settings, so every type below is one ``harness take`` option and
they can be mixed:

========================  ==========================================================================================
closed book (default)     the exam paper and the instructions only (run ``baseline``)
``--db study``            agentic RAG: a ``search_knowledge_base`` tool over the whole knowledge base; the model
                          decides when and what to search (needs a model with tool calling)
``--scope course``        course-scoped RAG: the search covers only the exam's own course
                          (``study/<course>/``) and the other universities' material its ``RELATED.md`` links to
``--retrieval prefetch``  pre-retrieval: the harness searches once per page of the paper (or per question) and puts
                          the passages in the prompt; no tool calls, so it works for any model and costs one
                          request per exam
``--briefing``            course briefing: the course's catalogue entry (``course/COURSE.md``: content, literature,
                          exam mode) goes in the prompt
========================  ==========================================================================================

The course of an exam comes from its folder name, ``erfa_<course>_<id>``.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from harness.exam_format import query_chunks
from harness.knowledge_base import STUDY_COLLECTION
from harness.tools import build_registry
from harness.tools.base import ToolRegistry
from harness.tools.retrieval import (
    KNOWLEDGE_BASE_DIR,
    Document,
    RetrievalBackend,
    format_documents,
    knowledge_base,
    make_retrieval_tool,
)
from harness.tools.web_search import make_web_search_tool

#: Passages put in the prompt per searched page (``--retrieval prefetch``), and at most this much text in all.
PREFETCH_PER_QUERY = 3
PREFETCH_MAX_CHARS = 30_000
#: The catalogue entry is cut off after this many characters (``--briefing``).
BRIEFING_MAX_CHARS = 8_000

REFERENCE_HEADER = """\
--- REFERENCE MATERIAL ---
Passages from lecture material, student summaries and textbooks, found by searching for each part of the \
exam. They may be incomplete or off-topic: use them where they help, rely on your own knowledge otherwise, and \
cite a passage you use by its number, e.g. [3].

"""
#: Agentic RAG: without this, models that feel sure of themselves answer the whole paper without one search.
SEARCH_HINT = """\
--- COURSE MATERIAL ---
You can search {scope} with the search_knowledge_base tool: lecture scripts, student summaries and textbooks. \
Exams test the course's own definitions, notation and numbers, so before answering, search for the key terms of \
each question (one search per topic; German and English). Then answer every part.

"""
BRIEFING_HEADER = """\
--- COURSE INFORMATION ---
The exam below is from this ETH course (catalogue entry). Answer at the level and with the methods of this course.

"""


def exam_course(exam_dir: Path) -> str:
    """Return the course of an exam folder: ``erfa_mathematikiii_0_pifr77kc`` -> ``mathematikiii_0``."""
    return exam_dir.name.removeprefix("erfa_").rsplit("_", 1)[0]


def course_paths(kb_root: Path, course: str, collection: Path = STUDY_COLLECTION) -> list[Path]:
    """Return the knowledge-base folders for one course: its own folder and the related material it links to.

    The links are the ``../_related/<path>/...`` entries in the collection's ``<course>/RELATED.md``.
    """
    related = collection / course / "RELATED.md"
    links = re.findall(r"\(\.\./(_related/[^)#]+)\)", related.read_text(encoding="utf-8")) if related.exists() else []
    folders = {Path(link).parent if Path(link).suffix else Path(link) for link in links}
    return [kb_root / course, *(kb_root / f for f in sorted(folders))]


@dataclass(frozen=True)
class Harness:
    """What a student model gets besides the exam paper. The default is closed book.

    Attributes:
        db: Knowledge base in ``Data/knowledge_base/`` to search, or ``None`` for no retrieval.
        scope: ``"all"`` searches the whole knowledge base, ``"course"`` only the exam's course (see
            :func:`course_paths`).
        retrieval: ``"tool"`` gives the model a search tool, ``"prefetch"`` puts search results in the prompt.
        briefing: Put the course's catalogue entry in the prompt.
        web: Give the model the ``web_search`` tool (a placeholder for now).
    """

    db: str | None = None
    scope: Literal["all", "course"] = "all"
    retrieval: Literal["tool", "prefetch"] = "tool"
    briefing: bool = False
    web: bool = False

    def __post_init__(self) -> None:
        if not self.db and (self.scope != "all" or self.retrieval != "tool"):
            raise ValueError("--scope and --retrieval need a knowledge base (--db)")

    def run_name(self, prompt: str = "default", per_question: bool = False) -> str:
        """The answer folder for this harness, e.g. ``baseline``, ``study``, ``study+course+prefetch+briefing``."""
        parts = [self.db, "course" if self.scope == "course" else None,
                 "prefetch" if self.retrieval == "prefetch" else None, "briefing" if self.briefing else None,
                 "web" if self.web else None, "per-question" if per_question else None,
                 None if prompt == "default" else prompt]
        return "+".join(filter(None, parts)) or "baseline"

    def settings(self) -> dict:
        """The settings, for the answer record."""
        return asdict(self)

    def backend(self, exam_dir: Path, kb_dir: Path = KNOWLEDGE_BASE_DIR,
                collection: Path = STUDY_COLLECTION) -> RetrievalBackend | None:
        """The search backend for one exam, or ``None`` without ``db``."""
        if not self.db:
            return None
        root = kb_dir / self.db
        if self.scope == "course":
            course = exam_course(exam_dir)
            paths = course_paths(root, course, collection)
            if not paths[0].is_dir():
                raise FileNotFoundError(f"knowledge base {self.db!r} has no folder for course {course!r}")
            return knowledge_base(root, paths, scope=course, kb_dir=kb_dir)
        return knowledge_base(root, kb_dir=kb_dir)

    def tools(self, backend: RetrievalBackend | None) -> ToolRegistry:
        """The tools the model may call: search (if ``retrieval`` is ``"tool"``) and web search."""
        if backend is None or self.retrieval != "tool":
            return build_registry(None, self.web)
        return ToolRegistry([make_retrieval_tool(backend), *([make_web_search_tool()] if self.web else [])])

    def context(self, exam_dir: Path, text: str, backend: RetrievalBackend | None,
                collection: Path = STUDY_COLLECTION) -> str:
        """Material put in front of the instructions for ``text`` (the paper, or one question); may be empty."""
        blocks = []
        if self.briefing:
            entry = collection / exam_course(exam_dir) / "course" / "COURSE.md"
            if entry.exists():
                blocks.append(BRIEFING_HEADER + entry.read_text(encoding="utf-8")[:BRIEFING_MAX_CHARS].strip())
        if backend is not None and self.retrieval == "tool":
            scope = "this course's material" if self.scope == "course" else "the material of all courses"
            blocks.append(SEARCH_HINT.format(scope=scope).strip())
        if backend is not None and self.retrieval == "prefetch":
            docs = prefetch(backend, query_chunks(text))
            if docs:
                blocks.append(REFERENCE_HEADER + format_documents(docs))
        return "".join(f"{block}\n\n" for block in blocks)


def prefetch(backend: RetrievalBackend, queries: list[str], per_query: int = PREFETCH_PER_QUERY,
             max_chars: int = PREFETCH_MAX_CHARS) -> list[Document]:
    """Search for every query and return the passages found, without duplicates, up to ``max_chars`` of text.

    Results are taken round-robin (every query's best passage first, then every second best, ...), so each part
    of the paper gets some material before the budget runs out.
    """
    results = [backend.search(query, k=per_query) for query in queries]
    docs, seen, used = [], set(), 0
    for rank in range(per_query):
        for found in results:
            if rank < len(found) and (found[rank].source, found[rank].text) not in seen:
                doc = found[rank]
                if used + len(doc.text) > max_chars:
                    return docs
                seen.add((doc.source, doc.text))
                docs.append(doc)
                used += len(doc.text)
    return docs
