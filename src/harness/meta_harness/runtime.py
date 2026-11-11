"""What a candidate harness gets to work with, and the process that runs one candidate on one exam.

A candidate is a Python file defining ``answer_exam(exam, llm, kb) -> str``:

- ``exam``: :class:`Exam` (``name``, ``paper``: the question paper as text, ``questions``: the top-level
  questions ``[{"label", "start"}]``, possibly empty).
- ``llm``: :class:`BudgetedLLM`, the student model. ``llm(messages, **options)`` returns a :class:`Reply`;
  ``llm.many([messages, ...], **options)`` sends several requests at once. At most ``MAX_CALLS`` calls per exam,
  each reply limited to ``REPLY_SECONDS`` (then the model is asked for its final answer at once).
- ``kb``: :class:`KnowledgeBase`, BM25 search over the Markdown knowledge bases: ``kb.search(query, db, k)``.

The returned text is graded as the student's answer. Every call is recorded in a trace for the proposer.

    python -m harness.meta_harness.runtime CANDIDATE.py EXAM_NAME MODEL OUT_DIR
"""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from harness.agent import NO_THINKING
from harness.config import DATA_DIR, Settings
from harness.exam_format import question_index, question_paper
from harness.exams import EXAMS_DIR
from harness.llm import LLMClient
from harness.prompts import TIME_UP_PROMPT
from harness.tools.retrieval import KNOWLEDGE_BASE_DIR, KNOWLEDGE_BASES, MarkdownBM25Backend

#: Model calls allowed per exam (forced final answers after a time limit count too).
MAX_CALLS = 24
#: Seconds one reply may stream.
REPLY_SECONDS = 300
#: Knowledge-base searches allowed per exam.
MAX_SEARCHES = 60
#: Requests ``llm.many`` sends at once.
PARALLEL = 4
#: Knowledge-base files that share text with an exam (``db/relative/path.md``), never returned by searches.
BLOCKLIST = DATA_DIR / "meta_harness" / "kb_blocklist.json"
#: Options a candidate may pass to the model.
OPTIONS = {"temperature", "top_p", "max_tokens", "tools", "tool_choice"}


class BudgetExceeded(RuntimeError):
    """Raised when a candidate makes more model calls or searches than allowed."""


@dataclass
class Exam:
    """One exam as the student sees it."""

    name: str
    paper: str
    questions: list[dict[str, str]]


@dataclass
class Reply:
    """A model reply: its text, its hidden reasoning (if any), how it ended, and any tool calls."""

    content: str
    reasoning: str = ""
    finish_reason: str | None = None
    tool_calls: list[dict[str, str]] = field(default_factory=list)
    forced: bool = False


class BudgetedLLM:
    """The student model with a call budget; every call is appended to ``trace``."""

    def __init__(self, client: LLMClient, trace: list[dict[str, Any]], max_calls: int = MAX_CALLS) -> None:
        self._client = client
        self._trace = trace
        self._lock = threading.Lock()
        self.max_calls = max_calls
        self.calls = 0

    @property
    def calls_left(self) -> int:
        """Model calls still allowed for this exam."""
        return self.max_calls - self.calls

    def _take_call(self) -> None:
        with self._lock:
            if self.calls >= self.max_calls:
                raise BudgetExceeded(f"more than {self.max_calls} model calls")
            self.calls += 1

    def __call__(self, messages: list[dict[str, Any]], **options: Any) -> Reply:
        """Send one chat request (OpenAI message format) and return the reply."""
        unknown = set(options) - OPTIONS
        if unknown:
            raise ValueError(f"unsupported options {sorted(unknown)}; allowed: {sorted(OPTIONS)}")
        self._take_call()
        start = time.monotonic()
        choice = self._client.complete(messages, **options)
        reply = _reply(choice)
        if choice.finish_reason == "time_limit":  # out of time: ask for the final answer at once
            so_far = "\n\n".join(p for p in (reply.reasoning, reply.content) if p.strip()) or "(nothing yet)"
            follow_up = [*messages, {"role": "assistant", "content": reply.content},
                         {"role": "user", "content": TIME_UP_PROMPT.format(so_far=so_far)}]
            self._take_call()
            reply = _reply(self._client.complete(follow_up, **NO_THINKING))
            reply.forced = True
        with self._lock:
            self._trace.append({"type": "llm", "messages": messages, "options": options, **asdict(reply),
                                "seconds": round(time.monotonic() - start, 1)})
        return reply

    def many(self, requests: list[list[dict[str, Any]]], **options: Any) -> list[Reply]:
        """Send several requests at once (``PARALLEL`` at a time); replies come back in order."""
        with ThreadPoolExecutor(PARALLEL) as pool:
            return list(pool.map(lambda messages: self(messages, **options), requests))


def _reply(choice: Any) -> Reply:
    message = choice.message
    calls = [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
             for c in message.tool_calls or []]
    return Reply(content=message.content or "", reasoning=(message.model_extra or {}).get("reasoning") or "",
                 finish_reason=choice.finish_reason, tool_calls=calls)


class KnowledgeBase:
    """BM25 search over the knowledge bases in ``Data/knowledge_base`` (see :mod:`harness.tools.retrieval`)."""

    databases = tuple(KNOWLEDGE_BASES)

    def __init__(self, trace: list[dict[str, Any]], max_searches: int = MAX_SEARCHES) -> None:
        self._trace = trace
        self._backends: dict[str, MarkdownBM25Backend] = {}
        self._lock = threading.Lock()
        self.max_searches = max_searches
        self.searches = 0
        self._blocked = set(json.loads(BLOCKLIST.read_text())) if BLOCKLIST.exists() else set()

    def search(self, query: str, db: str = "wikipedia", k: int = 5) -> list[dict[str, str]]:
        """The ``k`` best passages for ``query``: ``[{"source", "text"}]`` (source: file and section)."""
        if db not in self.databases:
            raise ValueError(f"unknown knowledge base {db!r}; available: {list(self.databases)}")
        with self._lock:
            if self.searches >= self.max_searches:
                raise BudgetExceeded(f"more than {self.max_searches} searches")
            self.searches += 1
            if db not in self._backends:
                self._backends[db] = MarkdownBM25Backend(KNOWLEDGE_BASE_DIR / db)
        k = min(k, 10)
        docs = self._backends[db].search(query, k=k + 10)
        found = [{"source": d.source, "text": d.text} for d in docs
                 if f"{db}/{d.source.split('#')[0]}" not in self._blocked][:k]
        with self._lock:
            self._trace.append({"type": "search", "db": db, "query": query, "k": k,
                                "sources": [d["source"] for d in found]})
        return found


def load_exam(name: str) -> Exam:
    """The question paper and question list of ``Data/exams/<name>``."""
    exam_dir = EXAMS_DIR / name
    return Exam(name=name, paper=question_paper(exam_dir), questions=question_index(exam_dir))


def run(candidate: Path, exam_name: str, model: str, out_dir: Path) -> None:
    """Run ``candidate`` on one exam; write ``answer.md`` and ``trace.json`` (calls, timing, any error)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    trace: list[dict[str, Any]] = []
    llm = BudgetedLLM(LLMClient(Settings.from_env(), model, reply_seconds=REPLY_SECONDS), trace)
    kb = KnowledgeBase(trace)
    start, answer, error = time.monotonic(), "", None
    try:
        spec = importlib.util.spec_from_file_location("candidate_harness", candidate)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        answer = module.answer_exam(load_exam(exam_name), llm, kb)
        if not isinstance(answer, str):
            raise TypeError(f"answer_exam returned {type(answer).__name__}, not str")
    except Exception:  # noqa: BLE001 -- recorded for the proposer; the answer counts as empty
        error = traceback.format_exc(limit=8)
    (out_dir / "answer.md").write_text(answer, encoding="utf-8")
    (out_dir / "trace.json").write_text(json.dumps({
        "exam": exam_name, "model": model, "seconds": round(time.monotonic() - start, 1),
        "calls": llm.calls, "searches": kb.searches, "answer_chars": len(answer), "error": error,
        "events": trace}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]))
