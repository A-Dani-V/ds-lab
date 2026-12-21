"""Run a harness program: a Python file with ``answer_exam(exam, llm, kb) -> str`` that decides how an exam is put
to the student model.

Every harness compared here (baseline, RAG, tool calling, and those the model writes itself in
:mod:`harness.programs.meta`) is such a file, run through the same API and limits, so their scores compare:

- ``exam``: ``name``, ``paper`` (the clean text version of the paper, ``exam.txt``: ``--- p. N ---`` page markers,
  formulas in LaTeX, figures as ``[Figure, p. N: ...]`` descriptions), ``pages`` (the paper as content parts for a
  user message; with ``INPUT = "text"`` that is one text part, the paper), ``questions``
  (``[{"label", "start"}]``, may be empty).
- ``llm(messages, **options)``: one chat request; returns a :class:`Reply`. Options: ``temperature``, ``top_p``,
  ``max_tokens``, ``tools``, ``tool_choice``, ``thinking`` (False switches the model's thinking off).
  ``llm.many([messages, ...], **options)`` sends several at once (4 in parallel). ``llm.calls_left``.
- ``kb.search(query, db="course", k=5)``: BM25 search, ``[{"source", "text"}]``; ``db`` is ``course`` (the exam's
  own course in the study collection: lecture scripts, student summaries, course page, and the related material of
  other universities it links to), ``study`` (all courses), ``course_material``, ``intechopen``, ``wikipedia`` or
  ``all`` (the last three together). Files that overlap with exams are excluded. ``kb.calculate(expr)``
  evaluates arithmetic (``+ - * / ** ( )``, ``sqrt``, ``exp``, ``log``, ``sin``, ``pi``, ``e``...) safely.

Limits per exam: ``MAX_CALLS`` model calls, ``MAX_SEARCHES`` searches, ``TIME_LIMIT`` seconds. Exceeding one
raises :class:`LimitExceeded` inside the program; a crash or an exceeded limit scores 0.
"""

from __future__ import annotations

import ast
import copy
import json
import math
import operator
import re
import threading
import time
import traceback
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import openai

from harness.config import DATA_DIR
from harness.exam_format import (
    pdf_content,
    pdf_pages,
    question_index,
    question_paper,
    without_images,
)
from harness.llm import LLMClient
from harness.tools.retrieval import (
    KNOWLEDGE_BASE_DIR,
    MarkdownBM25Backend,
    knowledge_base,
)

MAX_CALLS = 24
#: A request that fails with a server error or a dropped stream is sent again this often, after RETRY_WAIT s, then
#: twice as long each time (30 s, 1, 2, 4 min): the API's failures come in bursts of a minute or more.
SERVER_RETRIES = 4
RETRY_WAIT = 30
MAX_SEARCHES = 60
TIME_LIMIT = 40 * 60
#: Knowledge bases a program may search besides ``course`` (the exam's course in ``study``); "all" is the last three.
DATABASES = ("study", "course_material", "intechopen", "wikipedia")
ALL_DATABASES = ("course_material", "intechopen", "wikipedia")
#: What ``exam.paper`` and ``exam.pages`` hold: "text" (exam.txt only) or "pdf" (the PDF's text layer and images).
INPUT = "text"
#: Knowledge-base files that overlap with exam content (relative to Data/knowledge_base), left out of every search.
BLOCKLIST = DATA_DIR / "meta_harness" / "kb_blocklist.json"
#: Modules a program may import; ``harness.prompts`` too (``from harness.prompts import ...``).
ALLOWED_IMPORTS = {"collections", "concurrent", "concurrent.futures", "dataclasses", "difflib", "functools",
                   "itertools", "json", "math", "random", "re", "statistics", "string", "textwrap", "typing",
                   "unicodedata", "harness.prompts"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "getattr", "setattr", "delattr", "globals", "locals", "vars",
                   "__import__", "input", "breakpoint", "memoryview"}


class LimitExceeded(RuntimeError):
    """A program used more calls, searches or time than allowed."""


def check_code(code: str) -> list[str]:
    """Return the rule violations of a program's source (empty if it may run)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as err:
        return [f"syntax error: {err}"]
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            problems += [f"import {a.name} is not allowed" for a in node.names if a.name not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.ImportFrom) and (node.module or "") not in ALLOWED_IMPORTS:
            problems.append(f"from {node.module} import ... is not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"{node.id} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            problems.append(f"attribute {node.attr} is not allowed")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "answer_exam" for n in tree.body):
        problems.append("no top-level function answer_exam(exam, llm, kb)")
    return problems


def load_program(path: Path) -> types.ModuleType:
    """Check and load a program file as a module."""
    code = path.read_text(encoding="utf-8")
    if problems := check_code(code):
        raise ValueError(f"{path}: " + "; ".join(problems))
    module = types.ModuleType(f"harness_program_{path.parent.name}_{path.stem}")
    exec(compile(code, str(path), "exec"), module.__dict__)  # noqa: S102 -- checked above
    return module


@dataclass
class Exam:
    """What a program sees of an exam."""

    name: str
    directory: Path

    @cached_property
    def paper(self) -> str:
        if INPUT == "text":
            return question_paper(self.directory)
        pdf = self.directory / "Questions" / "exam.pdf"
        return "\n".join(f"--- PDF p. {n} ---\n{text}" for n, text in enumerate(pdf_pages(pdf), start=1))

    @cached_property
    def pages(self) -> list[dict[str, Any]]:
        if INPUT == "text":
            return [{"type": "text", "text": self.paper}]
        return pdf_content(self.directory, "")[1:]

    @cached_property
    def questions(self) -> list[dict[str, str]]:
        return question_index(self.directory)


@dataclass
class Reply:
    """A model reply as programs see it."""

    content: str
    reasoning: str
    finish_reason: str | None
    tool_calls: list[dict[str, str]]  # [{"id", "name", "arguments"}]
    seconds: float

    @property
    def message(self) -> dict[str, Any]:
        """The reply as an assistant message, to append to the conversation (tool calls included)."""
        msg: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"]}}
                                 for c in self.tool_calls]
        return msg


@dataclass
class Trace:
    """Everything a program did on one exam, saved with its answer."""

    calls: list[dict[str, Any]] = field(default_factory=list)
    searches: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


class LLM:
    """The ``llm`` a program gets: one model, counted calls, a deadline, every call traced."""

    OPTIONS = frozenset({"temperature", "top_p", "max_tokens", "tools", "tool_choice"})

    def __init__(self, client: LLMClient, trace: Trace, deadline: float, max_calls: int = MAX_CALLS) -> None:
        self.client, self.trace, self.deadline, self.max_calls = client, trace, deadline, max_calls
        self.model = client.model
        self._used = 0

    @property
    def calls_left(self) -> int:
        return self.max_calls - self._used

    def __call__(self, messages: list[dict[str, Any]], thinking: bool | None = None, **options: Any) -> Reply:
        unknown = set(options) - self.OPTIONS
        if unknown:
            raise ValueError(f"unknown options {sorted(unknown)}; allowed: {sorted(self.OPTIONS)} and thinking")
        with self.trace.lock:
            if self._used >= self.max_calls:
                raise LimitExceeded(f"more than {self.max_calls} model calls")
            self._used += 1
        if time.monotonic() > self.deadline:
            raise LimitExceeded("time limit reached")
        kwargs = dict(options)
        if thinking is False:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
        client = copy.copy(self.client)  # a client per call, so parallel calls keep their own usage and reasoning
        started = time.monotonic()
        for attempt in range(SERVER_RETRIES + 1):
            try:
                choice = client.complete(messages, **kwargs)
                cut = choice.finish_reason is None and not choice.message.content and not choice.message.tool_calls
                # A stream that stopped mid-thought with no finish reason is a cut connection, not a reply. If it
                # happens on every try, the empty reply goes to the program as it is.
                if cut and attempt < SERVER_RETRIES and time.monotonic() + RETRY_WAIT * 2 ** attempt <= self.deadline:
                    raise RuntimeError("the stream was cut before the model wrote any answer")
                break
            except (openai.InternalServerError, openai.APIConnectionError, RuntimeError) as err:
                # Server errors and dropped streams are the API's fault, not the harness's: try again.
                wait = RETRY_WAIT * 2 ** attempt
                if attempt == SERVER_RETRIES or time.monotonic() + wait > self.deadline:
                    raise
                print(f"  server error, retrying in {wait} s: {type(err).__name__}: {str(err)[:100]}", flush=True)
                time.sleep(wait)
        reply = Reply(content=choice.message.content or "", reasoning=getattr(client, "last_reasoning", ""),
                      finish_reason=choice.finish_reason, seconds=round(time.monotonic() - started, 1),
                      tool_calls=[{"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
                                  for c in choice.message.tool_calls or []])
        with self.trace.lock:
            self.trace.calls.append({"messages": without_images(messages), "options": {
                k: v for k, v in options.items() if k != "tools"} | {"tools": [t["function"]["name"] for t in
                                                                     options.get("tools") or []],
                                                            "thinking": thinking},
                "content": reply.content, "reasoning": reply.reasoning, "tool_calls": reply.tool_calls,
                "finish_reason": reply.finish_reason, "seconds": reply.seconds,
                "usage": getattr(client, "last_usage", None) or {}})
        return reply

    def many(self, conversations: list[list[dict[str, Any]]], **options: Any) -> list[Reply]:
        with ThreadPoolExecutor(4) as pool:
            return list(pool.map(lambda m: self(m, **options), conversations))


_backends: dict[str, MarkdownBM25Backend] = {}
_backends_lock = threading.Lock()


def backend(db: str, exam_dir: Path | None = None) -> MarkdownBM25Backend:
    """The search over knowledge base ``db`` (``course``: the exam's course in ``study``; ``all``: the three older
    bases) without the blocklisted files; built once, then cached."""
    from harness.harnesses import STUDY_COLLECTION, course_paths, exam_course
    if db == "course":
        course = exam_course(exam_dir)
        db = f"course:{course}"
        with _backends_lock:
            if db not in _backends:
                root = KNOWLEDGE_BASE_DIR / "study"
                _backends[db] = knowledge_base(root, course_paths(root, course, STUDY_COLLECTION), scope=course)
            return _backends[db]
    if db == "study":
        with _backends_lock:
            if db not in _backends:
                _backends[db] = knowledge_base(KNOWLEDGE_BASE_DIR / "study")
            return _backends[db]
    with _backends_lock:
        if db not in _backends:
            blocked = {KNOWLEDGE_BASE_DIR / p for p in json.loads(BLOCKLIST.read_text())} if BLOCKLIST.exists() else set()
            paths = [KNOWLEDGE_BASE_DIR / d for d in (ALL_DATABASES if db == "all" else (db,))]
            _backends[db] = MarkdownBM25Backend(KNOWLEDGE_BASE_DIR, paths, scope=f"{db}-clean", exclude=blocked)
        return _backends[db]


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {name: getattr(math, name) for name in ("sqrt", "exp", "log", "log10", "log2", "sin", "cos", "tan", "asin",
                                                  "acos", "atan", "atan2", "sinh", "cosh", "tanh", "degrees",
                                                  "radians", "floor", "ceil", "factorial", "hypot")} | {"abs": abs}
_CONSTS = {"pi": math.pi, "e": math.e}


def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression without running code; ``^`` is read as a power."""
    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*(ev(a) for a in node.args))
        raise ValueError(f"unsupported expression: {ast.dump(node)[:60]}")
    try:
        return f"{ev(ast.parse(expression.replace('^', '**'), mode='eval').body):.10g}"
    except Exception as err:  # noqa: BLE001
        return f"error: {err}"


class Toolbox:
    """The ``kb`` a program gets: knowledge-base search (counted, traced) and a calculator."""

    def __init__(self, trace: Trace, deadline: float, max_searches: int = MAX_SEARCHES,
                 exam_dir: Path | None = None) -> None:
        self.trace, self.deadline, self.max_searches, self.exam_dir = trace, deadline, max_searches, exam_dir

    def search(self, query: str, db: str = "course", k: int = 5) -> list[dict[str, str]]:
        if db not in ("course", *DATABASES, "all"):
            raise ValueError(f"unknown db {db!r}; use one of {['course', *DATABASES, 'all']}")
        with self.trace.lock:
            if len(self.trace.searches) >= self.max_searches:
                raise LimitExceeded(f"more than {self.max_searches} searches")
            self.trace.searches.append({"query": query, "db": db, "k": k})
        if time.monotonic() > self.deadline:
            raise LimitExceeded("time limit reached")
        docs = [{"source": d.source, "text": d.text} for d in backend(db, self.exam_dir).search(query, k=min(k, 10))]
        self.trace.searches[-1]["sources"] = [d["source"] for d in docs]
        return docs

    @staticmethod
    def calculate(expression: str) -> str:
        return calculate(expression)


def run_program(path: Path, client: LLMClient, exam_dir: Path) -> dict[str, Any]:
    """Run the program at ``path`` on one exam and return the answer record (``answer`` empty on failure)."""
    trace = Trace()
    started = time.monotonic()
    deadline = started + TIME_LIMIT
    record: dict[str, Any] = {"model": client.model, "program": str(path), "exam": exam_dir.name}
    try:
        module = load_program(path)
        answer = module.answer_exam(Exam(exam_dir.name, exam_dir), LLM(client, trace, deadline),
                                    Toolbox(trace, deadline, exam_dir=exam_dir))
        if not isinstance(answer, str):
            raise TypeError(f"answer_exam returned {type(answer).__name__}, not str")
        record["answer"] = answer
    except Exception as err:  # noqa: BLE001 -- a crash scores 0, the trace says why
        record |= {"answer": "", "error": f"{type(err).__name__}: {err}",
                   "traceback": traceback.format_exc()[-3000:]}
    usage: dict[str, int] = {}
    for call in trace.calls:
        for key, value in call["usage"].items():
            if isinstance(value, int):
                usage[key] = usage.get(key, 0) + value
    return record | {"seconds": round(time.monotonic() - started, 1), "calls": len(trace.calls),
                     "searches": len(trace.searches), "usage": usage,
                     "trace": {"calls": trace.calls, "searches": trace.searches}}


def program_text(name: str) -> str:
    """The source of a built-in program (``baseline``, ``rag``, ``tools``)."""
    return (Path(__file__).parent / f"{name}.py").read_text(encoding="utf-8")


def label(text: str) -> str:
    """A file-name-safe version of ``text``."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._-")
