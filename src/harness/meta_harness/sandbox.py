"""Checks a candidate must pass before it is run: allowed imports and names only, and no copied exam text.

The code is written by a model and runs on this machine, so it may only import a few standard modules and
names from ``harness.prompts``, and may not touch files, processes, the network or Python internals (no
``open``, ``exec``, ``__import__``, private or dunder attributes, ...). It also must not contain text copied from the exams it was tuned on
(any run of ``NGRAM`` words shared with a search exam's paper or rubric), which would be overfitting.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from harness.exam_format import paged_text, question_paper
from harness.exams import EXAMS_DIR

ALLOWED_IMPORTS = frozenset({
    "re", "json", "math", "collections", "itertools", "functools", "textwrap", "string", "dataclasses", "typing",
    "statistics", "random", "difflib", "unicodedata", "concurrent.futures", "__future__",
})
#: Modules that may only be used as ``from M import name`` (``import harness.prompts`` would expose the package).
FROM_ONLY = frozenset({"harness.prompts"})
#: Attribute names that lead out of the sandbox (modules reachable from other modules, file paths).
FORBIDDEN_ATTRIBUTES = frozenset({"sys", "os", "builtins", "modules", "subprocess", "pathlib", "Path", "shutil",
                                  "io", "importlib", "socket"})
FORBIDDEN_NAMES = frozenset({
    "open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "input", "breakpoint",
    "getattr", "setattr", "delattr", "memoryview", "help", "exit", "quit",
})
#: Words in a row that may not be shared with an exam text.
NGRAM = 8


def check_code(source: str) -> list[str]:
    """Problems with a candidate's source: syntax, imports, forbidden names, a missing ``answer_exam``."""
    try:
        tree = ast.parse(source)
    except SyntaxError as err:
        return [f"syntax error: {err}"]
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            problems += [f"import {a.name} not allowed" for a in node.names if a.name not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "") not in ALLOWED_IMPORTS | FROM_ONLY:
                problems.append(f"import from {node.module} not allowed")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"name {node.id} not allowed (line {node.lineno})")
        elif isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRIBUTES):
            problems.append(f"attribute {node.attr} not allowed (line {node.lineno})")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "answer_exam" for n in tree.body):
        problems.append("no top-level function answer_exam(exam, llm, kb)")
    return sorted(set(problems))


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + NGRAM]) for i in range(len(words) - NGRAM + 1)}


class LeakCheck:
    """Finds candidates that contain ``NGRAM`` words in a row from the given exams' papers or rubrics."""

    def __init__(self, exams: list[str]) -> None:
        self._shingles: set[tuple[str, ...]] = set()
        for name in exams:
            exam_dir = EXAMS_DIR / name
            texts = [question_paper(exam_dir)]
            rubric = exam_dir / "Rubrics" / "rubric.pdf"
            if rubric.exists():
                texts.append(paged_text(rubric))
            for text in texts:
                self._shingles |= _shingles(text)

    def count(self, source: str) -> int:
        """How many ``NGRAM``-word runs of ``source`` occur in the exams (0 means clean)."""
        return len(_shingles(source) & self._shingles)


def check(candidate: Path, leaks: LeakCheck) -> list[str]:
    """All problems with the candidate file (empty means it may run)."""
    source = candidate.read_text(encoding="utf-8")
    problems = check_code(source)
    if (n := leaks.count(source)):
        problems.append(f"contains {n} runs of {NGRAM} words copied from search exams (overfitting)")
    return problems
