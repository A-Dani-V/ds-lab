"""Tests for the harness search: the candidate checks and the budgeted model the candidates get."""

from __future__ import annotations

import pytest
from fakes import FakeLLM, reply

from harness.meta_harness import runtime, sandbox
from harness.meta_harness.seeds import per_question


def test_check_code_accepts_a_plain_candidate():
    source = "import re\nfrom harness.prompts import EXAM_SYSTEM_PROMPT\n\ndef answer_exam(exam, llm, kb):\n    return ''\n"
    assert sandbox.check_code(source) == []


@pytest.mark.parametrize("source, problem", [
    ("import os\ndef answer_exam(e, l, k): pass", "import os not allowed"),
    ("import harness.prompts\ndef answer_exam(e, l, k): pass", "import harness.prompts not allowed"),
    ("def answer_exam(e, l, k): return open('x').read()", "name open not allowed"),
    ("import typing\ndef answer_exam(e, l, k): return typing.sys", "attribute sys not allowed"),
    ("def answer_exam(e, l, k): return l._client", "attribute _client not allowed"),
    ("def answer(e, l, k): pass", "no top-level function answer_exam"),
])
def test_check_code_rejects_escapes(source, problem):
    assert any(p.startswith(problem) for p in sandbox.check_code(source))


def test_budgeted_llm_counts_calls_and_records_them():
    trace = []
    llm = runtime.BudgetedLLM(FakeLLM([reply("a"), reply("b")]), trace, max_calls=2)
    assert [r.content for r in llm.many([[{"role": "user", "content": "1"}], [{"role": "user", "content": "2"}]])] \
        == ["a", "b"]
    assert llm.calls_left == 0 and len(trace) == 2
    with pytest.raises(runtime.BudgetExceeded):
        llm([{"role": "user", "content": "3"}])


def test_budgeted_llm_rejects_unknown_options():
    llm = runtime.BudgetedLLM(FakeLLM([]), [])
    with pytest.raises(ValueError, match="unsupported options"):
        llm([{"role": "user", "content": "x"}], extra_body={})


def test_per_question_seed_asks_each_question_and_joins_the_answers():
    exam = runtime.Exam(name="toy", paper="1. Which unit? 2. Name a mineral.",
                        questions=[{"label": "1", "start": "Which unit?"}, {"label": "2", "start": "Name a mineral."}])
    llm = runtime.BudgetedLLM(FakeLLM([reply("1\nm/s"), reply("2\nQuartz")]), [])
    assert per_question.answer_exam(exam, llm, kb=None) == "1\nm/s\n\n2\nQuartz"
