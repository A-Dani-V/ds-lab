"""Tests for the harness-program runner, the built-in programs and the meta-search helpers (offline)."""

from __future__ import annotations

import json
import shutil

from fakes import MINIMAL_EXAM, FakeLLM, reply
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageToolCall

from harness.programs import meta, runtime
from harness.tools.retrieval import Document

PROGRAMS = runtime.Path(runtime.__file__).parent


PAPER = ("--- p. 1 ---\n1(a) What is the SI unit of speed, and how is it derived?\n\n"
         "--- p. 2 ---\n1(b) A car drives 120 km in 1.5 h. What is its mean speed?")


def exam_dir(tmp_path):
    (tmp_path / "Questions").mkdir()
    shutil.copy(MINIMAL_EXAM / "Rubrics" / "rubric.pdf", tmp_path / "Questions" / "exam.pdf")
    (tmp_path / "Questions" / "exam.txt").write_text(PAPER, encoding="utf-8")
    return tmp_path


class FakeKB:
    """Stands in for the BM25 backends."""

    def __init__(self):
        self.queries = []

    def search(self, query, k=5):
        self.queries.append(query)
        return [Document(text=f"passage about {query[:20]}", source="wikipedia/x.md")][:k]


def test_check_code_enforces_the_rules():
    assert runtime.check_code("def answer_exam(exam, llm, kb):\n    return ''") == []
    assert runtime.check_code("import os\ndef answer_exam(exam, llm, kb):\n    return ''")
    assert runtime.check_code("def answer_exam(exam, llm, kb):\n    return open('x').read()")
    assert runtime.check_code("def answer_exam(exam, llm, kb):\n    return exam.__class__")
    assert runtime.check_code("def other():\n    pass")
    for name in ("baseline", "rag", "tools"):
        assert runtime.check_code(runtime.program_text(name)) == [], name


def test_calculate_is_safe_arithmetic():
    assert runtime.calculate("2^10 + sqrt(16)") == "1028"
    assert runtime.calculate("6.674e-11*5.97e24/(6.371e6)**2").startswith("9.81")
    assert runtime.calculate("__import__('os')").startswith("error")


def test_baseline_program_sends_pages_and_returns_the_reply(tmp_path):
    student = FakeLLM([reply("1(a)\nm/s")])
    record = runtime.run_program(PROGRAMS / "baseline.py", student, exam_dir(tmp_path))
    assert record["answer"] == "1(a)\nm/s" and record["calls"] == 1 and not record.get("error")
    parts = student.requests[0]["messages"][1]["content"]
    assert parts[1] == {"type": "text", "text": PAPER} and len(parts) == 2  # text input: exam.txt, no images


def test_with_pdf_input_programs_get_the_text_layer_and_page_images(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "INPUT", "pdf")
    student = FakeLLM([reply("1(a)\nm/s")])
    record = runtime.run_program(PROGRAMS / "baseline.py", student, exam_dir(tmp_path))
    parts = student.requests[0]["messages"][1]["content"]
    assert parts[1]["text"].startswith("--- PDF p. 1 ---") and parts[2]["type"] == "image_url"
    assert "base64" not in json.dumps(record["trace"])


def test_rag_program_puts_passages_before_the_paper(tmp_path, monkeypatch):
    kb = FakeKB()
    monkeypatch.setattr(runtime, "backend", lambda db, exam_dir=None: kb)
    student = FakeLLM([reply("1(a)\nm/s")])
    record = runtime.run_program(PROGRAMS / "rag.py", student, exam_dir(tmp_path))
    assert kb.queries == ["1(a) What is the SI unit of speed, and how is it derived?",
                          "1(b) A car drives 120 km in 1.5 h. What is its mean speed?"]  # one per page
    assert record["searches"] == len(kb.queries)
    assert "REFERENCE MATERIAL" in student.requests[0]["messages"][1]["content"][0]["text"]


def test_tools_program_runs_the_tools_the_model_calls(tmp_path, monkeypatch):
    kb = FakeKB()
    monkeypatch.setattr(runtime, "backend", lambda db, exam_dir=None: kb)
    call = lambda i, name, args: ChatCompletionMessageToolCall(
        id=i, type="function", function={"name": name, "arguments": json.dumps(args)})
    student = FakeLLM([ChatCompletionMessage(role="assistant", content="", tool_calls=[
        call("c1", "search_knowledge_base", {"query": "speed unit"}), call("c2", "calculate", {"expression": "3*4"})]),
        reply("1(a)\nm/s, 12")])
    record = runtime.run_program(PROGRAMS / "tools.py", student, exam_dir(tmp_path))
    assert record["answer"] == "1(a)\nm/s, 12" and record["calls"] == 2 and kb.queries == ["speed unit"]
    tool_results = [m for m in student.requests[1]["messages"] if m["role"] == "tool"]
    assert tool_results[1]["content"] == "12" and "passage about" in tool_results[0]["content"]


def test_a_crashing_program_and_the_call_limit_score_zero(tmp_path):
    program = tmp_path / "loop.py"
    program.write_text("def answer_exam(exam, llm, kb):\n    while True:\n        llm([{'role': 'user', 'content': 'x'}])\n")
    sub = tmp_path / "e"
    sub.mkdir()
    record = runtime.run_program(program, FakeLLM([reply("x")] * 30), exam_dir(sub))
    assert record["answer"] == "" and "LimitExceeded" in record["error"] and record["calls"] == runtime.MAX_CALLS


def test_copies_exam_finds_eight_shared_words():
    paper = "Explain why the adiabatic lapse rate of dry air is close to ten kelvin per kilometre."
    assert meta.copies_exam("# the adiabatic lapse rate of dry air is close to ten", [paper])
    assert meta.copies_exam("# lapse rate of dry air", [paper]) is None


def test_a_server_error_is_retried_without_counting_a_call(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "RETRY_WAIT", 0)

    class Flaky(FakeLLM):
        failures = 1

        def complete(self, messages, tools=None, **kwargs):
            if Flaky.failures:
                Flaky.failures -= 1
                raise RuntimeError("the stream ended before the model sent any reply")
            return super().complete(messages, tools, **kwargs)

    record = runtime.run_program(PROGRAMS / "baseline.py", Flaky([reply("1(a)\nm/s")]), exam_dir(tmp_path))
    assert record["answer"] == "1(a)\nm/s" and record["calls"] == 1 and not record.get("error")


def test_tools_asks_again_when_the_last_reply_is_empty(monkeypatch):
    from harness.programs import tools
    from harness.programs.runtime import Reply

    sent = []

    class FakeLLM:
        calls_left = 5

        def __call__(self, messages, thinking=None, **options):
            sent.append((options.get("tool_choice"), thinking))
            text = "" if len(sent) == 1 else "the answer"
            return Reply(content=text, reasoning="", finish_reason="stop", tool_calls=[], seconds=0.0)

    class FakeExam:
        pages = ()

    assert tools.answer_exam(FakeExam(), FakeLLM(), None) == "the answer"
    assert sent == [("auto", None), (None, False)]  # the retry is sent without tools


def test_tools_last_step_has_no_tools_and_says_so(monkeypatch):
    from harness.programs import tools
    from harness.programs.runtime import Reply
    from harness.prompts import FINAL_STEP_PROMPT

    sent = []
    search = {"id": "c", "name": "search_knowledge_base", "arguments": '{"query": "x"}'}

    class FakeLLM:
        calls_left = 50

        def __call__(self, messages, thinking=None, **options):
            sent.append(("tools" in options, messages[-1]))
            last = "tools" not in options
            return Reply(content="the answer" if last else "", reasoning="", finish_reason="stop",
                         tool_calls=[] if last else [search], seconds=0.0)

    class FakeExam:
        pages = ()

    class KB:
        def search(self, query, db, k):
            return []

    assert tools.answer_exam(FakeExam(), FakeLLM(), KB()) == "the answer"
    assert len(sent) == tools.MAX_STEPS and all(with_tools for with_tools, _ in sent[:-1])
    assert sent[-1] == (False, {"role": "user", "content": FINAL_STEP_PROMPT})


def test_a_stream_cut_before_any_answer_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "RETRY_WAIT", 0)

    class Cut(FakeLLM):
        cuts = 1

        def complete(self, messages, tools=None, **kwargs):
            choice = super().complete(messages, tools, **kwargs)
            if Cut.cuts:
                Cut.cuts -= 1
                choice.finish_reason, choice.message.content = None, ""
            return choice

    record = runtime.run_program(PROGRAMS / "baseline.py", Cut([reply("x"), reply("1(a)\nm/s")]), exam_dir(tmp_path))
    assert record["answer"] == "1(a)\nm/s" and record["calls"] == 1
