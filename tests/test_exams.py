"""Tests for taking an exam and grading the answers (fake models, no network)."""

import json
import os
import shutil

from fakes import MINIMAL_EXAM, FakeLLM, reply

from harness import exams
from harness.agent import Agent

GRADE_JSON = (MINIMAL_EXAM / "synthetic_evals" / "Exam001.json").read_text()


def fake_grader(grade_json, finish_reason="stop"):
    """A grader that returns ``grade_json`` for each of the two answers."""
    return FakeLLM([reply(grade_json)] * 2, finish_reason=finish_reason, model="Org/Grader")


def graded_exam(tmp_path):
    """Copy the grader's example exam and add two typed answers in run ``baseline``; return the exam folder."""
    exam_dir = tmp_path / "exam"
    shutil.copytree(MINIMAL_EXAM, exam_dir)
    (exam_dir / "answers" / "baseline").mkdir(parents=True)
    for name in ("Exam001", "Exam002"):
        (exam_dir / "answers" / "baseline" / f"{name}.json").write_text(json.dumps({"answer": "1(a) option 2, m/s."}))
    return exam_dir


def test_take_needs_only_the_question_paper(tmp_path):
    (tmp_path / "Questions").mkdir()
    (tmp_path / "Questions" / "exam.txt").write_text("1(a). Which unit measures speed?")
    student = FakeLLM([reply("1(a)\nOption 2, m/s.")])
    exams.take(Agent(student, max_steps=2), "Org/Toy-Model", tmp_path, "baseline", overwrite=False)

    assert "Which unit measures speed?" in student.requests[0]["messages"][-1]["content"]
    record = json.loads((tmp_path / "answers" / "baseline" / "Org_Toy-Model.json").read_text())
    assert record["answer"] == "1(a)\nOption 2, m/s." and record["run"] == "baseline"


def two_question_exam(tmp_path):
    """An exam folder with a two-question paper and its ``questions.json``."""
    (tmp_path / "Questions").mkdir()
    (tmp_path / "Questions" / "exam.txt").write_text("1. Which unit measures speed?\n2. Name a mineral.")
    (tmp_path / "Questions" / "questions.json").write_text(json.dumps({"questions": [
        {"label": "1", "start": "Which unit"}, {"label": "2", "start": "Name a mineral"}]}))
    return tmp_path


def test_take_per_question_asks_each_question_and_joins_the_answers(tmp_path):
    exam_dir = two_question_exam(tmp_path)
    student = FakeLLM([reply("1\nm/s"), reply("2\nQuartz")])
    exams.take_per_question(Agent(student, max_steps=2), "Org/Toy-Model", exam_dir, "per-question", overwrite=False)

    first, second = (r["messages"][-1]["content"] for r in student.requests)
    assert 'only question 1, which begins "Which unit"' in first and "Name a mineral." in first  # whole paper
    assert 'only question 2, which begins "Name a mineral"' in second
    record = json.loads((exam_dir / "answers" / "per-question" / "Org_Toy-Model.json").read_text())
    assert record["answer"] == "1\nm/s\n\n2\nQuartz" and record["finished"] and record["harness"]["per_question"]


def test_take_per_question_redoes_only_the_unanswered_questions(tmp_path):
    exam_dir = two_question_exam(tmp_path)
    exams.take_per_question(Agent(FakeLLM([reply("1\nm/s"), reply("")]), max_steps=2), "Org/Toy-Model",
                            exam_dir, "per-question", overwrite=False)
    record_path = exam_dir / "answers" / "per-question" / "Org_Toy-Model.json"
    assert not json.loads(record_path.read_text())["finished"]  # question 2 has no answer yet

    student = FakeLLM([reply("2\nQuartz")])
    exams.take_per_question(Agent(student, max_steps=2), "Org/Toy-Model", exam_dir, "per-question", overwrite=False)
    assert len(student.requests) == 1  # only question 2 was asked again
    record = json.loads(record_path.read_text())
    assert record["answer"] == "1\nm/s\n\n2\nQuartz" and record["finished"]


def test_take_uses_and_records_the_chosen_prompt(tmp_path):
    (tmp_path / "Questions").mkdir()
    (tmp_path / "Questions" / "exam.txt").write_text("1(a). Name two minerals.")
    student = FakeLLM([reply("1(a)\nQuartz, feldspar.")])
    exams.take(Agent(student, max_steps=2), "Org/Toy-Model", tmp_path, "follow-paper", overwrite=False,
               prompt="follow-paper")

    assert "own instructions for a part take precedence" in student.requests[0]["messages"][-1]["content"]
    record = json.loads((tmp_path / "answers" / "follow-paper" / "Org_Toy-Model.json").read_text())
    assert record["harness"]["prompt"] == "follow-paper"


def test_grade_writes_one_validated_result_per_answer_and_run(tmp_path, capsys):
    exam_dir = graded_exam(tmp_path)
    grader = fake_grader(GRADE_JSON)
    exams.grade(grader, exam_dir, overwrite=False)
    assert "Credit only what the student commits to" in grader.requests[0]["messages"][-1]["content"]

    out = exam_dir / "grades" / exams.grades_folder("Org/Grader") / "baseline"
    assert sorted(p.name for p in out.iterdir()) == ["Exam001.json", "Exam002.json"]
    assert "1(a) option 2, m/s." in grader.requests[0]["messages"][-1]["content"]
    assert "6 / 6  baseline/Exam001" in capsys.readouterr().out


def test_grade_skips_a_reply_cut_off_at_the_token_limit(tmp_path, capsys):
    exam_dir = graded_exam(tmp_path)
    exams.grade(fake_grader("", finish_reason="length"), exam_dir, overwrite=False)

    assert not list((exam_dir / "grades" / exams.grades_folder("Org/Grader") / "baseline").iterdir())
    assert "cut off" in capsys.readouterr().err


def test_grade_keeps_grades_but_redoes_one_whose_answer_changed(tmp_path):
    exam_dir = graded_exam(tmp_path)
    exams.grade(fake_grader(GRADE_JSON), exam_dir, overwrite=False)
    grader = fake_grader(GRADE_JSON)
    exams.grade(grader, exam_dir, overwrite=False)
    assert not grader.requests  # nothing changed: nothing regraded

    answer = exam_dir / "answers" / "baseline" / "Exam001.json"
    answer.write_text(json.dumps({"answer": "1(a) option 2, m/s. 1(b) completed by a follow-up."}))
    grade = exam_dir / "grades" / exams.grades_folder("Org/Grader") / "baseline" / "Exam001.json"
    os.utime(grade, (answer.stat().st_mtime - 10,) * 2)  # graded before the answer changed
    exams.grade(grader, exam_dir, overwrite=False)
    assert len(grader.requests) == 1 and "completed by a follow-up" in grader.requests[0]["messages"][-1]["content"]


def test_grade_can_be_limited_to_some_models(tmp_path):
    exam_dir = graded_exam(tmp_path)
    exams.grade(fake_grader(GRADE_JSON), exam_dir, overwrite=False, models=["Exam002"])
    assert [p.name for p in (exam_dir / "grades" / exams.grades_folder("Org/Grader") / "baseline").iterdir()] == [
        "Exam002.json"]


def test_grade_skips_an_exam_without_a_rubric(tmp_path, capsys):
    (tmp_path / "answers" / "baseline").mkdir(parents=True)
    exams.grade(fake_grader(GRADE_JSON), tmp_path, overwrite=False)
    assert "no rubric" in capsys.readouterr().out and not (tmp_path / "grades").exists()


def test_grade_accepts_a_mistyped_criterion_name(tmp_path):
    exam_dir = graded_exam(tmp_path)
    reply_json = json.loads(GRADE_JSON)
    reply_json["grades"][0]["rubric_name"] = "Speed unit…"  # graders often mangle long names
    reply_json["grades"][0]["max_points"] = 1.0
    exams.grade(fake_grader(json.dumps(reply_json)), exam_dir, overwrite=False)

    grade = json.loads((exam_dir / "grades" / exams.grades_folder("Org/Grader") / "baseline" / "Exam001.json").read_text())
    assert grade["grades"][0]["rubric_name"] == "Speed unit"  # copied from the manifest


def pdf_exam(tmp_path):
    """An exam folder whose question paper is the grader example's rubric PDF."""
    (tmp_path / "Questions").mkdir()
    shutil.copy(MINIMAL_EXAM / "Rubrics" / "rubric.pdf", tmp_path / "Questions" / "exam.pdf")
    return tmp_path


def test_take_pdf_sends_page_text_and_images_and_records_them_without_images(tmp_path):
    exam_dir = pdf_exam(tmp_path)
    student = FakeLLM([reply("1(a)\nm/s")])
    exams.take(Agent(student, max_steps=1), "Org/Vision-Model", exam_dir, "pdf", overwrite=False, input="pdf")

    parts = student.requests[0]["messages"][-1]["content"]
    assert parts[0]["type"] == "text" and parts[1]["text"].startswith("--- PDF p. 1 ---")
    assert parts[2]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    record = json.loads((exam_dir / "answers" / "pdf" / "Org_Vision-Model.json").read_text())
    assert record["harness"]["input"] == exams.INPUTS["pdf"] and record["answer"] == "1(a)\nm/s"
    assert "base64" not in json.dumps(record["messages"])


def test_take_pdf_gives_text_only_models_the_text_version(tmp_path, monkeypatch):
    monkeypatch.setattr(exams, "TEXT_ONLY_MODELS", {"Org/Text-Model"})
    exam_dir = pdf_exam(tmp_path)
    (exam_dir / "Questions" / "exam.txt").write_text("1(a) Which unit has speed? (clean text version)")
    student = FakeLLM([reply("1(a)\nm/s")])
    exams.take(Agent(student, max_steps=1), "Org/Text-Model", exam_dir, "pdf", overwrite=False, input="pdf")

    sent = student.requests[0]["messages"][-1]["content"]
    assert isinstance(sent, str) and "clean text version" in sent  # not the PDF's text layer, no images
    record = json.loads((exam_dir / "answers" / "pdf" / "Org_Text-Model.json").read_text())
    assert record["harness"]["input"] == exams.INPUTS["text"]


def test_a_failed_answer_is_recorded_registered_and_retried(tmp_path, monkeypatch):
    exam_dir = pdf_exam(tmp_path)

    class Broken(FakeLLM):
        def complete(self, messages, tools=None, **kwargs):
            raise RuntimeError("server down")

    exams.take(Agent(Broken([]), max_steps=1), "Org/Model", exam_dir, "pdf", overwrite=False, input="pdf")
    monkeypatch.setattr(exams, "REGISTRY_DIR", tmp_path / "runs")
    monkeypatch.setattr(exams, "DATA_DIR", tmp_path)
    exams.register("pdf", [exam_dir])
    rows = json.loads((tmp_path / "runs" / "pdf.json").read_text())["rows"]
    assert rows[0]["status"] == "error" and "server down" in rows[0]["error"]

    exams.take(Agent(FakeLLM([reply("1\nok")]), max_steps=1), "Org/Model", exam_dir, "pdf", overwrite=False,
               input="pdf")
    exams.register("pdf", [exam_dir])
    rows = json.loads((tmp_path / "runs" / "pdf.json").read_text())["rows"]
    assert rows[0]["status"] == "answered"


def test_trim_repetition_cuts_a_degenerate_loop_off_the_end():
    assert exams.trim_repetition("1(a)\nAnswer 2." + ".2" * 50) == "1(a)\nAnswer 2."
    assert exams.trim_repetition('Rocks of the "Jura"' + ' of the "Jura"' * 20) == "Rocks"
    assert exams.trim_repetition("1(a)\nm/s\n\n1(b)\nkg") == "1(a)\nm/s\n\n1(b)\nkg"


def test_a_cut_off_pdf_reply_gets_one_follow_up_that_finishes_it(tmp_path):
    exam_dir = pdf_exam(tmp_path)
    student = FakeLLM([reply("1(a)\nSpeed is measured in metres per second, m/s." + " the" * 10), reply("1(b)\nkg")])
    student.finish_reason = "length"  # cut off (a server time limit ends the stream with no reason: same path)
    exams.take(Agent(student, max_steps=1), "Org/Model", exam_dir, "pdf", overwrite=False, input="pdf")

    follow = student.requests[1]
    assert follow["messages"][-2] == {"role": "assistant", "content": "1(a)\nSpeed is measured in metres per second, m/s."}
    assert follow["messages"][-1]["content"] == exams.CONTINUE_PROMPT
    assert follow["max_tokens"] == exams.FOLLOW_UP_MAX_TOKENS and follow["extra_body"] == exams.NO_THINKING
    record = json.loads((exam_dir / "answers" / "pdf" / "Org_Model.json").read_text())
    assert record["answer"].endswith("m/s.\n\n1(b)\nkg") and record["follow_up"]["kind"] == "continue"


def test_finish_incomplete_answers_an_earlier_empty_reply_once(tmp_path):
    exam_dir = pdf_exam(tmp_path)
    exams.take(Agent(FakeLLM([reply("")]), max_steps=1), "Org/Model", exam_dir, "pdf", overwrite=False,
               input="pdf")
    record_path = exam_dir / "answers" / "pdf" / "Org_Model.json"
    record = json.loads(record_path.read_text())
    assert record["follow_up"]["kind"] == "answer now"  # take already followed up (the fake had no reply left)
    assert "error" in record["follow_up"] and exams.answer_status(record) == "empty"

    del record["follow_up"]  # as records made before follow-ups existed
    record_path.write_text(json.dumps(record))
    later = FakeLLM([reply("1(a)\nm/s\nEND OF ANSWER")], model="Org/Model")
    exams.finish_incomplete(later, exam_dir, "pdf")
    record = json.loads(record_path.read_text())
    assert later.requests[0]["messages"][-1]["content"] == exams.ANSWER_NOW_PROMPT
    assert record["answer"] == "1(a)\nm/s" and exams.answer_status(record) == "completed by follow-up"
    exams.finish_incomplete(later, exam_dir, "pdf")  # done: no second follow-up
    assert len(later.requests) == 1


def test_a_collapsed_reply_is_answered_afresh_not_continued(tmp_path):
    exam_dir = pdf_exam(tmp_path)
    student = FakeLLM([reply("1(a)" + "か" * 500), reply("1(a)\nm/s")], finish_reason="length")
    exams.take(Agent(student, max_steps=1), "Org/Model", exam_dir, "pdf", overwrite=False, input="pdf")

    assert student.requests[1]["messages"][-1]["content"] == exams.ANSWER_NOW_PROMPT
    record = json.loads((exam_dir / "answers" / "pdf" / "Org_Model.json").read_text())
    assert record["answer"] == "1(a)\nm/s" and record["follow_up"]["kind"] == "answer now (first reply collapsed)"
    assert exams.collapsed(record["first_answer"]) and not exams.collapsed("1(a)\n" + " " * 300 + "m/s")


def test_a_follow_up_that_failed_with_a_server_error_is_tried_again(tmp_path):
    exam_dir = pdf_exam(tmp_path)
    exams.take(Agent(FakeLLM([reply("")]), max_steps=1), "Org/Model", exam_dir, "pdf", overwrite=False,
               input="pdf")  # the fake has no reply left for the follow-up: it fails with an error
    later = FakeLLM([reply("1(a)\nm/s\nEND OF ANSWER")], model="Org/Model")
    exams.finish_incomplete(later, exam_dir, "pdf")
    record = json.loads((exam_dir / "answers" / "pdf" / "Org_Model.json").read_text())
    assert exams.answer_status(record) == "completed by follow-up" and record["first_answer"] == ""


def test_follow_ups_continue_until_the_end_marker(tmp_path):
    """A follow-up that stops without END OF ANSWER (or hits its token cap) is continued; the marker ends it."""
    exam_dir = pdf_exam(tmp_path)
    student = FakeLLM([reply("1(a)\nm/s"), reply("1(b)\nfirst"), reply("1(c)\nsecond\nEND OF ANSWER")],
                      finish_reason="length")
    exams.take(Agent(student, max_steps=1), "Org/Model", exam_dir, "pdf", overwrite=False, input="pdf")
    record = json.loads((exam_dir / "answers" / "pdf" / "Org_Model.json").read_text())
    assert [r["messages"][-1]["content"] for r in student.requests[1:]] == [exams.CONTINUE_PROMPT] * 2
    assert student.requests[2]["messages"][-2]["content"] == "1(a)\nm/s\n\n1(b)\nfirst"  # continues the whole answer
    assert record["answer"] == "1(a)\nm/s\n\n1(b)\nfirst\n\n1(c)\nsecond"
    assert record["follow_up"]["rounds"] == 2 and exams.answer_status(record) == "completed by follow-up"


def test_follow_ups_stop_after_the_last_allowed_round(tmp_path):
    exam_dir = pdf_exam(tmp_path)
    student = FakeLLM([reply(f"part {i}") for i in range(exams.MAX_FOLLOW_UPS + 2)],  # never writes the marker
                      finish_reason="length")
    exams.take(Agent(student, max_steps=1), "Org/Model", exam_dir, "pdf", overwrite=False, input="pdf")
    record = json.loads((exam_dir / "answers" / "pdf" / "Org_Model.json").read_text())
    assert len(student.requests) == 1 + exams.MAX_FOLLOW_UPS
    assert record["follow_up"]["rounds"] == exams.MAX_FOLLOW_UPS and exams.answer_status(record) == "cut off"
    exams.finish_incomplete(student, exam_dir, "pdf")  # rounds used up: no more requests
    assert len(student.requests) == 1 + exams.MAX_FOLLOW_UPS


def test_official_exams_exist_and_load_filters_to_them(tmp_path, monkeypatch):
    monkeypatch.setattr(exams, "EXAMS_DIR", tmp_path)
    for name in ("erfa_physikiii_bfyvac29", "erfa_atmosphre_sy34b941"):
        (tmp_path / name / "Questions").mkdir(parents=True)
        (tmp_path / name / "Questions" / "exam.pdf").write_bytes(b"")
    assert [d.name for d in exams.load(None, official=True)] == ["erfa_physikiii_bfyvac29"]
    assert len(exams.load(None)) == 2
