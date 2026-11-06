"""Tests for taking an exam and grading the answers (fake models, no network)."""

import json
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


def test_take_per_question_keeps_failed_questions_and_asks_only_unasked_ones(tmp_path):
    exam_dir = two_question_exam(tmp_path)
    exams.take_per_question(Agent(FakeLLM([reply(""), reply("2\nQuartz")]), max_steps=2), "Org/Toy-Model",
                            exam_dir, "per-question", overwrite=False)
    record_path = exam_dir / "answers" / "per-question" / "Org_Toy-Model.json"
    record = json.loads(record_path.read_text())
    assert not record["finished"] and record["answer"] == "2\nQuartz"  # question 1 failed, and is saved as such

    student = FakeLLM([])
    exams.take_per_question(Agent(student, max_steps=2), "Org/Toy-Model", exam_dir, "per-question", overwrite=False)
    assert not student.requests  # a failed question is a result, not asked again

    record["questions"] = record["questions"][:1]  # as if the run was stopped during question 2
    record_path.write_text(json.dumps(record))
    student = FakeLLM([reply("2\nQuartz")])
    exams.take_per_question(Agent(student, max_steps=2), "Org/Toy-Model", exam_dir, "per-question", overwrite=False)
    assert len(student.requests) == 1 and 'only question 2' in student.requests[0]["messages"][-1]["content"]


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


def test_grade_skips_a_record_without_any_answer(tmp_path, capsys):
    exam_dir = graded_exam(tmp_path)
    (exam_dir / "answers" / "baseline" / "Exam002.json").write_text(json.dumps({"answer": ""}))
    grader = fake_grader(GRADE_JSON)
    exams.grade(grader, exam_dir, overwrite=False)
    assert len(grader.requests) == 1 and "baseline/Exam002: no answer, skipping" in capsys.readouterr().out
