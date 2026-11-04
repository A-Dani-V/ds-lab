"""Tests for turning exams into model-readable text (no network)."""

import shutil

from fakes import MINIMAL_EXAM

from harness.exam_format import paged_text, question_paper

RUBRIC_PDF = MINIMAL_EXAM / "Rubrics" / "rubric.pdf"


def test_paged_text_marks_every_page():
    text = paged_text(RUBRIC_PDF)
    assert text.startswith("--- PDF p. 1 ---") and "1.a.a - Speed unit" in text


def test_question_paper_prefers_the_text_version(tmp_path):
    (tmp_path / "Questions").mkdir()
    shutil.copy(RUBRIC_PDF, tmp_path / "Questions" / "exam.pdf")
    paper = question_paper(tmp_path)
    assert "Speed unit" in paper and "--- PDF p." not in paper

    (tmp_path / "Questions" / "exam.txt").write_text("1(a). Which unit measures speed?")
    assert question_paper(tmp_path) == "1(a). Which unit measures speed?"
