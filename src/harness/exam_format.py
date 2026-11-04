"""Turn exams into the text the models read: the question paper (and its list of questions) for students, the
grading request for the grader.

No Swiss AI model accepts PDF input, so question papers and rubrics are read as text. :mod:`harness.exams` calls
this module for every conversion, so a different representation (e.g. page images for a vision model) only
changes this file.
"""

from __future__ import annotations

import json
from pathlib import Path

from pypdf import PdfReader

from harness.prompts import GRADING_RULES


def pdf_pages(path: Path) -> list[str]:
    """Return the extracted text of each page of a PDF."""
    return [page.extract_text() or "" for page in PdfReader(path).pages]


def paged_text(path: Path) -> str:
    """Return a PDF's text with a ``--- PDF p. N ---`` marker before each physical page."""
    return "\n".join(f"--- PDF p. {n} ---\n{text}" for n, text in enumerate(pdf_pages(path), start=1))


def question_paper(exam_dir: Path) -> str:
    """Return an exam's question paper as the plain text a student model reads.

    That is ``Questions/exam.txt`` if present (a ready-made text version, e.g. OCR of a scan), otherwise the
    text extracted from ``Questions/exam.pdf``.
    """
    text_version = exam_dir / "Questions" / "exam.txt"
    if text_version.exists():
        return text_version.read_text(encoding="utf-8")
    return "\n".join(pdf_pages(exam_dir / "Questions" / "exam.pdf"))


def question_index(exam_dir: Path) -> list[dict[str, str]]:
    """Return the paper's top-level questions from ``Questions/questions.json``, in order; ``[]`` if there is none.

    Each question has a ``label`` (as printed, e.g. ``"3"`` or ``"Aufgabe 2"``) and ``start`` (its first words, so
    the model can find it in the paper).
    """
    path = exam_dir / "Questions" / "questions.json"
    return json.loads(path.read_text(encoding="utf-8"))["questions"] if path.exists() else []


def grading_request(rubric_text: str, name: str, answer: str) -> str:
    """Return the grader's user message: the rubric (File 1, from :func:`paged_text`) and one student's answer (File 2).

    The answer is typed text, given as a single page so the grader's page references (``PDF p. 1``) stay valid.
    The extra marking rules (:data:`~harness.prompts.GRADING_RULES`) come last.
    """
    return (
        "File 1 is the rubric PDF as extracted text; '--- PDF p. N ---' marks the start of physical page N. "
        "File 2 is the student's typed answer, given as one page.\n\n"
        f"FILE 1: APPROVED RUBRIC\n{rubric_text}\n\n"
        f"FILE 2: STUDENT SUBMISSION ({name})\n--- PDF p. 1 ---\n{answer}\n\n"
        f"{GRADING_RULES}\n\n"
        "Grade exactly the manifest items. Return only the required JSON."
    )
