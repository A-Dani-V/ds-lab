"""Turn exams into the text the models read: the question paper (and its list of questions) for students, the
grading request for the grader.

No Swiss AI model accepts PDF files, so question papers and rubrics are read as text, and ``--input pdf`` sends
each page's text layer together with an image of the page. :mod:`harness.exams` calls this module for every
conversion, so a different representation only changes this file.
"""

from __future__ import annotations

import base64
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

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


#: Resolution of the page images in ``--input pdf``.
PAGE_DPI = 150


def page_images(path: Path, dpi: int = PAGE_DPI) -> list[bytes]:
    """Render each page of a PDF as a JPEG (with poppler's ``pdftoppm``)."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdftoppm", "-jpeg", "-r", str(dpi), str(path), f"{tmp}/p"], check=True,
                       capture_output=True)
        # pdftoppm pads page numbers to the width of the last one (p-01.jpg ...), so sort numerically.
        files = sorted(Path(tmp).glob("p-*.jpg"), key=lambda p: int(p.stem.split("-")[-1]))
        return [f.read_bytes() for f in files]


def pdf_content(exam_dir: Path, instructions: str, images: bool = True) -> list[dict[str, Any]]:
    """Return the user message for ``--input pdf``: ``instructions``, then each page of ``Questions/exam.pdf``.

    Each page is its text layer after a ``--- PDF p. N ---`` marker, followed by a ``PAGE_DPI`` image of the page
    (left out if ``images`` is false, for models that take no images).
    """
    pdf = exam_dir / "Questions" / "exam.pdf"
    texts = pdf_pages(pdf)
    jpegs = page_images(pdf) if images else [None] * len(texts)
    parts: list[dict[str, Any]] = [{"type": "text", "text": instructions}]
    for n, (text, jpeg) in enumerate(zip(texts, jpegs, strict=True), start=1):
        parts.append({"type": "text", "text": f"--- PDF p. {n} ---\n{text}"})
        if jpeg is not None:
            url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
            parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


def without_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Copy ``messages`` with each image replaced by a short placeholder, so answer records stay small."""
    def strip(part: Any) -> Any:
        if isinstance(part, dict) and part.get("type") == "image_url":
            return {"type": "image_url", "image_url": {"url": "<page image omitted>"}}
        return part
    return [m | {"content": [strip(p) for p in m["content"]]} if isinstance(m.get("content"), list) else m
            for m in messages]


def question_index(exam_dir: Path) -> list[dict[str, str]]:
    """Return the paper's top-level questions from ``Questions/questions.json``, in order; ``[]`` if there is none.

    Each question has a ``label`` (as printed, e.g. ``"3"`` or ``"Aufgabe 2"``) and ``start`` (its first words, so
    the model can find it in the paper).
    """
    path = exam_dir / "Questions" / "questions.json"
    return json.loads(path.read_text(encoding="utf-8"))["questions"] if path.exists() else []


#: Longest search query made from an exam (``query_chunks``), about one sub-question: a longer query mixes topics,
#: and BM25 then finds passages that match a little of each instead of one well.
QUERY_MAX_CHARS = 700


def query_chunks(text: str, max_chars: int = QUERY_MAX_CHARS) -> list[str]:
    """Split exam text into search queries: one per page (``--- p. N ---`` markers), long pages by paragraphs.

    Figure descriptions (``[Figure, p. N: ...]``) are kept, since they name what the figure shows.
    """
    pages = [p.strip() for p in re.split(r"(?m)^--- (?:PDF )?p\. \d+ ---$", text) if p.strip()]
    chunks = []
    for page in pages:
        current = ""
        for paragraph in re.split(r"\n\s*\n", page):
            if current and len(current) + len(paragraph) > max_chars:
                chunks.append(current)
                current = ""
            current = f"{current}\n\n{paragraph}".strip()[:max_chars]
        if len(current) >= 40:  # page numbers, headers
            chunks.append(current)
    return chunks


def question_segment(paper: str, questions: list[dict[str, str]], index: int) -> str:
    """Return the part of ``paper`` for ``questions[index]``: from its ``start`` text to the next question's.

    Falls back to the whole paper if a question's start text cannot be found.
    """
    begin = paper.find(questions[index]["start"])
    if begin < 0:
        return paper
    following = [paper.find(q["start"], begin + 1) for q in questions[index + 1:]]
    end = min((pos for pos in following if pos > begin), default=len(paper))
    return paper[begin:end]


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
