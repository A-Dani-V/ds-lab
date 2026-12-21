"""Baseline: the whole paper (``exam.pages``: the text version, or with ``INPUT = "pdf"`` each page's text and image) in one request, with the plain system prompt.

The same setup as ``harness take --input pdf``, run through the program API so its score compares with the others.
"""

from harness.prompts import EXAM_PAPER_INSTRUCTIONS, PLAIN_SYSTEM_PROMPT


def answer_exam(exam, llm, kb):
    messages = [{"role": "system", "content": PLAIN_SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "text", "text": EXAM_PAPER_INSTRUCTIONS}, *exam.pages]}]
    return llm(messages).content
