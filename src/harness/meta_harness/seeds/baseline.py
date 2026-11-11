"""Seed: the whole paper in one request with the baseline prompt (like run "baseline")."""

from harness.prompts import EXAM_PAPER_INSTRUCTIONS, EXAM_SYSTEM_PROMPT


def answer_exam(exam, llm, kb):
    reply = llm([{"role": "system", "content": EXAM_SYSTEM_PROMPT},
                 {"role": "user", "content": EXAM_PAPER_INSTRUCTIONS + exam.paper}])
    return reply.content
