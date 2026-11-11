"""Seed: the whole paper in one request with the follow-paper prompt (like run "follow-paper")."""

from harness.prompts import EXAM_SYSTEM_PROMPT, INSTRUCTIONS


def answer_exam(exam, llm, kb):
    reply = llm([{"role": "system", "content": EXAM_SYSTEM_PROMPT},
                 {"role": "user", "content": INSTRUCTIONS["follow-paper"]["paper"] + exam.paper}])
    return reply.content
