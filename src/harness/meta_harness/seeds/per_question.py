"""Seed: one request per top-level question (with the whole paper) and the follow-paper prompt, answers joined
(like run "per-question+follow-paper"); falls back to the whole paper when there is no question list."""

from harness.prompts import EXAM_SYSTEM_PROMPT, INSTRUCTIONS


def answer_exam(exam, llm, kb):
    prompts = INSTRUCTIONS["follow-paper"]
    if not exam.questions:
        return llm([{"role": "system", "content": EXAM_SYSTEM_PROMPT},
                    {"role": "user", "content": prompts["paper"] + exam.paper}]).content
    requests = [[{"role": "system", "content": EXAM_SYSTEM_PROMPT},
                 {"role": "user", "content": prompts["question"].format(**q) + exam.paper}] for q in exam.questions]
    replies = llm.many(requests)
    return "\n\n".join(r.content.strip() for r in replies if r.content.strip())
