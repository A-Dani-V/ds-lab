"""Seed: like per_question, but each request also gets the Wikipedia passages that best match the question's text."""

import re

from harness.prompts import EXAM_SYSTEM_PROMPT, INSTRUCTIONS

PASSAGES = 3
PASSAGE_CHARS = 1200


def question_texts(exam):
    """The text of each top-level question: from its start to the next question's start (or a window)."""
    flat = re.sub(r"\s+", " ", exam.paper)
    starts = [flat.find(re.sub(r"\s+", " ", q["start"]).strip()[:40]) for q in exam.questions]
    texts = []
    for i, pos in enumerate(starts):
        if pos < 0:
            texts.append(exam.questions[i]["start"])
            continue
        later = [p for p in starts[i + 1:] if p > pos]
        texts.append(flat[pos:later[0] if later else pos + 3000])
    return texts


def answer_exam(exam, llm, kb):
    prompts = INSTRUCTIONS["follow-paper"]
    if not exam.questions:
        return llm([{"role": "system", "content": EXAM_SYSTEM_PROMPT},
                    {"role": "user", "content": prompts["paper"] + exam.paper}]).content
    requests = []
    for q, text in zip(exam.questions, question_texts(exam)):
        passages = kb.search(text[:500], db="wikipedia", k=PASSAGES)
        background = "\n\n".join(f"[{i}] ({p['source']})\n{p['text'][:PASSAGE_CHARS]}"
                                 for i, p in enumerate(passages, 1))
        context = ("Background passages from Wikipedia (they may be irrelevant; use them only if they help):\n\n"
                   + background + "\n\n") if background else ""
        requests.append([{"role": "system", "content": EXAM_SYSTEM_PROMPT},
                         {"role": "user", "content": context + prompts["question"].format(**q) + exam.paper}])
    replies = llm.many(requests)
    return "\n\n".join(r.content.strip() for r in replies if r.content.strip())
