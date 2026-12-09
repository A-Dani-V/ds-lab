"""RAG: search the knowledge base for every part of the paper first, then answer in one request with the passages.

Each page of the paper is split into queries of at most ``QUERY_MAX_CHARS`` (a query about one sub-question finds
passages on that topic; a longer one mixes topics). Every query searches the exam's own course in the study
collection (``DB``): its lecture scripts, student summaries and the related material it links to. Passages are
taken round-robin (every query's best first) up to ``MAX_PASSAGE_CHARS`` and put before the paper.
"""

import re

from harness.prompts import EXAM_PAPER_INSTRUCTIONS, PLAIN_SYSTEM_PROMPT

QUERY_MAX_CHARS = 700
PER_QUERY = 3
MAX_PASSAGE_CHARS = 30000
MAX_QUERIES = 50
DB = "course"

REFERENCE_HEADER = """\
--- REFERENCE MATERIAL ---
Passages from the course's study material, found by searching for each part of the exam. They may \
be incomplete or off-topic: use them where they help and rely on your own knowledge otherwise.

"""


def queries(paper):
    """Split the paper into search queries: per page, paragraphs joined up to QUERY_MAX_CHARS."""
    chunks = []
    for page in re.split(r"(?m)^--- (?:PDF )?p\. \d+ ---$", paper):
        current = ""
        for paragraph in re.split(r"\n\s*\n", page.strip()):
            if current and len(current) + len(paragraph) > QUERY_MAX_CHARS:
                chunks.append(current)
                current = ""
            current = (current + "\n\n" + paragraph).strip()[:QUERY_MAX_CHARS]
        if len(current) >= 40:
            chunks.append(current)
    return chunks[:MAX_QUERIES]


def answer_exam(exam, llm, kb):
    results = [kb.search(q, db=DB, k=PER_QUERY) for q in queries(exam.paper)]
    passages, seen, used = [], set(), 0
    for rank in range(PER_QUERY):
        for found in results:
            if rank < len(found) and found[rank]["source"] + found[rank]["text"][:80] not in seen:
                doc = found[rank]
                if used + len(doc["text"]) > MAX_PASSAGE_CHARS:
                    break
                seen.add(doc["source"] + doc["text"][:80])
                passages.append(doc)
                used += len(doc["text"])
    reference = REFERENCE_HEADER + "\n\n".join(
        f"[{i}] (source: {d['source']})\n{d['text']}" for i, d in enumerate(passages, start=1))
    messages = [{"role": "system", "content": PLAIN_SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "text", "text": reference + "\n\n" + EXAM_PAPER_INSTRUCTIONS},
                                             *exam.pages]}]
    return llm(messages).content
