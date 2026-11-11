"""Seed: the coverage harness with retrieved passages from all three knowledge bases, searched with English keyword queries written by the model (one extra call) in front of the paper.

i01_a's repair step only works when it can tell which questions the reply answered. It misses three common cases:

- the reply uses the paper's own heading style, "2. Title" (a number, a dot and the question's title), which the
  strict heading parser rejects, so no question counts as answered and a long reply is trusted whole even if it
  stops after question 1;
- ``exam.questions`` is empty or has no numbers, so there is nothing to check against at all;
- the heading is inside a sentence-like line ("Selected question: Frage 1").

This harness keeps i01_a's single whole-paper request, cut-off handling and repair requests, and changes only the
bookkeeping:

1. the expected questions come from ``exam.questions``, or, if that has no numbered labels, from the paper's own
   numbered question headings (a strictly increasing sequence 1, 2, 3, ... so numbered lists inside a question are
   not mistaken for questions); each key also gets the paper's heading line as its title;
2. an answer line counts as a heading for question N if it is a strict heading (as in i01_a), a short line naming
   "question/Frage/Aufgabe N", or "N." / "N)" followed by the start of question N's title in the paper;
3. short paragraphs that ask the reader to choose, provide or clarify something are removed, since they earn no
   points and only confuse the grader.

When every question is covered this costs one call, like the baseline.
"""

import math
import re

from harness.prompts import EXAM_PAPER_INSTRUCTIONS, EXAM_SYSTEM_PROMPT

#: A top-level question whose sections hold fewer non-space characters than this counts as unanswered.
MIN_ANSWER_CHARS = 40
#: At most this many repair requests per exam (sent in parallel).
MAX_FILL_REQUESTS = 6
#: Token cap of a repair reply, so it ends well within the 300 s limit.
FILL_MAX_TOKENS = 6000
#: Lines longer than this are never treated as headings by the loose rules.
MAX_HEADING_LINE = 100
#: A "question N" keyword further into a line than this is a reference in prose, not a heading.
KEYWORD_MAX_POS = 30
#: Number of normalised title characters compared for "N. Title" headings.
TITLE_PREFIX = 14

#: Shared answer rules of the baseline prompt (everything after its opening sentence), ending with "--- EXAM ---".
ANSWER_RULES = EXAM_PAPER_INSTRUCTIONS.split("from the first to the last. ", 1)[-1]

KEYWORD = r"(?:answering\s+)?(?:question|frage|aufgabe|exercise|task|problem|teil)"
#: What may follow the question number in a bare heading: sub-part markers such as "(a)", "a)", "a", ".1".
SUB_PART = r"(?:\s?\([a-zA-Z0-9]{1,4}\)|[a-zA-Z]{1,2}\)?|\.\d+)*[.:)]?"
#: A question keyword with its number anywhere in a (short) line.
KEYWORD_ANYWHERE = re.compile(r"\b(?:question|frage|aufgabe|exercise|task|problem)\s*(\d+)\b", re.I)
#: A paper line that starts a numbered question: "Frage 3", "Aufgabe 3:", "3. Title", "3) Title".
PAPER_HEAD = re.compile(
    r"^\s*(?:\*\*)?(?:(?:frage|aufgabe|question|exercise|task|problem)\s*(\d+)\b|(\d+)\s*[.)]\s+[^\d\s])", re.I)
#: Paragraphs that ask the reader for something instead of answering.
ASK_BACK = re.compile(
    r"would you like|please (?:select|provide|clarify|specify|choose|let me know)|if no selection|"
    r"you have not (?:selected|provided|specified)|i cannot proceed|bitte (?:wählen|geben sie)", re.I)


def norm(text):
    """Lower-case letters only, for comparing a heading with a title."""
    return re.sub(r"[^a-zäöüß]", "", text.lower())


def strict_heading_key(line):
    """i01_a's heading rule: "2(a)", "**1.**", "### 3b", "Aufgabe 1a", "Question 4: title"; else None."""
    s = line.strip().lstrip("#>").strip()
    bold = re.match(r"^\*\*(.+?)\*\*", s)
    seg = (bold.group(1) if bold else s).strip(" *_")
    m = re.match(r"^(" + KEYWORD + r")?\s*(\d+)(.*)$", seg, re.I)
    if not m:
        return None
    if m.group(1) or re.fullmatch(SUB_PART, m.group(3).rstrip()):
        return m.group(2)
    return None


def heading_key(line, titles):
    """The top-level question number an answer line starts, or None.

    ``titles`` maps question keys to the paper's heading text for that question (may be empty strings).
    """
    key = strict_heading_key(line)
    if key is not None:
        return key
    s = line.strip()
    if not s or len(s) > MAX_HEADING_LINE:
        return None
    m = KEYWORD_ANYWHERE.search(s)
    if m and m.start() <= KEYWORD_MAX_POS and m.group(1) in titles:
        return m.group(1)
    m = re.match(r"^[#>*_\s]*(\d+)\s*[.)]\s*(.+)$", s)
    if m and m.group(1) in titles:
        title = norm(re.sub(r"^\s*\d+\s*[.)]?", "", titles[m.group(1)]))
        rest = norm(m.group(2))
        n = min(TITLE_PREFIX, len(title))
        if n >= 4 and rest[:n] == title[:n]:
            return m.group(1)
    return None


def question_key(question):
    """The number of a top-level question label ("Aufgabe 3" -> "3"), or None."""
    m = re.search(r"\d+", str(question.get("label", "")))
    return m.group(0) if m else None


def paper_questions(paper):
    """The numbered questions of the paper as ``[{"label", "start"}]``, found from its own headings.

    Only a strictly increasing sequence 1, 2, 3, ... is taken, so numbered lists inside a question are skipped.
    Keyword headings ("Frage 2") are preferred; bare "2. Title" headings are used only if there are none.
    """
    found = {"keyword": [], "bare": []}
    for kind in ("keyword", "bare"):
        expected = 1
        for line in paper.split("\n"):
            m = PAPER_HEAD.match(line)
            if not m:
                continue
            num = m.group(1) if kind == "keyword" else m.group(2)
            if num is not None and int(num) == expected:
                found[kind].append({"label": num, "start": line.strip()[:80]})
                expected += 1
    best = found["keyword"] if len(found["keyword"]) >= 2 else found["bare"]
    return best if len(best) >= 2 else []


def paper_titles(paper, keys):
    """The first paper line that starts each question key (empty string if none is found)."""
    titles = {k: "" for k in keys}
    for q in paper_questions(paper):
        if q["label"] in titles and not titles[q["label"]]:
            titles[q["label"]] = q["start"]
    return titles


def find_headings(text, titles):
    """Split ``text`` into lines and return them with the ``(line index, key)`` of every question heading."""
    lines = text.split("\n")
    heads = [(i, k) for i, k in ((i, heading_key(line, titles)) for i, line in enumerate(lines)) if k in titles]
    return lines, heads


def coverage(text, titles):
    """Non-space characters written under each question key (heading line included)."""
    lines, heads = find_headings(text, titles)
    chars = {}
    for j, (i, k) in enumerate(heads):
        end = heads[j + 1][0] if j + 1 < len(heads) else len(lines)
        chars[k] = chars.get(k, 0) + len(re.sub(r"\s+", "", "\n".join(lines[i:end])))
    return chars


def drop_last_question(text, titles):
    """Remove the last question's sections from a cut-off reply (they are unfinished)."""
    lines, heads = find_headings(text, titles)
    if not heads:
        return text
    j = len(heads) - 1
    while j > 0 and heads[j - 1][1] == heads[-1][1]:
        j -= 1
    return "\n".join(lines[:heads[j][0]]).rstrip()


def keep_sections(text, wanted, titles):
    """Keep only the sections of ``text`` that answer questions in ``wanted``; unparseable text is kept whole."""
    lines, heads = find_headings(text, titles)
    if not heads:
        return text.strip()
    kept = []
    for j, (i, k) in enumerate(heads):
        if k in wanted:
            end = heads[j + 1][0] if j + 1 < len(heads) else len(lines)
            kept.append("\n".join(lines[i:end]).strip())
    return "\n\n".join(kept)


def drop_ask_back(text):
    """Remove short paragraphs that ask the reader to choose, provide or clarify something."""
    paras = re.split(r"\n\s*\n", text)
    return "\n\n".join(p for p in paras if not (len(p) < 700 and ASK_BACK.search(p))).strip()


def chunks(items, n):
    """Split ``items`` into at most ``n`` contiguous, nearly equal groups."""
    if not items:
        return []
    size = math.ceil(len(items) / max(1, min(n, len(items))))
    return [items[i:i + size] for i in range(0, len(items), size)]


def fill_prompt(questions):
    """Instructions to answer only the given (skipped) questions; the paper follows."""
    names = "; ".join('question {} (begins "{}")'.format(q.get("label", ""), q.get("start", "")) for q in questions)
    return ("You are sitting the written exam below. Answer only the following, with all of their parts: " + names
            + ". The other questions have already been answered, so do not repeat them. Answer directly: do not ask "
            "for clarification, and commit to one answer per point instead of deliberating in writing. " + ANSWER_RULES)


def ask(text):
    return [{"role": "system", "content": EXAM_SYSTEM_PROMPT}, {"role": "user", "content": text}]


def expected_questions(exam):
    """The numbered top-level questions: from ``exam.questions`` if it has numbers, else from the paper."""
    questions = [q for q in (exam.questions or []) if question_key(q)]
    if not questions:
        questions = paper_questions(exam.paper)
    return questions


#: Passages per question and their length; the whole background block is capped at BACKGROUND_CHARS.
PASSAGES = 2
PASSAGE_CHARS = 900
BACKGROUND_CHARS = 14000
BACKGROUND_HEADER = ("Reference passages from textbooks, lecture notes and encyclopaedias, retrieved for the questions "
                     "below. They may be irrelevant or incomplete: use them only where they help, and answer in your "
                     "own words.\n\n")


def question_texts(exam, questions):
    """The text of each question in the paper: from its start to the next question's start (or a window)."""
    flat = re.sub(r"\s+", " ", exam.paper)
    starts = [flat.find(re.sub(r"\s+", " ", str(q.get("start", ""))).strip()[:40]) for q in questions]
    texts = []
    for i, pos in enumerate(starts):
        if pos < 0:
            texts.append(str(questions[i].get("start", "")))
            continue
        later = [p for p in starts[i + 1:] if p > pos]
        texts.append(flat[pos:later[0] if later else pos + 3000])
    return texts


def background(passages):
    """Numbered, de-duplicated passages as one block, capped at BACKGROUND_CHARS."""
    seen, parts, total = set(), [], 0
    for p in passages:
        text = p["text"][:PASSAGE_CHARS]
        if p["source"] in seen or total + len(text) > BACKGROUND_CHARS:
            continue
        seen.add(p["source"])
        parts.append(f"[{len(parts) + 1}] ({p['source']})\n{text}")
        total += len(text)
    return BACKGROUND_HEADER + "\n\n".join(parts) + "\n\n" if parts else ""


DATABASES = ["course_material", "wikipedia", "intechopen"]


def retrieve(exam, llm, kb, questions):
    """One extra call writes an English keyword query per question; each query searches all three knowledge bases."""
    texts = question_texts(exam, questions) if questions else [exam.paper[:2000]]
    listing = "\n\n".join(f"Q{i + 1}: {t[:1200]}" for i, t in enumerate(texts))
    reply = llm(ask("For each exam question below, write one short English search query (5-10 keywords: the key "
                    "concepts, processes and terms a textbook would use) to look up the background knowledge needed. "
                    "Answer with one line per question in the form 'Q1: keywords', nothing else.\n\n" + listing),
                max_tokens=800, temperature=0.2)
    queries = [m.group(1).strip() for m in re.finditer(r"Q\d+\s*[:.-]\s*(.+)", reply.content or "")]
    queries = queries or [t[:300] for t in texts]
    queries = queries[:kb.max_searches // len(DATABASES)]
    return [p for q in queries for db in DATABASES for p in kb.search(q, db=db, k=1)]


def answer_exam(exam, llm, kb):
    context = background(retrieve(exam, llm, kb, expected_questions(exam)))
    reply = llm(ask(context + EXAM_PAPER_INSTRUCTIONS + exam.paper))
    text = (reply.content or "").strip()
    questions = expected_questions(exam)
    keys = list(dict.fromkeys(question_key(q) for q in questions))
    if not keys:
        return drop_ask_back(text) or text
    titles = paper_titles(exam.paper, keys)
    if reply.finish_reason != "stop" and not reply.forced:
        text = drop_last_question(text, titles)
    text = drop_ask_back(text)
    cov = coverage(text, titles)
    if not cov:
        if len(text) > 3000:  # a long answer in a format we cannot parse: trust it
            return text
        text = ""  # a refusal or a request for clarification
    missing = {k for k in keys if cov.get(k, 0) < MIN_ANSWER_CHARS}
    if not missing:
        return text
    todo = [q for q in questions if question_key(q) in missing]
    # Each request may need a forced follow-up call, so stay within half the remaining budget.
    groups = chunks(todo, min(MAX_FILL_REQUESTS, max(0, llm.calls_left // 2)))
    if not groups:
        return text
    replies = llm.many([ask(context + fill_prompt(g) + exam.paper) for g in groups], max_tokens=FILL_MAX_TOKENS)
    parts = [drop_ask_back(keep_sections(r.content or "", {question_key(q) for q in g}, titles))
             for g, r in zip(groups, replies)]
    return "\n\n".join(p for p in [text] + parts if p.strip())
