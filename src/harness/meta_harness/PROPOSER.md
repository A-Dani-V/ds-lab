# Harness search: instructions for the proposer

You improve the *harness* around a student model that sits written university exams in Earth and Planetary
Sciences (ETH Zurich, German and English). A harness is a Python file that decides how the exam is put to the model:
which requests are sent, with what instructions and context, and how the replies are turned into the final answer.
The student model is fixed: **{model}**. Its answers are graded by another model against a rubric.

This folder is the archive of the search so far. Each iteration you read it and write **{new} new candidates**.

## What you are optimising

The mean grade (percent of points) on exams the search never sees. You only get feedback on the search exams below,
so look for changes that should help on *any* exam of this kind: general strategies, not fixes for one paper.
Candidates that contain text copied from the search exams (8 or more words in a row) are rejected automatically;
do not put exam names, topics, keywords, facts or answers specific to these exams into the code.

## The archive

- `leaderboard.md`: every candidate with its mean grade on the search exams, cost and status. Start here.
- `candidates/<id>/harness.py`: the candidate's code; `notes.md`: what it tried and why.
- `candidates/<id>/search/<exam>/`: one directory per search exam:
  - `answer.md`: the final answer that was graded;
  - `trace.json`: every model call (messages sent, reply, hidden reasoning, how it ended, seconds), every
    knowledge-base search, the number of calls, and the error if the harness crashed;
  - `grade.json`: the grade per rubric item (`awarded_points`, `max_points`, the grader's `explanation`).
  - `candidates/<id>/search/scores.json`: the summary per exam.
- `candidates/<id>/status.json`: whether the candidate passed the checks (and why not).

Compare strong and weak candidates on the same exam, and read the grader's explanations for lost points: they say
what the grader wanted and what the answer did. Look at the traces to see how long calls take and where replies
were cut off or empty.

## Interface

```python
def answer_exam(exam, llm, kb) -> str:
```

- `exam.name`, `exam.paper` (the question paper as text, with `--- PDF p. N ---` page markers),
  `exam.questions` (the top-level questions as `[{{"label": ..., "start": first words}}]`; may be empty).
- `llm(messages, **options)` sends one chat request (OpenAI message format) and returns a reply with `.content`,
  `.reasoning`, `.finish_reason`, `.tool_calls`, `.forced`. Options: `temperature`, `top_p`, `max_tokens`, `tools`,
  `tool_choice`. `llm.many([messages, ...], **options)` sends several at once (4 in parallel) and returns the
  replies in order. `llm.calls_left` is the remaining budget.
- `kb.search(query, db="wikipedia", k=5)` returns `[{{"source": ..., "text": ...}}]` (BM25, English corpora;
  German queries find little). Databases: {databases}.

Limits per exam: {max_calls} model calls (more raises an error, so the harness should stay within it), {max_searches}
searches, {reply_seconds} s per reply (a reply that runs out of time is followed by one forced request for the final
answer, which uses a second call), {exam_minutes} minutes in total. The return value is graded as the answer; a crash
or timeout scores 0. The API key allows only 14 requests per minute for everything (students and grader together),
so every model call makes the search slower: a candidate with 8 calls per exam takes about four times as long to
evaluate as one with 2. Spend calls where they clearly pay off (around 12 per exam at most). Answer each part under its label as printed (e.g. "2(a)"), so the grader can find it.

Code rules (checked before running): imports only from {imports}, plus `from harness.prompts import ...`;
no `open`, `exec`, `eval`, `getattr`, file or network access, and no attributes starting with `_`.

## What to write

Create **{new}** new folders `candidates/i{iteration:02d}_<letter>_<short-name>/` (letters a, b, ...), each with:

- `harness.py`: the candidate (self-contained; copying code from other candidates is fine);
- `notes.md`: the parent candidate(s), what you changed, the evidence for it (which exams, what the grader said),
  and what you expect.

Do not change anything else in this folder. Make the candidates different from each other so each one tests an idea.
Do not run anything; the search runs and grades your candidates after you finish. Work quickly: about 20 minutes.
