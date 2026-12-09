"""Meta-harness search: the student model writes its own harness.

In the style of the Meta-Harness paper. The seeds (``baseline``, ``rag``, ``tools``) are scored on the *search*
exams. Then each iteration the proposer (the student model itself) reads an archive of every candidate so far
(code, notes, per-exam score, the rubric items it lost with the grader's explanation, how its calls ended) and
writes new candidates; each is checked, run on the search exams and graded. The best candidate on the search exams
wins. The test exams are never shown to the proposer, so the winner's test score is an honest estimate.

Everything is kept in ``Data/meta_harness/<name>/``: ``candidates/<id>/{harness.py, notes.md, status.json,
search/<exam>/{answer.md, trace.json, grade.json}, search/scores.json}``, ``leaderboard.md``, ``proposals/``.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import openai

from harness import exams
from harness.llm import LLMClient
from harness.programs import evaluate as ev
from harness.programs import runtime

SEEDS = ("baseline", "rag", "tools")
PROPOSER_MAX_TOKENS = 32000
#: A candidate with this many words in a row from a search exam's paper is rejected (no copying exam content).
COPY_WORDS = 8
#: How much of each archive part the proposer sees.
MAX_LOST_ITEMS = 12
MAX_EXPLANATION = 300
ANSWER_EXCERPT = 1500

PROPOSER_SYSTEM = """\
You are an expert in designing LLM harnesses: the code around a model that decides which requests are sent, with \
what instructions and context, and how the replies become the final answer. You write clean, working Python."""

INSTRUCTIONS = """\
# Harness search

You improve the harness around a student model that sits written university exams in Earth and Planetary \
Sciences (ETH Zurich, German and English). The student model is fixed: **{model}** (you). Its answer is graded by \
another model against a rubric, item by item. You optimise the mean grade on exams you never see; you only get \
feedback on the search exams below, so look for changes that help on *any* exam of this kind, not fixes for one \
paper. Code that contains 8 or more words in a row from a search exam is rejected: no exam names, topics, facts \
or answers in the code.

## Interface

```python
def answer_exam(exam, llm, kb) -> str:
```

{api}

Code rules (checked before running): imports only from {imports}; no {forbidden}; no attributes starting with \
`_`. The return value is graded as the answer; a crash or an exceeded limit scores 0. Answer each part under its \
label as printed (e.g. "2(a)") so the grader can find it. Every model call takes minutes on long papers and \
replies are cut off by the server after about 15 minutes, so spend calls where they clearly pay off.

## What to write

Reply with exactly two fenced blocks: first ```markdown with the notes (parent candidate, what you changed, the \
evidence from the archive, what you expect), then ```python with the complete, self-contained harness.py. Make \
the candidate test one clear idea that differs from the existing candidates.
"""


def search_dir(root: Path, name: str) -> Path:
    return root / "candidates" / name / "search"


def install_seeds(root: Path) -> None:
    """Copy the built-in programs into the archive as the first candidates."""
    for seed in SEEDS:
        folder = root / "candidates" / f"seed_{seed}"
        if not (folder / "harness.py").exists():
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "harness.py").write_text(runtime.program_text(seed), encoding="utf-8")
            (folder / "notes.md").write_text(f"Seed: the built-in `{seed}` harness.\n", encoding="utf-8")


def copies_exam(code: str, papers: list[str]) -> str | None:
    """Return the first run of ``COPY_WORDS`` words that ``code`` shares with a paper, or None."""
    words = lambda text: re.findall(r"\w+", text.lower())
    shingles = {" ".join(w[i:i + COPY_WORDS]) for p in papers for w in [words(p)] for i in range(len(w) - COPY_WORDS + 1)}
    code_words = words(code)
    for i in range(len(code_words) - COPY_WORDS + 1):
        if (s := " ".join(code_words[i:i + COPY_WORDS])) in shingles:
            return s
    return None


def complete_with_retries(client: LLMClient, messages: list[dict]):
    """The proposer's request, sent again after a server error (waits double each time, as in the runtime)."""
    for attempt in range(runtime.SERVER_RETRIES + 1):
        try:
            return client.complete(messages, max_tokens=PROPOSER_MAX_TOKENS)
        except (openai.InternalServerError, openai.APIConnectionError, RuntimeError) as err:
            if attempt == runtime.SERVER_RETRIES:
                raise
            wait = runtime.RETRY_WAIT * 2 ** attempt
            print(f"  proposer: server error, retrying in {wait} s: {str(err)[:120]}", flush=True)
            time.sleep(wait)


def score_candidate(root: Path, name: str, client: LLMClient, grader: LLMClient, search: list[Path],
                    n_grades: int) -> dict:
    """Run and grade candidate ``name`` on the search exams; save its archive files and return its summary."""
    folder = root / "candidates" / name
    scores_file = search_dir(root, name) / "scores.json"
    if scores_file.exists() and not (cached := json.loads(scores_file.read_text(encoding="utf-8"))).get("ungraded"):
        return cached
    run = f"meta-{root.name}-{name}"
    results = ev.evaluate(folder / "harness.py", client, grader, search, run, n_grades)
    if any(r["percent"] is None for r in results.values()):
        print(f"  {name}: some answers are ungraded; it is scored on the rest and graded again next run", flush=True)
    for exam, result in results.items():
        out = search_dir(root, name) / exam
        out.mkdir(parents=True, exist_ok=True)
        record = result["record"]
        (out / "answer.md").write_text(record.get("answer", ""), encoding="utf-8")
        (out / "trace.json").write_text(json.dumps({k: record.get(k) for k in (
            "error", "traceback", "seconds", "calls", "searches", "usage", "trace")}, indent=2, ensure_ascii=False))
        (out / "grade.json").write_text(json.dumps({k: result.get(k) for k in ("percent", "scores", "total", "grade")},
                                                   indent=2, ensure_ascii=False))
    summary = ev.summary_row(results)
    scores_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")  # with "ungraded", redone next run
    print(f"  {name}: {summary['mean_percent']} % on the search exams {summary['per_exam']}", flush=True)
    return summary


def leaderboard(root: Path) -> list[tuple[str, dict]]:
    """Every scored candidate with its summary, best first; also written to ``leaderboard.md``."""
    rows = []
    for folder in sorted((root / "candidates").iterdir()):
        scores = search_dir(root, folder.name) / "scores.json"
        if scores.exists():
            rows.append((folder.name, json.loads(scores.read_text(encoding="utf-8"))))
    rows.sort(key=lambda r: (-r[1]["mean_percent"], r[1]["calls"]))
    lines = ["# Leaderboard (search exams)\n", ("Mean percent of points; each answer graded 3 times (median). "
             "One run per candidate, so differences of a few points are noise.\n"),
             "| candidate | mean % | per exam | mean calls | mean searches | mean seconds | errors |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {n} | {s['mean_percent']} | {', '.join('–' if v is None else f'{v:g}' for v in s['per_exam'].values())} | {s['calls']} | "
              f"{s['searches']} | {s['seconds']} | {s['errors']} |" for n, s in rows]
    (root / "leaderboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def archive_text(root: Path, rows: list[tuple[str, dict]], detail: int = 3) -> str:
    """The archive as the proposer reads it: leaderboard, every candidate's code and notes, and for the best
    ``detail`` candidates (and the baseline) the lost rubric items, answer openings and how the calls ended."""
    parts = [(root / "leaderboard.md").read_text(encoding="utf-8")]
    detailed = {n for n, _ in rows[:detail]} | {"seed_baseline"}
    for name, summary in rows:
        folder = root / "candidates" / name
        parts.append(f"\n## Candidate {name} (mean {summary['mean_percent']} %)\n\n### notes.md\n"
                     f"{(folder / 'notes.md').read_text(encoding='utf-8').strip()}\n\n### harness.py\n```python\n"
                     f"{(folder / 'harness.py').read_text(encoding='utf-8').strip()}\n```")
        if name not in detailed:
            continue
        for exam_folder in sorted(search_dir(root, name).iterdir()):
            if not exam_folder.is_dir():
                continue
            grade = json.loads((exam_folder / "grade.json").read_text(encoding="utf-8"))
            trace = json.loads((exam_folder / "trace.json").read_text(encoding="utf-8"))
            calls = trace.get("trace", {}).get("calls", [])
            lost = [g for g in ((grade.get("grade") or {}).get("grades") or [])
                    if float(g["awarded_points"]) < float(g["max_points"])][:MAX_LOST_ITEMS]
            parts.append(
                f"\n### {name} on {exam_folder.name}: {grade['percent']} % (grades {grade['scores']} of "
                f"{grade['total']})\nCalls: {len(calls)}, searches: {trace.get('searches')}, seconds: "
                f"{trace.get('seconds')}, error: {trace.get('error')}. How calls ended: "
                f"{[(c['finish_reason'], c['seconds'], len(c['content'])) for c in calls]}\n"
                "Lost points:\n" + "\n".join(
                    f"- {g['rubric_item']} {g['rubric_name']}: {g['awarded_points']}/{g['max_points']} - "
                    f"{g['explanation'][:MAX_EXPLANATION]}" for g in lost)
                + f"\nAnswer opening:\n```\n{(exam_folder / 'answer.md').read_text(encoding='utf-8')[:ANSWER_EXCERPT]}\n```")
    return "\n".join(parts)


def propose(root: Path, client: LLMClient, name: str, rows: list[tuple[str, dict]], papers: list[str]) -> bool:
    """Ask the proposer for candidate ``name``; save it if it passes the checks (one retry). Returns success."""
    folder = root / "candidates" / name
    if (folder / "harness.py").exists():
        return True
    api = runtime.__doc__.split("\n\n", 2)[2]  # the API and limits part of the runtime's docstring
    readme = INSTRUCTIONS.format(model=client.model, api=api, imports=", ".join(sorted(runtime.ALLOWED_IMPORTS)),
                                 forbidden=", ".join(sorted(runtime.FORBIDDEN_NAMES)))
    (root / "README.md").write_text(readme, encoding="utf-8")
    messages = [{"role": "system", "content": PROPOSER_SYSTEM},
                {"role": "user", "content": readme + "\n\n# The archive\n\n" + archive_text(root, rows)
                 + f"\n\nWrite candidate `{name}` now."}]
    proposals = root / "proposals"
    proposals.mkdir(exist_ok=True)
    for attempt in (1, 2):
        print(f"  proposing {name} (attempt {attempt})...", flush=True)
        started = time.monotonic()
        try:
            choice = complete_with_retries(client, messages)
        except Exception as err:  # noqa: BLE001 -- the server kept failing: skip this candidate, the search goes on
            print(f"  {name}: proposer failed: {type(err).__name__}: {str(err)[:150]}", flush=True)
            return False
        text = choice.message.content or ""
        (proposals / f"{name}_{attempt}.md").write_text(
            f"<!-- {round(time.monotonic() - started)} s, finish {choice.finish_reason} -->\n{text}", encoding="utf-8")
        notes = re.search(r"```(?:markdown|md)\n(.*?)```", text, flags=re.DOTALL)
        code = re.search(r"```python\n(.*?)```", text, flags=re.DOTALL)
        problems = ["no ```python block"] if not code else runtime.check_code(code.group(1))
        if code and not problems and (copied := copies_exam(code.group(1), papers)):
            problems = [f"copies exam text: {copied!r}"]
        if not problems:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "harness.py").write_text(code.group(1), encoding="utf-8")
            (folder / "notes.md").write_text(notes.group(1).strip() if notes else "(no notes)", encoding="utf-8")
            (folder / "status.json").write_text(json.dumps({"ok": True, "attempt": attempt}), encoding="utf-8")
            return True
        print(f"  {name}: rejected: {problems}", flush=True)
        messages += [{"role": "assistant", "content": text},
                     {"role": "user", "content": "Your candidate was rejected: " + "; ".join(problems)
                      + ". Fix it and reply again with the two blocks."}]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "status.json").write_text(json.dumps({"ok": False, "problems": problems}), encoding="utf-8")
    return False


def search(root: Path, client: LLMClient, grader: LLMClient, search_exams: list[Path], test_exams: list[Path],
           iterations: int = 3, per_iteration: int = 2, n_grades: int = 3) -> str:
    """Run the whole search; return the winning candidate's name. Resumes from what ``root`` already holds."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "split.json").write_text(json.dumps({"search": [e.name for e in search_exams],
                                                 "test": [e.name for e in test_exams]}, indent=1))
    install_seeds(root)
    papers = [runtime.Exam(e.name, e).paper for e in search_exams]
    def score_all(names: list[str]) -> None:  # candidates of one batch are run and graded at the same time
        with ThreadPoolExecutor(len(names)) as pool:
            list(pool.map(lambda n: score_candidate(root, n, client, grader, search_exams, n_grades), names))

    score_all([f"seed_{seed}" for seed in SEEDS])
    for it in range(1, iterations + 1):
        # Every candidate of an iteration is proposed from the same archive (as in the Meta-Harness paper's
        # batches), then all are scored in parallel.
        rows = leaderboard(root)
        names = [f"i{it:02d}_{'abcdefgh'[k]}" for k in range(per_iteration)]
        proposed = [name for name in names if propose(root, client, name, rows, papers)]  # True if already there
        if proposed:
            score_all(proposed)
    rows = leaderboard(root)
    winner = rows[0][0]
    (root / "winner.txt").write_text(winner + "\n", encoding="utf-8")
    print(f"Winner on the search exams: {winner} ({rows[0][1]['mean_percent']} %)", flush=True)
    return winner


def winner_program(root: Path) -> Path:
    """The winning candidate's harness.py, copied to ``root/winner.py`` for the test run."""
    winner = (root / "winner.txt").read_text(encoding="utf-8").strip()
    shutil.copy(root / "candidates" / winner / "harness.py", root / "winner.py")
    return root / "winner.py"


def default_exam(name: str) -> Path:
    return exams.EXAMS_DIR / name
