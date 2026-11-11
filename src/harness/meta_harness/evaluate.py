"""Run one candidate on a set of exams and grade the answers with the v2 rules.

Each exam runs in its own process (``python -m harness.meta_harness.runtime``) with a wall-clock limit; its answer
is then graded ``GRADINGS`` times like ``harness grade`` does (the median counts). Results go to ``<out>/<exam>/`` (``answer.md``, ``trace.json``,
``grade.json``) and a summary to ``<out>/scores.json``. A crash or timeout counts as 0 points; an answer
the grader could not grade (after retries) is left out of the mean and graded again on the next run.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, median
from typing import Any

from harness.exam_format import paged_text
from harness.exams import EXAMS_DIR, ec, grade_answer
from harness.llm import LLMClient

#: Independent gradings per answer; the exam's score is their median (one grading varies by ~14 points per exam).
GRADINGS = 3
#: Grading attempts per answer; between attempts the wait grows by a minute (rate limits, dropped connections).
GRADING_ATTEMPTS = 6

#: Errors that are the API's fault, not the candidate's: such an exam is run once more.
INFRASTRUCTURE_ERRORS = ("RateLimitError", "APIConnectionError", "InternalServerError")

#: Wall-clock limit for one candidate on one exam.
EXAM_SECONDS = 40 * 60


def _run_exam(candidate: Path, exam: str, model: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run([sys.executable, "-m", "harness.meta_harness.runtime", str(candidate), exam, model, str(out)],
                       timeout=EXAM_SECONDS, capture_output=True, check=False)
    except subprocess.TimeoutExpired:
        (out / "trace.json").write_text(json.dumps({"exam": exam, "error": f"timeout after {EXAM_SECONDS} s"}),
                                        encoding="utf-8")


def _grade_exam(grader: LLMClient, exam: str, out: Path) -> dict[str, Any]:
    exam_dir = EXAMS_DIR / exam
    config = ec.load_config(exam_dir / "exam_config.json")
    answer_path = out / "answer.md"
    answer = answer_path.read_text(encoding="utf-8") if answer_path.exists() else ""
    trace_path = out / "trace.json"
    trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.exists() else {"error": "no trace"}
    row = {"exam": exam, "percent": 0.0, "calls": trace.get("calls", 0), "searches": trace.get("searches", 0),
           "seconds": trace.get("seconds"), "answer_chars": len(answer), "error": bool(trace.get("error"))}
    if not answer.strip():
        return row
    percents = []
    for i in range(GRADINGS):
        grade_path = out / ("grade.json" if i == 0 else f"grade_{i + 1}.json")
        if grade_path.exists():
            result = json.loads(grade_path.read_text(encoding="utf-8"))
        else:
            result = None
            for attempt in range(GRADING_ATTEMPTS):
                try:
                    result = grade_answer(grader, config, paged_text(config.file("rubric")), out.name, answer)
                    break
                except Exception as err:  # noqa: BLE001 -- rate limit, connection, or an unusable reply: wait, retry
                    row["grading_error"] = type(err).__name__
                    time.sleep(60 * (attempt + 1))
            if result is None:
                row["percent"] = None  # not graded: left out of the mean and graded again on the next run
                return row
            row.pop("grading_error", None)
            grade_path.write_bytes(ec.json_bytes(result))
        points = ec.exact_sum(ec.number(g["awarded_points"], g["rubric_item"]) for g in result["grades"])
        percents.append(round(100 * float(ec.numeric(points)) / float(ec.numeric(config.total)), 2))
    row["percents"] = percents
    row["percent"] = median(percents)
    return row


def evaluate(candidate: Path, exams: list[str], model: str, out_root: Path, grader: LLMClient,
             parallel: int = 6) -> dict[str, Any]:
    """Run and grade ``candidate`` on ``exams``; write and return the summary (mean percent and cost)."""
    def one(exam: str) -> dict[str, Any]:
        out = out_root / exam
        trace = out / "trace.json"
        if not trace.exists():
            _run_exam(candidate, exam, model, out)
            error = json.loads(trace.read_text(encoding="utf-8")).get("error") or "" if trace.exists() else ""
            if any(name in error for name in INFRASTRUCTURE_ERRORS):
                trace.unlink()
                _run_exam(candidate, exam, model, out)
        return _grade_exam(grader, exam, out)

    with ThreadPoolExecutor(parallel) as pool:
        rows = list(pool.map(one, exams))
    summary = {
        "candidate": candidate.parent.name, "model": model, "exams": len(rows),
        "mean_percent": round(mean([r["percent"] for r in rows if r["percent"] is not None] or [0]), 2),
        "ungraded": sum(r["percent"] is None for r in rows),
        "mean_calls": round(mean(r["calls"] for r in rows), 1),
        "mean_answer_chars": round(mean(r["answer_chars"] for r in rows)),
        "errors": sum(r["error"] for r in rows), "per_exam": rows,
    }
    (out_root / "scores.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary
