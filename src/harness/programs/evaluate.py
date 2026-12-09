"""Answer and grade exams with harness programs, and compare their scores.

Answers go to ``Data/exams/<exam>/answers/<run>/<model>.json`` (the program's record with its full trace), grades
to ``grades/<grader>_<version>/<run>/<model>.json``. Each answer is graded ``n`` times by the grader; the grade with
the median total is kept, and all totals are saved next to it as ``<model>.scores.json``.
"""

from __future__ import annotations

import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from harness import exams
from harness.exam_format import paged_text
from harness.llm import LLMClient
from harness.programs.runtime import run_program

ec = exams.ec


def answer(program: Path, client: LLMClient, exam_dir: Path, run: str, overwrite: bool = False) -> dict:
    """Run ``program`` on one exam and save its record as ``answers/<run>/<model>.json`` (kept if it exists)."""
    path = exam_dir / "answers" / run / f"{exams.model_stem(client.model)}.json"
    if path.exists() and not overwrite:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not record.get("error") and record.get("answer", "").strip():
            return record
    print(f"  {run}: answering {exam_dir.name}...", flush=True)
    record = run_program(program, client, exam_dir) | {"run": run, "harness": {"program": program.name}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    status = f"error: {record['error']}" if record.get("error") else f"{len(record['answer'])} chars"
    print(f"  {run}: {exam_dir.name}: {record['calls']} calls, {record['searches']} searches, "
          f"{record['seconds']} s, {status}", flush=True)
    return record


#: Rounds of ``n`` gradings tried before an answer is left ungraded.
GRADE_ROUNDS = 3


def grade(grader: LLMClient, exam_dir: Path, run: str, model: str, n: int = 3, overwrite: bool = False) -> dict:
    """Grade one answer ``n`` times; save the median grade and return ``{"percent", "scores", "grade"}``."""
    target = exam_dir / "grades" / exams.grades_folder(grader.model) / run / f"{exams.model_stem(model)}.json"
    scores_path = target.with_suffix(".scores.json")
    answer_path = exam_dir / "answers" / run / f"{exams.model_stem(model)}.json"
    if scores_path.exists() and not overwrite and scores_path.stat().st_mtime >= answer_path.stat().st_mtime:
        return json.loads(scores_path.read_text(encoding="utf-8"))
    record = json.loads((exam_dir / "answers" / run / f"{exams.model_stem(model)}.json").read_text(encoding="utf-8"))
    config = ec.load_config(exam_dir / "exam_config.json")
    total = float(ec.numeric(config.total))
    if not record.get("answer", "").strip():
        result = {"percent": 0.0, "scores": [0.0], "total": total, "grade": None, "note": "no answer"}
    else:
        rubric = paged_text(config.file("rubric"))

        def one(_: int) -> tuple[float, dict] | None:
            try:
                g = exams.grade_answer(grader, config, rubric, f"{run}/{exams.model_stem(model)}", record["answer"])
            except Exception as err:  # noqa: BLE001 -- the other gradings count
                print(f"  grading {exam_dir.name} {run} failed: {err}", file=sys.stderr)
                return None
            return float(sum(ec.numeric(ec.number(x["awarded_points"], x["rubric_item"])) for x in g["grades"])), g

        graded = []
        for _ in range(GRADE_ROUNDS):  # a round in which every grading failed is tried again
            graded = [x for x in ThreadPoolExecutor(n).map(one, range(n)) if x]
            if graded:
                break
        if not graded:  # ungraded, not 0: left out of the mean, and graded again on the next run
            return {"percent": None, "scores": [], "total": total, "grade": None, "note": "no usable grade"}
        graded.sort(key=lambda x: x[0])
        points, median = graded[len(graded) // 2]
        result = {"percent": round(100 * points / total, 1), "scores": [round(p, 2) for p, _ in graded],
                  "total": total, "grade": median}
    target.parent.mkdir(parents=True, exist_ok=True)
    if result["grade"]:
        target.write_bytes(ec.json_bytes(result["grade"]))
    scores_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def evaluate(program: Path, client: LLMClient, grader: LLMClient, exam_dirs: list[Path], run: str,
             n_grades: int = 3) -> dict[str, dict]:
    """Answer and grade every exam (in parallel) and return ``{exam: {"percent", "record", "scores"}}``."""
    def one(exam_dir: Path) -> tuple[str, dict]:
        record = answer(program, client, exam_dir, run)
        result = grade(grader, exam_dir, run, client.model, n=n_grades)
        return exam_dir.name, result | {"record": record}

    with ThreadPoolExecutor(len(exam_dirs)) as pool:
        return dict(pool.map(one, exam_dirs))


def summary_row(results: dict[str, dict]) -> dict:
    """Mean percent, calls, searches and seconds over the exams of one evaluation."""
    def mean(key: str) -> float:
        return round(statistics.mean(r["record"].get(key, 0) or 0 for r in results.values()), 1)
    graded = [r["percent"] for r in results.values() if r["percent"] is not None]
    return {"mean_percent": round(statistics.mean(graded), 1) if graded else 0.0,
            "ungraded": len(results) - len(graded),
            "per_exam": {e: r["percent"] for e, r in results.items()},
            "calls": mean("calls"), "searches": mean("searches"), "seconds": mean("seconds"),
            "errors": sum(bool(r["record"].get("error")) for r in results.values())}
