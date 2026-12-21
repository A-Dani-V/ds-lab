"""Harness programs (``answer_exam(exam, llm, kb)``), their runner, the meta-harness search and the comparison."""

from __future__ import annotations

import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from harness import exams
from harness.config import DATA_DIR
from harness.llm import LLMClient
from harness.programs import evaluate as ev
from harness.programs import meta

#: The comparison's defaults: one fast, reliable, vision-capable model that is not the grader; three official-rubric
#: test exams of different kinds (knowledge, calculation, applied); three other official-rubric exams for the meta
#: search. (Drafted rubrics tell the grader to accept any correct answer: the baseline scored 99 % on three of them,
#: which leaves the search nothing to improve.)
MODEL = "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017"
TEST_EXAMS = ["erfa_metamorphoseundmagmatismusii_s475u9b8", "erfa_physikiii_bfyvac29", "erfa_mineralresourcesi_86watajs"]
SEARCH_EXAMS = ["erfa_mathematikiii_0_pifr77kc", "erfa_mathematikiii_m0kj6fp1", "erfa_oredeposits_wxfi8saf"]
PROGRAMS = Path(__file__).parent


def compare(settings, model: str = MODEL, test: list[str] = TEST_EXAMS, search_exams: list[str] = SEARCH_EXAMS,
            iterations: int = 3, per_iteration: int = 2, n_grades: int = 3) -> Path:
    """Score baseline, RAG, tool calling and the model's own harness on the test exams; return the report path."""
    client, grader = LLMClient(settings, model), LLMClient(settings, exams.DEFAULT_GRADER)
    test_dirs = [exams.EXAMS_DIR / e for e in test]
    root = DATA_DIR / "meta_harness" / f"{exams.model_stem(model).split('_')[-1].lower()}_{date.today()}"
    stem = exams.model_stem(model).split("_")[-1]

    def hand_written() -> dict:
        return {name: ev.evaluate(PROGRAMS / f"{name}.py", client, grader, test_dirs, f"prog-{name}", n_grades)
                for name in ("baseline", "rag", "tools")}

    def model_written() -> dict:
        meta.search(root, client, grader, [exams.EXAMS_DIR / e for e in search_exams], test_dirs, iterations,
                    per_iteration, n_grades)
        return {"meta": ev.evaluate(meta.winner_program(root), client, grader, test_dirs, f"prog-meta-{root.name}",
                                    n_grades)}

    with ThreadPoolExecutor(2) as pool:
        first, second = pool.submit(hand_written), pool.submit(model_written)
        results = first.result() | second.result()

    report = {"model": model, "grader": exams.DEFAULT_GRADER, "test_exams": test, "search_exams": search_exams,
              "meta_archive": str(root.relative_to(DATA_DIR)), "meta_winner": (root / "winner.txt").read_text().strip(),
              "harnesses": {name: ev.summary_row(r) | {"grades": {e: x["scores"] for e, x in r.items()}}
                            for name, r in results.items()}}
    out = DATA_DIR / "runs" / f"harness_comparison_{stem}_{date.today()}"  # no with_suffix: the stem has dots
    json_path, md_path = out.parent / f"{out.name}.json", out.parent / f"{out.name}.md"
    out.parent.mkdir(exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [f"# Harness comparison: {model}\n", (f"Test exams (official rubrics): {', '.join(test)}. Grader "
             f"{exams.DEFAULT_GRADER}, each answer graded {n_grades} times (median). Meta-harness winner: "
             f"{report['meta_winner']} (searched on {', '.join(search_exams)}).\n"),
             "| harness | mean % | " + " | ".join(e.removeprefix("erfa_") for e in test)
             + " | calls | searches | seconds |", "|---" * (5 + len(test)) + "|"]
    for name, row in report["harnesses"].items():
        cells = ("–" if row["per_exam"][e] is None else f"{row['per_exam'][e]:g}" for e in test)
        lines.append(f"| {name} | {row['mean_percent']} | " + " | ".join(cells)
                     + f" | {row['calls']} | {row['searches']} | {row['seconds']} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return md_path


__all__ = ["compare", "statistics"]
