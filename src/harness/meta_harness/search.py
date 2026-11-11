"""The harness search loop: seed, propose, check, evaluate, repeat; then validate and test the best candidates.

    python -m harness.meta_harness.search --name NAME --proposer "COMMAND" --until 05:15 [options]

The archive is ``Data/meta_harness/<NAME>/``. ``--proposer`` is a shell command run in the archive folder once per
iteration, with ``ITERATION`` and ``NEW_CANDIDATES`` in its environment; it should read ``README.md`` there and write
new folders under ``candidates/``. Search results go to ``candidates/<id>/search/``; the held-out runs go to
``heldout/validation/<id>/`` and ``heldout/test/<model>/<id>/``, which the proposer must not be able to read.
The scores of every stage are in ``results.json`` and ``results.md``. Rerunning with the same name resumes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from harness.config import DATA_DIR, Settings
from harness.exams import DEFAULT_GRADER
from harness.llm import LLMClient
from harness.meta_harness import runtime, sandbox
from harness.meta_harness.evaluate import EXAM_SECONDS, GRADINGS, evaluate
from harness.meta_harness.splits import splits

SEEDS_DIR = Path(__file__).parent / "seeds"
PROPOSER_SECONDS = 45 * 60


def log(message: str) -> None:
    """Print a timestamped progress line (names, counts and scores only)."""
    print(f"{datetime.now():%H:%M:%S} {message}", flush=True)


def deadline(clock: str) -> datetime:
    """The time ``HH:MM`` nearest to now within the next 12 hours or the last 12 (then it has already passed)."""
    now = datetime.now()
    hour, minute = map(int, clock.split(":"))
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target - now > timedelta(hours=12):
        target -= timedelta(days=1)
    elif now - target > timedelta(hours=12):
        target += timedelta(days=1)
    return target


class Search:
    """One harness search and its archive folder."""

    def __init__(self, name: str, model: str, new: int, parallel: int, seeds: list[str] | None = None,
                 focus: str = "", control: str = "seed_baseline") -> None:
        self.root = DATA_DIR / "meta_harness" / name
        self.candidates = self.root / "candidates"
        self.model, self.new, self.parallel = model, new, parallel
        self.seeds, self.focus, self.control = seeds, focus, control
        self.split = splits()
        self.grader = LLMClient(Settings.from_env(), DEFAULT_GRADER)
        self.leaks = sandbox.LeakCheck(self.split["search"] + self.split["validation"])
        self.results_path = self.root / "results.json"

    # --- archive -------------------------------------------------------------------------------------------------

    def setup(self) -> None:
        """Create the archive with the proposer's README and the seed candidates (keeps an existing archive)."""
        self.candidates.mkdir(parents=True, exist_ok=True)
        (self.root / "split.json").write_text(json.dumps({"search": self.split["search"]}, indent=1))
        for seed in sorted(SEEDS_DIR.glob("*.py")):
            folder = self.candidates / f"seed_{seed.stem}"
            if seed.stem == "__init__" or (self.seeds is not None and seed.stem not in self.seeds):
                continue
            if not folder.exists():
                folder.mkdir()
                shutil.copy(seed, folder / "harness.py")
                (folder / "notes.md").write_text(f"Hand-written seed. {seed.read_text().split(chr(10))[0].strip('\"')}\n")
        self.write_readme(iteration=0)

    def write_readme(self, iteration: int) -> None:
        text = (Path(__file__).parent / "PROPOSER.md").read_text().format(
            model=self.model, new=self.new, iteration=iteration, databases=", ".join(runtime.KnowledgeBase.databases),
            max_calls=runtime.MAX_CALLS, max_searches=runtime.MAX_SEARCHES, reply_seconds=runtime.REPLY_SECONDS,
            exam_minutes=EXAM_SECONDS // 60, imports=", ".join(sorted(sandbox.ALLOWED_IMPORTS - {"__future__"})))
        if self.focus:
            text += "\n## Focus of this search\n\n" + self.focus.strip() + "\n"
        (self.root / "README.md").write_text(text)

    def pending(self) -> list[Path]:
        """Candidate folders with a harness.py that have not been checked yet."""
        return sorted(p for p in self.candidates.iterdir()
                      if (p / "harness.py").exists() and not (p / "status.json").exists())

    def scored(self) -> list[dict[str, Any]]:
        """Search summaries of all evaluated candidates, best first."""
        rows = [json.loads(p.read_text()) for p in self.candidates.glob("*/search/scores.json")]
        return sorted(rows, key=lambda r: -r["mean_percent"])

    # --- stages --------------------------------------------------------------------------------------------------

    def check_and_evaluate(self, folder: Path) -> None:
        """Check one candidate and, if it passes, evaluate it on the search exams."""
        problems = sandbox.check(folder / "harness.py", self.leaks)
        (folder / "status.json").write_text(json.dumps({"valid": not problems, "problems": problems}, indent=1))
        if problems:
            log(f"{folder.name}: rejected ({len(problems)} problems)")
            return
        log(f"{folder.name}: evaluating on {len(self.split['search'])} search exams")
        summary = evaluate(folder / "harness.py", self.split["search"], self.model, folder / "search", self.grader,
                           self.parallel)
        log(f"{folder.name}: {summary['mean_percent']:.1f}% (calls {summary['mean_calls']}, errors {summary['errors']}, "
            f"ungraded {summary['ungraded']})")
        self.write_leaderboard()

    def regrade(self) -> None:
        """Grade again the search answers whose grading failed earlier, and update those summaries."""
        def needs_grading(scores: Path) -> bool:
            rows = json.loads(scores.read_text())["per_exam"]
            return any(r.get("grading_error") or r["percent"] is None
                       or (r["answer_chars"] and len(r.get("percents", [])) < GRADINGS) for r in rows)

        def one(scores: Path) -> None:
            folder = scores.parent.parent
            summary = evaluate(folder / "harness.py", self.split["search"], self.model, scores.parent, self.grader,
                               self.parallel)
            log(f"{folder.name}: regraded, {summary['mean_percent']:.1f}% ({summary['ungraded']} ungraded)")

        todo = [p for p in sorted(self.candidates.glob("*/search*/scores.json")) if needs_grading(p)]
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(one, todo))
        self.write_leaderboard()

    def evaluate_pending(self) -> int:
        """Check and evaluate all new candidates, two at a time; return how many there were."""
        folders = self.pending()
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(self.check_and_evaluate, folders))
        return len(folders)

    def write_leaderboard(self) -> None:
        lines = ["# Leaderboard (search exams)", "",
                 "Mean over the graded exams; `ungraded` exams (grader failures) are graded again later. Scores are "
                 "noisy: each answer is graded 3 times (median per exam), yet the same harness run twice can still differ by "
                 "several points (see the `noise_*` copies), so "
                 "small differences mean little; candidates with a `search_repeat/` run show the mean of both.", "",
                 "| candidate | mean % | mean calls | mean answer chars | errors | ungraded |",
                 "|---|---|---|---|---|---|"]
        for r in self.scored():
            repeat = self.candidates / r["candidate"] / "search_repeat" / "scores.json"
            if repeat.exists():
                r["mean_percent"] = (r["mean_percent"] + json.loads(repeat.read_text())["mean_percent"]) / 2
            lines.append(f"| {r['candidate']} | {r['mean_percent']:.1f} | {r['mean_calls']} | "
                         f"{r['mean_answer_chars']} | {r['errors']} | {r.get('ungraded', 0)} |")
        rejected = [p.name for p in sorted(self.candidates.iterdir())
                    if (p / "status.json").exists() and not json.loads((p / "status.json").read_text())["valid"]]
        if rejected:
            lines += ["", "Rejected by the checks (see their status.json): " + ", ".join(rejected)]
        (self.root / "leaderboard.md").write_text("\n".join(lines) + "\n")

    def propose(self, iteration: int, command: str) -> None:
        """Run the proposer command once in the archive folder."""
        self.write_readme(iteration)
        logs = self.root / "proposer_logs"
        logs.mkdir(exist_ok=True)
        env = {**os.environ, "ITERATION": str(iteration), "NEW_CANDIDATES": str(self.new)}
        log(f"iteration {iteration}: proposing")
        try:
            done = subprocess.run(command, shell=True, cwd=self.root, env=env, capture_output=True, text=True,
                                  timeout=PROPOSER_SECONDS)
            (logs / f"iteration_{iteration:02d}.log").write_text(done.stdout[-20000:] + "\n" + done.stderr[-5000:])
            log(f"iteration {iteration}: proposer exited with {done.returncode}")
        except subprocess.TimeoutExpired:
            log(f"iteration {iteration}: proposer timed out")

    def search_mean(self, name: str) -> float:
        """Mean search score of a candidate over all its search runs (the first and any repeat)."""
        runs = [json.loads(p.read_text())["mean_percent"]
                for p in (self.candidates / name / d / "scores.json" for d in ("search", "search_repeat")) if p.exists()]
        return sum(runs) / len(runs)

    def heldout(self, top: int, models: list[str], repeats: int = 1) -> None:
        """Pick a winner robustly and test it.

        Scores of one run vary by several points, so: the best ``top + 2`` candidates and the control are run on the search
        exams again (ranked by the mean of both runs); the best ``top`` and the best seed are run on the validation
        exams; the winner has the best mean over all drafted exams (search runs and validation, weighted by exam
        count). The winner and the baseline seed are then run ``repeats`` times on the test exams with every model.
        """
        results = json.loads(self.results_path.read_text()) if self.results_path.exists() else {}
        proposed = [r["candidate"] for r in self.scored() if not r["candidate"].startswith("noise_")]
        def repeat(name: str) -> None:
            if not (self.candidates / name / "search_repeat" / "scores.json").exists():
                log(f"search repeat: {name}")
                summary = evaluate(self.candidates / name / "harness.py", self.split["search"], self.model,
                                   self.candidates / name / "search_repeat", self.grader, self.parallel)
                log(f"search repeat: {name}: {summary['mean_percent']:.1f}%")

        with ThreadPoolExecutor(3) as pool:
            list(pool.map(repeat, list(dict.fromkeys(proposed[:top + 2] + [c for c in [self.control] if c in proposed]))))
        names = [r["candidate"] for r in self.scored() if not r["candidate"].startswith("noise_")]
        results["search"] = {n: round(self.search_mean(n), 2) for n in names}
        proposed = sorted((n for n in names if not n.startswith("seed_")), key=lambda n: -results["search"][n])
        seeds = sorted((n for n in names if n.startswith("seed_")), key=lambda n: -results["search"][n])
        shortlist = list(dict.fromkeys(proposed[:top] + seeds[:1] + ([self.control] if self.control in names else [])))
        results["validation"] = results.get("validation", {})
        def validate(name: str) -> None:
            if name not in results["validation"]:
                log(f"validation: {name}")
                summary = evaluate(self.candidates / name / "harness.py", self.split["validation"], self.model,
                                   self.root / "heldout" / "validation" / name, self.grader, self.parallel)
                results["validation"][name] = summary["mean_percent"]
                log(f"validation: {name}: {summary['mean_percent']:.1f}%")
                self.save_results(results)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(validate, shortlist))
        n_search, n_val = len(self.split["search"]), len(self.split["validation"])
        results["drafted"] = {n: round((results["search"][n] * n_search + v * n_val) / (n_search + n_val), 2)
                              for n, v in results["validation"].items()}
        winner = max(results["drafted"], key=results["drafted"].get)
        results["winner"] = winner
        self.save_results(results)
        finalists = list(dict.fromkeys([winner, self.control]))
        results["test_runs"] = results.get("test_runs", {})
        jobs = [(run, model, name) for run in range(1, repeats + 1) for model in models for name in finalists
                if len(results["test_runs"].get(f"{model} | {name}", [])) < run]

        def test(job: tuple[int, str, str]) -> None:
            run, model, name = job
            log(f"test run {run}: {name} with {model}")
            out = self.root / "heldout" / "test" / model.replace("/", "_") / name / f"run{run}"
            summary = evaluate(self.candidates / name / "harness.py", self.split["test"], model, out, self.grader,
                               self.parallel)
            results["test_runs"].setdefault(f"{model} | {name}", []).append(summary["mean_percent"])
            results["test"] = {k: round(sum(v) / len(v), 2) for k, v in results["test_runs"].items()}
            log(f"test run {run}: {name} with {model}: {summary['mean_percent']:.1f}%")
            self.save_results(results)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(test, jobs))

    def save_results(self, results: dict[str, Any]) -> None:
        self.results_path.write_text(json.dumps(results, indent=1))
        lines = ["# Harness search results", "", f"Student model during search: {self.model}", ""]
        for stage in ("search", "validation", "drafted", "test"):
            if results.get(stage):
                lines += [f"## {stage}", "", "| candidate | mean % |", "|---|---|"]
                lines += [f"| {k} | {v:.1f} |" for k, v in sorted(results[stage].items(), key=lambda kv: -kv[1])]
                lines.append("")
        if results.get("winner"):
            lines.append(f"Winner (best mean over all drafted exams): **{results['winner']}**")
        if results.get("test_runs"):
            lines += ["", "Test runs: " + "; ".join(f"{k}: {v}" for k, v in results["test_runs"].items())]
        (self.root / "results.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", required=True, help="Archive name under Data/meta_harness/.")
    parser.add_argument("--model", default="CSCS-Inference/swiss-ai/Apertus-v1.5-70B", help="Student model.")
    parser.add_argument("--proposer", required=True, help="Shell command run in the archive once per iteration.")
    parser.add_argument("--until", required=True, help="Clock time (HH:MM) after which no new iteration starts.")
    parser.add_argument("--new", type=int, default=2, help="New candidates per iteration.")
    parser.add_argument("--parallel", type=int, default=6, help="Exams evaluated at once per candidate.")
    parser.add_argument("--top", type=int, default=3, help="Proposed candidates validated at the end.")
    parser.add_argument("--test-model", action="append", help="Models for the final test (default: --model).")
    parser.add_argument("--seeds", help="Comma-separated seed names to start from (default: all in seeds/).")
    parser.add_argument("--focus", help="File with extra instructions for the proposer, appended to its README.")
    parser.add_argument("--control", default="seed_baseline", help="Candidate always validated and tested.")
    parser.add_argument("--test-repeats", type=int, default=1, help="Runs per finalist and model on the test exams.")
    args = parser.parse_args()

    end = deadline(args.until)
    search = Search(args.name, args.model, args.new, args.parallel,
                    seeds=args.seeds.split(",") if args.seeds else None,
                    focus=Path(args.focus).read_text() if args.focus else "", control=args.control)
    search.setup()
    search.regrade()
    search.evaluate_pending()  # seeds, or candidates left over from an interrupted run
    iteration = 1 + max([int(p.name[1:3]) for p in search.candidates.glob("i[0-9][0-9]_*")] or [0])
    empty = 0
    while datetime.now() < end and empty < 3:
        search.propose(iteration, args.proposer)
        empty = 0 if search.evaluate_pending() else empty + 1
        iteration += 1
        search.regrade()
    log("search finished; held-out evaluation")
    search.heldout(args.top, args.test_model or [args.model], args.test_repeats)
    log("done")


if __name__ == "__main__":
    main()
