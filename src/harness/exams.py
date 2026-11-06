"""Run the exam evaluation: ``take`` has student models answer exams, ``grade`` scores the answers.

Answers go to ``answers/<run>/`` and grades to ``grades/<grader>_<version>/<run>/`` inside each exam folder, so runs
with different harness settings and grades under different marking rules can be compared. Existing results are
skipped unless ``overwrite`` is set. Converting exams to text happens in :mod:`harness.exam_format`.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from harness.agent import Agent
from harness.config import DATA_DIR, ROOT
from harness.exam_format import grading_request, paged_text, question_index, question_paper
from harness.llm import LLMClient
from harness.prompts import GRADING_VERSION, INSTRUCTIONS

EXAMS_DIR = DATA_DIR / "exams"
sys.path.append(str(ROOT / "command_line_scoring"))  # the grader is a git submodule, not a package
import exam_common as ec  # noqa: E402

#: Students sitting the exams unless ``--model`` is given. Run ``harness models`` for what is served.
DEFAULT_MODELS = [
    "CSCS-Inference/swiss-ai/Apertus-v1.5-70B",  # Apertus, Swiss National AI Institute
    "CSCS-Inference/google/gemma-4-31B-it",  # Gemma 4, Google
    "CSCS-Inference/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",  # Nemotron 3, NVIDIA
    "CSCS-Inference/moonshotai/Kimi-K2.7-Code",  # Kimi K2.7, MoonshotAI (the only K2.7 served)
    "CSCS-Inference/zai-org/GLM-5.2",  # GLM 5.2, Zhipu AI
]
#: Grader unless ``--grader`` is given; from a different family than the students. (GLM-5.3 used up its whole
#: output budget on reasoning.)
DEFAULT_GRADER = "RCP-AIaaS/openai/gpt-oss-120b"
#: Output budget for one grading reply, including any hidden reasoning tokens.
GRADER_MAX_TOKENS = 24000


def model_stem(model: str) -> str:
    """Turn a model id into a filename stem, e.g. ``CSCS-Inference_swiss-ai_Apertus-v1.5-70B``."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._-")


def grades_folder(grader: str) -> str:
    """The folder under ``grades/`` for ``grader`` under the current rules, e.g. ``RCP-AIaaS_openai_gpt-oss-120b_v2``."""
    return f"{model_stem(grader)}_{GRADING_VERSION}"


def load(names: list[str] | None) -> list[Path]:
    """Return the named exam folders in ``Data/exams``, or every folder there that has a question paper."""
    return [EXAMS_DIR / name for name in names or []] or sorted(p.parent for p in EXAMS_DIR.glob("*/Questions"))


def take(agent: Agent, model: str, exam_dir: Path, run: str, overwrite: bool, prompt: str = "default") -> None:
    """Have ``agent`` (running ``model``) answer one exam and save ``answers/<run>/<model>.json``.

    ``prompt`` names the instructions in :data:`~harness.prompts.INSTRUCTIONS`. A failing model is reported and
    skipped, so it does not stop the others.
    """
    record_path = exam_dir / "answers" / run / f"{model_stem(model)}.json"
    if record_path.exists() and not overwrite:
        print(f"  {model}: already answered, skipping")
        return
    print(f"  {model}: answering...", flush=True)
    try:
        result = agent.run(INSTRUCTIONS[prompt]["paper"] + question_paper(exam_dir))
    except Exception as err:  # noqa: BLE001
        print(f"  {model}: failed: {type(err).__name__}: {err}", file=sys.stderr)
        return
    if not result.answer.strip():
        print(f"  {model}: no answer after {result.steps} steps (finish_reason {result.finish_reason})", file=sys.stderr)
        return

    record = _record(agent, model, run, prompt, per_question=False) | {
        "finished": result.finished,
        "finish_reason": result.finish_reason,
        "forced_answer": result.forced_answer,
        "steps": result.steps,
        "answer": result.answer,
        "messages": result.messages,
    }
    _save(record_path, record)


def take_per_question(agent: Agent, model: str, exam_dir: Path, run: str, overwrite: bool,
                      prompt: str = "default") -> None:
    """Like :func:`take`, but one request per question in ``Questions/questions.json`` (with the whole paper).

    Answers are joined into ``answer`` and kept per question under ``questions``. The record is saved after each
    question. A rerun asks only the questions that were never asked (or lost their connection): an empty or cut-off
    answer is a result, not something to retry.
    """
    questions = question_index(exam_dir)
    if not questions:
        print(f"  {model}: no Questions/questions.json, skipping")
        return
    record_path = exam_dir / "answers" / run / f"{model_stem(model)}.json"
    old = {} if overwrite or not record_path.exists() else json.loads(record_path.read_text(encoding="utf-8"))
    # Match by position: some papers restart their numbering in every section.
    done = {i: q for i, q in enumerate(old.get("questions", []))
            if not q.get("error", "").startswith("APIConnectionError")
            and i < len(questions) and q["label"] == questions[i]["label"]}
    if len(done) == len(questions):
        print(f"  {model}: already answered, skipping")
        return
    paper = question_paper(exam_dir)
    results = []
    for i, question in enumerate(questions):
        if i in done:
            results.append(done[i])
            continue
        print(f"  {model}: question {question['label']}...", flush=True)
        try:
            result = agent.run(INSTRUCTIONS[prompt]["question"].format(**question) + paper)
            results.append({"label": question["label"], "finished": result.finished,
                            "finish_reason": result.finish_reason, "steps": result.steps,
                            "forced_answer": result.forced_answer,
                            "answer": result.answer, "messages": result.messages})
        except Exception as err:  # noqa: BLE001 -- the other questions go on
            print(f"  {model}: question {question['label']} failed: {type(err).__name__}: {err}", file=sys.stderr)
            results.append({"label": question["label"], "finished": False, "finish_reason": None, "steps": 0,
                            "answer": "", "messages": [], "error": f"{type(err).__name__}: {err}"})
        if not results[-1]["answer"].strip():
            print(f"  {model}: question {question['label']}: no answer "
                  f"(finish_reason {results[-1]['finish_reason']})", file=sys.stderr)
        # Save after every question, failures included, so a rerun knows what was already asked.
        unfinished = [r for r in results if not (r["finished"] and r["answer"].strip())]
        _save(record_path, _record(agent, model, run, prompt, per_question=True) | {
            "finished": len(results) == len(questions) and not unfinished,
            "finish_reason": unfinished[0]["finish_reason"] if unfinished else "stop",
            "steps": sum(r["steps"] for r in results),
            "answer": "\n\n".join(r["answer"] for r in results if r["answer"].strip()),
            "questions": results,
        })


def _record(agent: Agent, model: str, run: str, prompt: str, per_question: bool) -> dict:
    """The first fields of an answer record: who answered, in which run, through which harness settings."""
    return {
        "model": model,
        "run": run,
        "harness": {
            "system_prompt": agent.system_prompt,
            "tools": agent.tools.names(),
            "max_steps": agent.max_steps,
            "prompt": prompt,
            "per_question": per_question,
            "reply_seconds": getattr(agent.llm, "reply_seconds", None),
        },
    }


def _save(record_path: Path, record: dict) -> None:
    """Write an answer record as indented JSON."""
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))


def grade_answer(grader: LLMClient, config: ec.Config, rubric_text: str, name: str, answer: str) -> dict:
    """Score one student's answer; return the validated result. Raises ``ValueError`` for an unusable reply."""
    choice = grader.complete(
        [{"role": "system", "content": ec.generated_prompt(config)},
         {"role": "user", "content": grading_request(rubric_text, name, answer)}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "exam_grade", "strict": True, "schema": ec.output_schema(config)}},
        max_tokens=GRADER_MAX_TOKENS,
    )
    if choice.finish_reason == "length":
        raise ValueError(f"reply cut off at {GRADER_MAX_TOKENS} tokens (reasoning models can spend them all thinking)")
    result = ec.strict_loads(choice.message.content or "")
    # Graders often mistype the long rubric names they echo back, so take name and maximum from the manifest.
    items = {item.label: item for item in config.items}
    for g in result.get("grades", []) if isinstance(result, dict) else []:
        if isinstance(g, dict) and g.get("rubric_item") in items:
            g.update(items[g["rubric_item"]].record())
    return ec.validate_result(result, config)


def grade(grader: LLMClient, exam_dir: Path, overwrite: bool) -> None:
    """Score every answer of one exam (``answers/<run>/<model>.json``) into ``grades/<grader>_<version>/<run>/<model>.json``.

    Prints each total. An exam without grading files (``exam_config.json``) is skipped. Existing grades are kept
    unless ``overwrite``; a failing answer is reported and skipped.
    """
    if not (exam_dir / "exam_config.json").exists():
        print("  no rubric yet, skipping")
        return
    config = ec.load_config(exam_dir / "exam_config.json")
    rubric_text = paged_text(config.file("rubric"))
    for answer_path in sorted((exam_dir / "answers").glob("*/*.json")):
        name = f"{answer_path.parent.name}/{answer_path.stem}"
        target = exam_dir / "grades" / grades_folder(grader.model) / answer_path.parent.name / answer_path.name
        if overwrite or not target.exists():
            answer = json.loads(answer_path.read_text(encoding="utf-8"))["answer"]
            if not answer.strip():  # a per-question record where every question failed
                print(f"  {name}: no answer, skipping")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            print(f"  {name}: grading...", flush=True)
            try:
                target.write_bytes(ec.json_bytes(grade_answer(grader, config, rubric_text, name, answer)))
            except Exception as err:  # noqa: BLE001 -- e.g. an invalid reply or an API error; the others go on
                print(f"  {name}: no grade: {err}", file=sys.stderr)
                continue
        grades = ec.load_json(target)["grades"]
        points = ec.exact_sum(ec.number(g["awarded_points"], g["rubric_item"]) for g in grades)
        print(f"    {ec.numeric(points):g} / {ec.numeric(config.total):g}  {name}")
