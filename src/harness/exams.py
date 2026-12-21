"""Run the exam evaluation: ``take`` has student models answer exams, ``grade`` scores the answers.

Answers go to ``answers/<run>/`` and grades to ``grades/<grader>_<version>/<run>/`` inside each exam folder, so runs
with different harness settings and grades under different marking rules can be compared. Existing results are
skipped unless ``overwrite`` is set. Converting exams to text happens in :mod:`harness.exam_format`.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from harness.agent import Agent
from harness.config import DATA_DIR, ROOT
from harness.exam_format import (
    PAGE_DPI,
    grading_request,
    paged_text,
    pdf_content,
    question_index,
    question_paper,
    question_segment,
    without_images,
)
from harness.llm import LLMClient
from harness.prompts import (
    ANSWER_NOW_PROMPT,
    CONTINUE_PROMPT,
    END_MARKER,
    GRADING_VERSION,
    INSTRUCTIONS,
)

EXAMS_DIR = DATA_DIR / "exams"
sys.path.append(str(ROOT / "command_line_scoring"))  # the grader is a git submodule, not a package
import exam_common as ec

#: Students sitting the exams unless ``--model`` is given. Run ``harness models`` for what is served.
DEFAULT_MODELS = [
    "CSCS-Inference/google/gemma-4-31B-it",  # Gemma 4, Google
    "CSCS-Inference/zai-org/GLM-5.3",  # GLM 5.3, Zhipu AI
    "RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017",  # DeepSeek V4.1 Flash (1017)
    "CSCS-Inference/Qwen/Qwen3.8-27B-FP8",  # Qwen 3.8, Alibaba
    "CSCS-Inference/swiss-ai/Apertus-v1.5-70B",  # Apertus, Swiss National AI Institute
    "RCP-AIaaS/moonshotai/Kimi-K3.1-Pro",  # Kimi, MoonshotAI (K2.7 is no longer served; K3.1-Pro replaces it)
    "RCP-AIaaS/openai/gpt-oss-120b",  # GPT-OSS, OpenAI (also the grader, so its own scores are self-graded)
]
#: Grader unless ``--grader`` is given. It is also one of the students, so flag gpt-oss-120b's own scores as
#: self-graded. (GLM-5.3 used up its whole output budget on reasoning when tried as grader.)
DEFAULT_GRADER = "RCP-AIaaS/openai/gpt-oss-120b"
#: Output budget for one grading reply, including any hidden reasoning tokens.
GRADER_MAX_TOKENS = 24000
#: A grade whose reply is unusable (often cut off by the server's stream limit) is requested this often in all.
GRADE_ATTEMPTS = 3


def model_stem(model: str) -> str:
    """Turn a model id into a filename stem, e.g. ``CSCS-Inference_swiss-ai_Apertus-v1.5-70B``."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model).strip("._-")


def grades_folder(grader: str) -> str:
    """The folder under ``grades/`` for ``grader`` under the current rules, e.g. ``RCP-AIaaS_openai_gpt-oss-120b_v2``."""
    return f"{model_stem(grader)}_{GRADING_VERSION}"


#: Exams whose rubric comes from an official solution. The other rubrics were drafted by a language model: they
#: leave figure-dependent parts unscored and accept any correct answer, so they score every model higher.
OFFICIAL_RUBRIC_EXAMS = (
    "erfa_kartenpraktikumi_ja9djbrh",
    "erfa_mathematikiii_0_pifr77kc",
    "erfa_mathematikiii_m0kj6fp1",
    "erfa_metamorphoseundmagmatismusii_s475u9b8",
    "erfa_mineralresourcesi_86watajs",
    "erfa_oredeposits_wxfi8saf",
    "erfa_physikiii_bfyvac29",
)


def load(names: list[str] | None, official: bool = False) -> list[Path]:
    """Return the named exam folders in ``Data/exams``, or every folder there that has a question paper PDF;
    with ``official``, only those of them in :data:`OFFICIAL_RUBRIC_EXAMS`."""
    dirs = [EXAMS_DIR / name for name in names or []] or sorted(
        p.parent.parent for p in EXAMS_DIR.glob("*/Questions/exam.pdf"))
    return [d for d in dirs if d.name in OFFICIAL_RUBRIC_EXAMS] if official else dirs


#: Material put in front of the instructions, given the text being answered (see :meth:`Harness.context`).
Context = Callable[[str], str]


#: Models that take no images: with ``--input pdf`` they get the text version (``exam.txt``) instead. GLM-5.3 rejects images
#: ("not a multimodal model"); gpt-oss-120b silently drops them (checked 2026-11-30).
TEXT_ONLY_MODELS = {"CSCS-Inference/zai-org/GLM-5.3", "RCP-AIaaS/openai/gpt-oss-120b"}

#: The ``input`` recorded for each ``--input`` choice.
INPUTS = {
    "text": "text (Questions/exam.txt: text with page markers and figure descriptions)",
    "pdf": f"pdf (text layer + {PAGE_DPI} dpi page image per page)",
    "pdf-text": "pdf text layer only (model takes no images)",
}


def take(agent: Agent, model: str, exam_dir: Path, run: str, overwrite: bool, prompt: str = "default",
         context: Context | None = None, settings: dict | None = None, input: str = "text") -> None:
    """Have ``agent`` (running ``model``) answer one exam and save ``answers/<run>/<model>.json``.

    ``prompt`` names the instructions in :data:`~harness.prompts.INSTRUCTIONS`. ``context`` returns material for
    the prompt (course briefing, retrieved passages) and ``settings`` describes the harness for the record.
    ``input`` is ``"text"`` (the text version of the paper) or ``"pdf"`` (each page's text layer and image; the text
    version for :data:`TEXT_ONLY_MODELS`). A failure is saved as a record with an ``error`` and no answer, so
    the run's registry shows it; a later run without ``overwrite`` tries it again.
    """
    record_path = exam_dir / "answers" / run / f"{model_stem(model)}.json"
    if record_path.exists() and not overwrite and not json.loads(record_path.read_text(encoding="utf-8")).get("error"):
        print(f"  {model}: already answered, skipping")
        return
    if input == "pdf" and model in TEXT_ONLY_MODELS:
        input = "text"  # the PDF's own text layer garbles formulas and layout; exam.txt is the clean version
    print(f"  {model}: answering {exam_dir.name}...", flush=True)
    record = _record(agent, model, run, prompt, per_question=False, settings=settings)
    record["harness"]["input"] = INPUTS[input]
    started = time.monotonic()
    try:
        if input == "text":
            paper = question_paper(exam_dir)
            result = agent.run((context(paper) if context else "") + INSTRUCTIONS[prompt]["paper"] + paper)
        else:
            result = agent.run(pdf_content(exam_dir, INSTRUCTIONS[prompt]["paper"], images=input == "pdf"))
    except Exception as err:  # noqa: BLE001
        print(f"  {model}: {exam_dir.name} failed: {type(err).__name__}: {err}", file=sys.stderr)
        _save(record_path, record | {"error": f"{type(err).__name__}: {err}", "answer": "",
                                     "seconds": round(time.monotonic() - started, 1)})
        return
    if not result.answer.strip():
        print(f"  {model}: {exam_dir.name}: no answer after {result.steps} steps "
              f"(finish_reason {result.finish_reason})", file=sys.stderr)

    record |= {
        "finished": result.finished,
        "finish_reason": result.finish_reason,
        "steps": result.steps,
        "seconds": round(time.monotonic() - started, 1),
        "usage": result.usage,
        "answer": result.answer,
        "reasoning": result.reasoning,
        "messages": without_images(result.messages),
    }
    if needs_follow_up(record):
        record = follow_up(agent.llm, record, result.messages[:2])
    _save(record_path, record)


#: Token cap of the follow-up request, so it ends well within the servers' stream limits (300 s on CSCS).
FOLLOW_UP_MAX_TOKENS = 6000
#: Follow-up rounds at most per answer, the first one included.
MAX_FOLLOW_UPS = 6
#: Switches thinking off where the chat template supports it (Qwen, GLM, Kimi, DeepSeek; ignored elsewhere).
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}


def trim_repetition(text: str, min_repeats: int = 8) -> str:
    """Cut a degenerate loop off the end of ``text`` (a unit of up to 80 characters repeated ``min_repeats``+ times).

    Some models end a reply repeating e.g. ``.2.2.2`` or ``of the "Jura" of the "Jura"`` until they are cut off.
    """
    match = re.search(rf"(.{{1,80}}?)\1{{{min_repeats - 1},}}\s*$", text, flags=re.DOTALL)
    return text[:match.start()].rstrip() if match else text


def collapsed(text: str) -> bool:
    """Whether most of ``text`` is degenerate repetition of a non-blank unit (e.g. ``かかかか`` or ``.2.2.2``).

    Gemma 4 sometimes collapses like this from the first tokens with page images; runs of spaces don't count.
    """
    loops = sum(len(m.group(0)) for m in re.finditer(r"(.{1,80}?)\1{7,}", text, flags=re.DOTALL)
                if m.group(1).strip())
    return bool(text) and loops > len(text) / 2


def needs_follow_up(record: dict) -> bool:
    """Whether a reply has no answer or was cut off (token limit, no finish reason, or a server time limit), and its
    follow-ups have not finished it yet (see :func:`follow_up`)."""
    if record.get("error"):
        return False
    fu = record.get("follow_up")
    if fu:
        if "finished" not in fu:  # a single follow-up from before the loop: done if it ended normally with text
            return not ((fu.get("answer") or "").strip() and fu.get("finish_reason") == "stop")
        return not fu["finished"] and fu.get("rounds", 0) < MAX_FOLLOW_UPS
    first = record.get("first_answer", record.get("answer", ""))
    return not first.strip() or record.get("finish_reason") in ("length", None) or server_cut(record)


def follow_up(llm: Any, record: dict, request: list[dict[str, Any]]) -> dict:
    """Ask the model to go on until its answer is complete; return the record with the completed answer.

    ``request`` is the original system and user message (with page images). The answer so far, with any repetition
    loop trimmed, goes back as the assistant's turn and the model is asked to continue from the first part it has
    not answered (or, with no usable answer, to answer now), with thinking off and at most ``FOLLOW_UP_MAX_TOKENS``
    per round. Rounds go on until the model writes ``END_MARKER`` (removed from the answer), a round fails, or
    ``MAX_FOLLOW_UPS`` rounds in all. The record keeps the first reply in ``first_answer``, every round in
    ``follow_ups`` and a summary in ``follow_up``.
    """
    first = record.get("first_answer", record.get("answer", ""))
    answer = record.get("answer", "")
    answer = "" if collapsed(answer) else trim_repetition(answer).strip()  # garbage is no base to continue from
    rounds = list(record.get("follow_ups") or ([record["follow_up"]] if record.get("follow_up") else []))
    finished = False
    while len(rounds) < MAX_FOLLOW_UPS:
        if answer:
            messages = [*request, {"role": "assistant", "content": answer}, {"role": "user", "content": CONTINUE_PROMPT}]
        else:
            messages = [*request, {"role": "user", "content": ANSWER_NOW_PROMPT}]
        kind = "continue" if answer else "answer now (first reply collapsed)" if first.strip() else "answer now"
        details: dict[str, Any] = {"kind": kind, "max_tokens": FOLLOW_UP_MAX_TOKENS, "thinking": False,
                                   "prompt": messages[-1]["content"]}
        print(f"  {record['model']}: follow-up {len(rounds) + 1} ({kind})...", flush=True)
        started = time.monotonic()
        try:
            choice = llm.complete(messages, max_tokens=FOLLOW_UP_MAX_TOKENS, extra_body=NO_THINKING)
            text = choice.message.content or ""
            details |= {"finish_reason": choice.finish_reason, "usage": getattr(llm, "last_usage", None) or {},
                        "reasoning": getattr(llm, "last_reasoning", "") or "", "answer": text}
        except Exception as err:  # noqa: BLE001 -- keep the answer so far; a later pass tries again
            details |= {"error": f"{type(err).__name__}: {err}"}
            text = ""
        details["seconds"] = round(time.monotonic() - started, 1)
        rounds.append(details)
        finished = END_MARKER in text
        text = trim_repetition(text.replace(END_MARKER, "")).strip()
        if text:
            answer = f"{answer}\n\n{text}".strip()
        if finished or details.get("error"):
            break
    summary = {"kind": rounds[0]["kind"], "rounds": len(rounds), "finished": finished,
               "finish_reason": rounds[-1].get("finish_reason"), "error": rounds[-1].get("error"),
               "answer": "\n\n".join((r.get("answer") or "").replace(END_MARKER, "").strip() for r in rounds).strip(),
               "seconds": round(sum(r.get("seconds") or 0 for r in rounds), 1)}
    if not summary["error"]:
        del summary["error"]
    return record | {"first_answer": first, "answer": answer, "follow_ups": rounds, "follow_up": summary}


def finish_incomplete(llm: Any, exam_dir: Path, run: str) -> None:
    """Add the follow-up to an existing whole-paper record (text or PDF input) of ``llm.model`` that was cut off or
    empty."""
    record_path = exam_dir / "answers" / run / f"{model_stem(llm.model)}.json"
    if not record_path.exists():
        return
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if not needs_follow_up(record) or record.get("error"):
        return
    if record["harness"].get("input") == INPUTS["text"]:  # the saved request is complete: it holds no images
        request = record["messages"][:2]
    elif record["harness"].get("input", "").startswith("pdf"):
        images = record["harness"]["input"] == INPUTS["pdf"]
        request = [{"role": "system", "content": record["harness"]["system_prompt"]},
                   {"role": "user", "content": pdf_content(
                       exam_dir, INSTRUCTIONS[record["harness"]["prompt"]]["paper"], images=images)}]
    else:
        return
    print(f"  {llm.model}: {exam_dir.name}: completing the earlier reply", flush=True)
    _save(record_path, follow_up(llm, record, request))


REGISTRY_DIR = DATA_DIR / "runs"

#: RCP-AIaaS ends a stream after about 15 minutes yet reports finish_reason "stop" (seen 2026-11-30: Kimi answers
#: ending mid-word at 900-931 s), so a reply that ran this long there is taken as cut off.
RCP_STREAM_LIMIT_SECONDS = 895


def answer_status(record: dict) -> str:
    """``answered``, ``completed by follow-up``, ``cut off``, ``collapsed``, ``empty`` or ``error``, for the registry."""
    if record.get("error"):
        return "error"
    if not record.get("answer", "").strip():
        return "empty"
    if collapsed(record["answer"]):
        return "collapsed"
    fu = record.get("follow_up")
    if fu:
        done = fu["finished"] if "finished" in fu else fu.get("answer", "").strip() and fu.get("finish_reason") == "stop"
        return "completed by follow-up" if done else "cut off"
    return "cut off" if record.get("finish_reason") in ("length", None) or server_cut(record) else "answered"


def server_cut(record: dict) -> bool:
    """Whether the server most likely cut the reply off at its time limit while reporting a normal finish."""
    return record["model"].startswith("RCP-AIaaS/") and (record.get("seconds") or 0) >= RCP_STREAM_LIMIT_SECONDS


def register(run: str, exam_dirs: list[Path] | None = None) -> Path:
    """Write ``Data/runs/<run>.csv`` and ``.json``: one row per exam and model answered in ``run``.

    Each row gives the exam, model, input, status (``answered``, ``empty``, ``cut off`` or ``error``), finish
    reason, seconds, tokens, answer length and the path of the answer record. Returns the CSV path.
    """
    rows = []
    for exam_dir in exam_dirs or load(None):
        for path in sorted((exam_dir / "answers" / run).glob("*.json")):
            r = json.loads(path.read_text(encoding="utf-8"))
            usage = r.get("usage") or {}
            fu = r.get("follow_up") or {}
            rows.append({"exam": exam_dir.name, "model": r["model"], "input": r["harness"].get("input", ""),
                         "status": answer_status(r), "follow_up": fu.get("kind", ""),
                         "follow_up_seconds": fu.get("seconds"),
                         "finish_reason": r.get("finish_reason"), "seconds": r.get("seconds"),
                         "prompt_tokens": usage.get("prompt_tokens"),
                         "completion_tokens": usage.get("completion_tokens"),
                         "answer_chars": len(r.get("answer", "")), "reasoning_chars": len(r.get("reasoning") or ""),
                         "error": r.get("error", ""), "record": str(path.relative_to(DATA_DIR))})
    REGISTRY_DIR.mkdir(exist_ok=True)
    csv_path = REGISTRY_DIR / f"{run}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["exam", "model"])
        writer.writeheader()
        writer.writerows(rows)
    (REGISTRY_DIR / f"{run}.json").write_text(json.dumps({"run": run, "rows": rows}, indent=2, ensure_ascii=False))
    return csv_path


def take_per_question(agent: Agent, model: str, exam_dir: Path, run: str, overwrite: bool,
                      prompt: str = "default", context: Context | None = None, settings: dict | None = None) -> None:
    """Like :func:`take`, but one request per question in ``Questions/questions.json`` (with the whole paper).

    Answers are joined into ``answer`` and kept per question under ``questions``. The record is saved after each
    question; a rerun only asks the questions that have no answer yet.
    """
    questions = question_index(exam_dir)
    if not questions:
        print(f"  {model}: no Questions/questions.json, skipping")
        return
    record_path = exam_dir / "answers" / run / f"{model_stem(model)}.json"
    old = {} if overwrite or not record_path.exists() else json.loads(record_path.read_text(encoding="utf-8"))
    # Match by position: some papers restart their numbering in every section.
    done = {i: q for i, q in enumerate(old.get("questions", []))
            if q["answer"].strip() and i < len(questions) and q["label"] == questions[i]["label"]}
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
            material = context(question_segment(paper, questions, i)) if context else ""
            result = agent.run(material + INSTRUCTIONS[prompt]["question"].format(**question) + paper)
            results.append({"label": question["label"], "finished": result.finished,
                            "finish_reason": result.finish_reason, "steps": result.steps,
                            "answer": result.answer, "messages": result.messages})
        except Exception as err:  # noqa: BLE001 -- the other questions go on
            print(f"  {model}: question {question['label']} failed: {type(err).__name__}: {err}", file=sys.stderr)
            results.append({"label": question["label"], "finished": False, "finish_reason": None, "steps": 0,
                            "answer": "", "messages": []})
        if not results[-1]["answer"].strip():
            print(f"  {model}: question {question['label']}: no answer "
                  f"(finish_reason {results[-1]['finish_reason']})", file=sys.stderr)
        answered = [r for r in results if r["answer"].strip()]
        if answered:  # save as we go, so an interrupted run keeps what it has
            unfinished = [r for r in results if not (r["finished"] and r["answer"].strip())]
            _save(record_path, _record(agent, model, run, prompt, per_question=True, settings=settings) | {
                "finished": len(results) == len(questions) and not unfinished,
                "finish_reason": unfinished[0]["finish_reason"] if unfinished else "stop",
                "steps": sum(r["steps"] for r in results),
                "answer": "\n\n".join(r["answer"] for r in answered),
                "questions": results,
            })


def _record(agent: Agent, model: str, run: str, prompt: str, per_question: bool, settings: dict | None = None) -> dict:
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
            **(settings or {}),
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


def grade(grader: LLMClient, exam_dir: Path, overwrite: bool, runs: list[str] | None = None,
          models: list[str] | None = None) -> None:
    """Score every answer of one exam (``answers/<run>/<model>.json``) into ``grades/<grader>_<version>/<run>/<model>.json``.

    Prints each total. An exam without grading files (``exam_config.json``) is skipped. Existing grades are kept
    unless ``overwrite``, or unless the answer changed after it was graded (e.g. completed by a follow-up); a failing
    answer is reported and skipped. ``runs`` and ``models`` (student model ids) limit it to those runs and models.
    """
    if not (exam_dir / "exam_config.json").exists():
        print("  no rubric yet, skipping")
        return
    config = ec.load_config(exam_dir / "exam_config.json")
    rubric_text = paged_text(config.file("rubric"))
    for answer_path in sorted((exam_dir / "answers").glob("*/*.json")):
        if runs and answer_path.parent.name not in runs:
            continue
        if models and answer_path.stem not in {model_stem(m) for m in models}:
            continue
        name = f"{answer_path.parent.name}/{answer_path.stem}"
        target = exam_dir / "grades" / grades_folder(grader.model) / answer_path.parent.name / answer_path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if json.loads(answer_path.read_text(encoding="utf-8")).get("error"):
            print(f"  {name}: failed when answering, not graded")
            continue
        changed = target.exists() and answer_path.stat().st_mtime > target.stat().st_mtime
        if overwrite or not target.exists() or changed:
            print(f"  {name}: {'regrading (answer changed since its grade)' if changed else 'grading'}...", flush=True)
            answer = json.loads(answer_path.read_text(encoding="utf-8"))["answer"]
            for attempt in range(1, GRADE_ATTEMPTS + 1):
                try:
                    target.write_bytes(ec.json_bytes(grade_answer(grader, config, rubric_text, name, answer)))
                    break
                except Exception as err:  # noqa: BLE001 -- e.g. a reply cut off by the server; try again
                    print(f"  {name}: no grade (attempt {attempt}/{GRADE_ATTEMPTS}): {err}", file=sys.stderr)
            else:
                continue
        grades = ec.load_json(target)["grades"]
        points = ec.exact_sum(ec.number(g["awarded_points"], g["rubric_item"]) for g in grades)
        print(f"    {ec.numeric(points):g} / {ec.numeric(config.total):g}  {name}")
