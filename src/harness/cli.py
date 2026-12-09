"""The ``harness`` command: try the agent on one question, or evaluate models on the exams in ``Data/exams``.

Examples::

    uv run harness models                                        # list the served models
    uv run harness ask "What drives mantle convection?" --db wikipedia -v
    uv run harness take --exam erfa_physikiii_bfyvac29          # the default students answer the exam (run "baseline")
    uv run harness take --per-question                           # one question at a time (run "per-question")
    uv run harness take --prompt follow-paper                    # another prompt variant (run "follow-paper")
    uv run harness build-kb                                      # Data/study_collection -> Data/knowledge_base/study
    uv run harness take --db study                               # agentic RAG (run "study")
    uv run harness take --db study --scope course                # search only the exam's course (run "study+course")
    uv run harness take --db study --retrieval prefetch          # passages in the prompt (run "study+prefetch")
    uv run harness take --briefing                               # course catalogue entry (run "briefing")
    uv run harness take --input pdf --workers 7                  # every model, page text + images (run "pdf")
    uv run harness register pdf                                  # table of the run's answers -> Data/runs/pdf.csv
    uv run harness grade --exam erfa_physikiii_bfyvac29         # the grader scores their answers
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import openai

from harness.agent import Agent
from harness.config import Settings
from harness.harnesses import Harness
from harness.knowledge_base import STUDY_COLLECTION, build
from harness.llm import LLMClient
from harness.prompts import EXAM_SYSTEM_PROMPT, INSTRUCTIONS, PLAIN_SYSTEM_PROMPT
from harness.tools import KNOWLEDGE_BASES, build_registry
from harness.tools.retrieval import KNOWLEDGE_BASE_DIR


def build_parser() -> argparse.ArgumentParser:
    """Define the ``harness`` command and its subcommands."""
    parser = argparse.ArgumentParser(prog="harness", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="List the models served by the endpoint.")
    ask = sub.add_parser("ask", help="Answer one question.")
    ask.add_argument("question", help="The question to answer.")
    ask.add_argument("--model", help="Model id (default: HARNESS_MODEL).")
    ask.add_argument("-v", "--verbose", action="store_true", help="Print tool calls.")
    take = sub.add_parser("take", help="Have student models answer the exams.")
    take.add_argument("--model", action="append", help="Student model id (repeatable; default: exams.DEFAULT_MODELS).")
    take.add_argument("--run", help="Name of this run's answer folder (default: from the harness settings, e.g. "
                                    "'baseline', 'wikipedia' or 'per-question').")
    take.add_argument("--prompt", choices=INSTRUCTIONS, default="default",
                      help="Student instructions (prompts.INSTRUCTIONS); anything but 'default' gets its own run.")
    take.add_argument("--per-question", action="store_true",
                      help="Answer one question at a time (needs Questions/questions.json); a harness setting.")
    take.add_argument("--scope", choices=["all", "course"], default="all",
                      help="With --db: search the whole knowledge base, or only the exam's course and its related "
                           "material (default: all).")
    take.add_argument("--retrieval", choices=["tool", "prefetch"], default="tool",
                      help="With --db: give the model a search tool, or search each page of the paper beforehand "
                           "and put the passages in the prompt (default: tool).")
    take.add_argument("--briefing", action="store_true",
                      help="Put the course's catalogue entry (course/COURSE.md) in the prompt.")
    take.add_argument("--input", choices=["text", "pdf"], default="text",
                      help="The paper as text (Questions/exam.txt), or as PDF: each page's text layer plus a page "
                           "image (text layer only for models without image input). 'pdf' gets its own run.")
    take.add_argument("--workers", type=int, default=1,
                      help="Models answering at the same time, each going through the exams in order (default: 1).")
    compare = sub.add_parser("compare", help="Score baseline, RAG, tool-calling and self-written (meta) harnesses "
                                             "for one model on a few test exams.")
    compare.add_argument("--model", help="Student model (default: programs.MODEL, DeepSeek V4.1 Flash).")
    compare.add_argument("--iterations", type=int, default=3, help="Meta-harness iterations (default: 3).")
    compare.add_argument("--per-iteration", type=int, default=2, help="Candidates per iteration (default: 2).")
    register = sub.add_parser("register", help="Write the table of a run's answers to Data/runs/<run>.csv.")
    register.add_argument("run", help="Run name, e.g. 'pdf'.")
    kb = sub.add_parser("build-kb", help="Convert a folder of study material into a Markdown knowledge base.")
    kb.add_argument("--source", type=Path, default=STUDY_COLLECTION, help="Folder to convert (default: %(default)s).")
    kb.add_argument("--name", default="study", help="Knowledge base folder in Data/knowledge_base (default: study).")
    kb.add_argument("--workers", type=int, default=16, help="Parallel conversions (default: 16).")
    kb.add_argument("--overwrite", action="store_true", help="Convert files whose Markdown already exists again.")
    grade = sub.add_parser("grade", help="Grade the students' answers.")
    grade.add_argument("--grader", help="Grader model id (default: exams.DEFAULT_GRADER).")
    grade.add_argument("--run", action="append", help="Only grade this run's answers (repeatable; default: all runs).")
    grade.add_argument("--workers", type=int, default=1, help="Exams graded at the same time (default: 1).")
    grade.add_argument("--model", action="append", help="Only grade this student model's answers (repeatable).")
    for p in (ask, take):  # the harness the model answers through
        p.add_argument("--db", choices=KNOWLEDGE_BASES, help="Give the model search over this knowledge base.")
        p.add_argument("--web", action="store_true", help="Give the model the web_search tool.")
        p.add_argument("--max-steps", type=int, default=8, help="Maximum model calls per question or exam.")
    for p in (take, grade):
        p.add_argument("--exam", action="append", help="Exam folder in Data/exams (repeatable; default: all).")
        p.add_argument("--official", action="store_true",
                       help="Only the exams whose rubric comes from an official solution (exams.OFFICIAL_RUBRIC_EXAMS).")
        p.add_argument("--overwrite", action="store_true", help="Redo answers or grades that already exist.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``harness`` script. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    if args.command == "build-kb":  # offline, needs no API key
        build(args.source, KNOWLEDGE_BASE_DIR / args.name, workers=args.workers, overwrite=args.overwrite)
        return 0
    if args.command == "register":
        from harness import exams
        print(exams.register(args.run))
        return 0
    settings = Settings.from_env()
    if args.command == "models":
        print("\n".join(LLMClient(settings).list_models()))
        return 0
    if args.command == "ask":
        return ask(settings, args)
    if args.command == "compare":
        from harness import programs
        programs.compare(settings, model=args.model or programs.MODEL, iterations=args.iterations,
                         per_iteration=args.per_iteration)
        return 0
    from harness import exams  # only take/grade need the grader submodule

    if args.command == "take":
        try:
            harness = Harness(db=args.db, scope=args.scope, retrieval=args.retrieval, briefing=args.briefing,
                              web=args.web)
        except ValueError as err:
            raise SystemExit(f"error: {err}") from None
        if args.input == "pdf" and (args.per_question or harness.settings().get("db") or args.briefing):
            raise SystemExit("error: --input pdf is the plain setup: no --per-question, --db or --briefing")
        run = args.run or ("pdf" if args.input == "pdf" else harness.run_name(args.prompt, args.per_question))
        exam_dirs = exams.load(args.exam, official=args.official)

        def take_all(model: str) -> None:
            """One model answers every exam, in order."""
            for exam_dir in exam_dirs:
                try:
                    backend = harness.backend(exam_dir)
                except FileNotFoundError as err:
                    print(f"  {exam_dir.name}: skipping: {err}", file=sys.stderr)
                    continue
                tools = harness.tools(backend)
                agent = Agent(LLMClient(settings, model), tools, max_steps=args.max_steps,
                              system_prompt=EXAM_SYSTEM_PROMPT if tools.names() else PLAIN_SYSTEM_PROMPT)

                def context(text: str, exam_dir=exam_dir, backend=backend) -> str:
                    return harness.context(exam_dir, text, backend)

                if args.per_question:
                    exams.take_per_question(agent, model, exam_dir, run, args.overwrite, prompt=args.prompt,
                                            context=context, settings=harness.settings())
                else:
                    if not tools.names():  # plain runs: complete an earlier reply that was cut off or empty
                        exams.finish_incomplete(agent.llm, exam_dir, run)
                    exams.take(agent, model, exam_dir, run, args.overwrite, prompt=args.prompt, context=context,
                               settings=harness.settings(), input=args.input)

        print(f"Run {run}: {len(exam_dirs)} exams")
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(take_all, args.model or exams.DEFAULT_MODELS))
        print(f"Registry: {exams.register(run, exam_dirs)}")
    else:
        grader = LLMClient(settings, args.grader or exams.DEFAULT_GRADER)
        def grade_one(exam_dir: Path) -> None:
            print(f"Exam {exam_dir.name}", flush=True)
            exams.grade(grader, exam_dir, args.overwrite, runs=args.run, models=args.model)

        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(grade_one, exams.load(args.exam, official=args.official)))
    return 0


def ask(settings: Settings, args: argparse.Namespace) -> int:
    """Answer ``args.question`` with the agent and print the answer."""
    llm = LLMClient(settings, args.model)
    tools = build_registry(args.db, args.web)
    try:
        result = Agent(llm, tools, max_steps=args.max_steps, verbose=args.verbose).run(args.question)
    except openai.BadRequestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        if len(tools):
            print("hint: this model may not support tool calling; retry without --db/--web.", file=sys.stderr)
        return 1
    if args.verbose:
        tool_calls = sum(message["role"] == "tool" for message in result.messages)
        print(f"[model={llm.model} steps={result.steps} tool_calls={tool_calls}]")
    if not result.finished:
        reason = f"reply ended with finish_reason={result.finish_reason!r}" if result.answer else f"no answer after {result.steps} steps"
        print(f"warning: the answer may be incomplete ({reason}).", file=sys.stderr)
    print(result.answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
