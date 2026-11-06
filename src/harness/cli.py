"""The ``harness`` command: try the agent on one question, or evaluate models on the exams in ``Data/exams``.

Examples::

    uv run harness models                                        # list the served models
    uv run harness ask "What drives mantle convection?" --db wikipedia -v
    uv run harness take --exam erfa_physikiii_bfyvac29          # the default students answer the exam (run "baseline")
    uv run harness take --per-question                           # one question at a time (run "per-question")
    uv run harness take --prompt follow-paper                    # another prompt variant (run "follow-paper")
    uv run harness grade --exam erfa_physikiii_bfyvac29         # the grader scores their answers
"""

from __future__ import annotations

import argparse
import sys

import openai

from harness.agent import Agent
from harness.config import Settings
from harness.llm import LLMClient
from harness.prompts import INSTRUCTIONS
from harness.tools import KNOWLEDGE_BASES, build_registry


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
    grade = sub.add_parser("grade", help="Grade the students' answers.")
    grade.add_argument("--grader", help="Grader model id (default: exams.DEFAULT_GRADER).")
    for p in (ask, take):  # the harness the model answers through
        p.add_argument("--db", choices=KNOWLEDGE_BASES, help="Give the model search over this knowledge base.")
        p.add_argument("--web", action="store_true", help="Give the model the web_search tool.")
        p.add_argument("--max-steps", type=int, default=8, help="Maximum model calls per question or exam.")
        p.add_argument("--reply-seconds", type=float,
                       help="Time limit per reply; when it runs out the model is asked for its final answer at once "
                            "(default: none).")
    for p in (take, grade):
        p.add_argument("--exam", action="append", help="Exam folder in Data/exams (repeatable; default: all).")
        p.add_argument("--overwrite", action="store_true", help="Redo answers or grades that already exist.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``harness`` script. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    if args.command == "models":
        print("\n".join(LLMClient(settings).list_models()))
        return 0
    if args.command == "ask":
        return ask(settings, args)
    from harness import exams  # only take/grade need the grader submodule

    if args.command == "take":
        tools = build_registry(args.db, args.web)
        settings_used = [args.db, "web" if args.web else None, "per-question" if args.per_question else None,
                         None if args.prompt == "default" else args.prompt]
        run = args.run or "+".join(filter(None, settings_used)) or "baseline"
        take = exams.take_per_question if args.per_question else exams.take
        for exam_dir in exams.load(args.exam):
            print(f"Exam {exam_dir.name} (run {run})")
            for model in args.model or exams.DEFAULT_MODELS:
                agent = Agent(LLMClient(settings, model, args.reply_seconds), tools, max_steps=args.max_steps)
                take(agent, model, exam_dir, run, args.overwrite, prompt=args.prompt)
    else:
        grader = LLMClient(settings, args.grader or exams.DEFAULT_GRADER)
        for exam_dir in exams.load(args.exam):
            print(f"Exam {exam_dir.name}")
            exams.grade(grader, exam_dir, args.overwrite)
    return 0


def ask(settings: Settings, args: argparse.Namespace) -> int:
    """Answer ``args.question`` with the agent and print the answer."""
    llm = LLMClient(settings, args.model, args.reply_seconds)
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
