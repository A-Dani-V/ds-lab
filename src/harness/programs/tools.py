"""Tool calling: the model answers with two tools it calls when it wants, knowledge-base search and a calculator.

The loop runs until the model answers without calling a tool, at most ``MAX_STEPS`` requests; the last request
is sent without tools and with a note that no searches are left, so it has to answer (some servers ignore
``tool_choice="none"``). Every request carries the whole conversation, the paper included.
"""

import json

from harness.prompts import (
    EXAM_PAPER_INSTRUCTIONS,
    FINAL_STEP_PROMPT,
    PLAIN_SYSTEM_PROMPT,
)

MAX_STEPS = 10
SEARCH_RESULTS = 5

TOOLS = [
    {"type": "function", "function": {
        "name": "search_knowledge_base",
        "description": "Search the study material of this exam's course (default: lecture scripts, student "
                       "summaries, related material of other universities), of all courses (study), or Wikipedia, "
                       "course slides and research book chapters for passages on a topic: definitions, formulas, "
                       "constants, facts. Search with the keywords you expect in the text (German or English).",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What to search for."},
            "source": {"type": "string",
                       "enum": ["course", "study", "all", "course_material", "intechopen", "wikipedia"],
                       "description": "Where to search (default: course, this exam's course)."}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "calculate",
        "description": "Evaluate an arithmetic expression exactly, e.g. '6.674e-11*5.97e24/(6.371e6)**2'. "
                       "Supports + - * / ** ( ), sqrt, exp, log, log10, sin, cos, tan, pi, e.",
        "parameters": {"type": "object", "properties": {
            "expression": {"type": "string", "description": "The expression to evaluate."}},
            "required": ["expression"]}}},
]

TOOL_HINT = """\
You can call two tools while answering: search_knowledge_base (the course's study material, Wikipedia, book chapters) and \
calculate (exact arithmetic). Search where you are unsure of a definition, a formula or a number, and use \
calculate for numerical results. Then answer every part of the exam.

"""


WRITE_NOW = """\
Your last reply contained no answer text. Write your complete answer to every part of the exam now, using what \
you have worked out and found so far."""


def run_tool(call, kb):
    try:
        args = json.loads(call["arguments"] or "{}")
    except ValueError:
        return "error: the arguments are not valid JSON"
    if call["name"] == "calculate":
        return kb.calculate(str(args.get("expression", "")))
    if call["name"] == "search_knowledge_base":
        docs = kb.search(str(args.get("query", "")), db=args.get("source") or "course", k=SEARCH_RESULTS)
        return "\n\n".join(f"[{i}] (source: {d['source']})\n{d['text']}" for i, d in enumerate(docs, 1)) \
            or "No passages found."
    return f"error: unknown tool {call['name']}"


def answer_exam(exam, llm, kb):
    messages = [{"role": "system", "content": PLAIN_SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "text", "text": TOOL_HINT + EXAM_PAPER_INSTRUCTIONS},
                                             *exam.pages]}]
    reply = None
    for step in range(1, MAX_STEPS + 1):
        last = step == MAX_STEPS or llm.calls_left <= 2  # keep a call for WRITE_NOW
        if last and step > 1:
            messages.append({"role": "user", "content": FINAL_STEP_PROMPT})
        reply = llm(messages) if last else llm(messages, tools=TOOLS, tool_choice="auto")
        messages.append(reply.message)
        if not reply.tool_calls or last:
            break
        for call in reply.tool_calls:
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": run_tool(call, kb)})
    if reply is not None and not reply.content.strip() and llm.calls_left >= 1:
        # The model spent the request thinking and wrote nothing (or the stream was cut): ask once more for the
        # written answer, thinking off, from what it has found so far.
        messages.append({"role": "user", "content": WRITE_NOW})
        reply = llm(messages, thinking=False)
    return reply.content if reply else ""

