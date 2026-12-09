"""Prompts: the students' system prompt and exam instructions (with variants), and the grader's extra marking rules.

Kept separate from the agent and the evaluation so prompt variants can be compared in experiments without
touching the loop.
"""

EXAM_SYSTEM_PROMPT = """\
You are an expert in Earth and Planetary Sciences helping to answer university \
exam questions (ETH Zurich level).

Guidelines:
- Reason step by step. Show key equations, units and assumptions for calculations.
- If tools are available, use them to look up facts, definitions or constants \
you are unsure about. Cite retrieved passages by their number, e.g. [1].
- Answer each part of a question separately. Start each answer with its part \
label on its own line, e.g. "2(a)", and end it with that part's result.
"""

#: The system prompt without tools: the plain setup of the evaluation report (no line about tools or citations).
PLAIN_SYSTEM_PROMPT = """\
You are an expert in Earth and Planetary Sciences helping to answer university \
exam questions (ETH Zurich level).

Guidelines:
- Reason step by step. Show key equations, units and assumptions for calculations.
- Answer each part of a question separately. Start each answer with its part \
label on its own line, e.g. "2(a)", and end it with that part's result.
"""

#: Follow-up after a reply was cut off (server time limit, token limit, or a repetition loop): finish the rest.
CONTINUE_PROMPT = """\
Your answer above was cut off. Continue directly from the first part you have not \
answered yet and answer every remaining part, from there to the last. Be concise: \
give the key steps and the result for each part, with its label on its own line. \
Do not repeat parts you already answered. When you have answered the last part, \
write END OF ANSWER on its own line. If every part is already answered, reply only \
END OF ANSWER."""

#: Written by the model when its answer is complete; follow-ups go on until it appears.
END_MARKER = "END OF ANSWER"

#: Last step of the agent loop: the tools are taken away and the model must answer from what it has.
FINAL_STEP_PROMPT = """\
You have no searches left: do not call any tool. Using what you have found and your own knowledge, write your \
final answer now, following the instructions above, for every part."""

#: Follow-up after a reply that ended with no answer at all (only reasoning, then cut off).
ANSWER_NOW_PROMPT = """\
Time is almost up. Write your final answers now, for every part from the first to \
the last, without further deliberation. Be concise: give the key steps and the \
result for each part, with its label on its own line. When you have answered the \
last part, write END OF ANSWER on its own line."""

#: Answer format, shared by all instructions. The part labels let the grader find each answer.
_ANSWER_RULES = """\
Start each answer with its part label exactly as printed, on its own \
line, e.g. "2(a)" or "Aufgabe 1a". Answer in the language of the question. Show \
the relations you use and the steps of every calculation, and give numerical \
results with units. For multiple-choice questions, state the number of the \
option you choose. If a part asks for a drawing or sketch, describe it in words \
(axes, curves, labels). Where the paper refers to a figure you cannot see, use \
its caption and state any assumption you make.

--- EXAM ---
"""

_PAPER = "You are sitting the written exam below. Answer every part, from the first to the last. "
_QUESTION = "You are sitting the written exam below, one question at a time. Answer only question " \
    '{label}, which begins "{start}", with all of its parts; the other questions are answered separately. '

#: User-message preamble for a whole exam paper (``harness take``); the paper's text follows it.
EXAM_PAPER_INSTRUCTIONS = _PAPER + _ANSWER_RULES

#: Preamble for one question (``--per-question``), formatted with ``label`` and ``start`` from questions.json;
#: the whole paper follows it.
QUESTION_INSTRUCTIONS = _QUESTION + _ANSWER_RULES

#: Extra rule of the ``follow-paper`` variant.
_FOLLOW_PAPER = """\
The paper's own instructions for a part take precedence: if it asks for a number \
of items (e.g. "name two"), give exactly that many; if it asks for a short answer, \
one sentence, keywords or no explanation, answer that way. Write only what the \
part asks for, and give one answer per point: do not offer alternatives or hedge \
between options. """

#: Student instructions per ``--prompt`` variant, for a whole ``paper`` and for one ``question``. ``default`` is the
#: baseline prompt.
INSTRUCTIONS = {
    "default": {"paper": EXAM_PAPER_INSTRUCTIONS, "question": QUESTION_INSTRUCTIONS},
    "follow-paper": {"paper": _PAPER + _FOLLOW_PAPER + _ANSWER_RULES,
                     "question": _QUESTION + _FOLLOW_PAPER + _ANSWER_RULES},
}

#: Version of GRADING_RULES, used in the grades folder name. v1 had no extra rules. Bump it when the rules change.
GRADING_VERSION = "v2"

#: Our marking rules, appended to every grading request.
GRADING_RULES = """\
Marking rules that apply to every criterion:
- Follow the exam's own instructions for each part, as quoted in the rubric's questions. If a part asks for a \
number of items (e.g. "name two"), only the first that many items the student gives count; extra items earn \
nothing. Where a part asks for a short answer (one sentence, keywords, no explanation), a correct short answer \
earns full credit.
- Credit only what the student commits to. If the student offers several alternative answers for the same point \
without choosing one, or states a correct claim together with a contradicting one, give no credit for that point. \
If the student corrects themselves, grade only the final version.
- Do not reward length, repetition or listing: a criterion is met only if the student clearly gives the required \
content as their answer to that part, not if a matching phrase merely appears somewhere in a long text."""
