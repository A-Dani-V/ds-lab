# ds-lab


# Goal and strategy
Our goal is to build a harness around modern frontier AI systems in order to have them get better at awnsering exam questions.

In our case the domain is Earth and Planetary sciences.
[exams can be found here](https://exams.erfa.ethz.ch/)

For compute we are allowed to use: 
[ai website we should have access to](https://serving.swissai.svc.cscs.ch/)

# Harness

A small tool-calling loop around chat models served by the [Swiss AI platform](https://serving.swissai.svc.cscs.ch/). The platform speaks the OpenAI API, so we use the `openai` SDK directly, without an agent framework.

## Setup

```bash
git submodule update --init  # fetch command_line_scoring (the grader)
uv sync                      # create .venv and install dependencies
cp .env.example .env         # then put your sk-rc-... key in SWISSAI_API_KEY
```

`command_line_scoring/` is a submodule tracking the `openai-compatible-endpoints` branch of [adevos/command_line_scoring](https://gitlab.ethz.ch/adevos/command_line_scoring/-/tree/openai-compatible-endpoints). Update it with `git submodule update --remote command_line_scoring`.

## Usage

```bash
uv run harness models                                # models currently served
uv run harness ask "What drives mantle convection?"
uv run harness ask "..." --db wikipedia -v           # with knowledge-base search, printing tool calls
uv run harness ask "..." --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B
uv run pytest                                        # offline tests with fake models
```

Without `--db` or `--web` the model has no tools. `--db <name>` adds a `search_knowledge_base` tool over one knowledge base; `--web` adds `web_search`, which is still a placeholder. On the last step (`--max-steps`) tools are switched off so the model has to answer.

## Knowledge bases

A knowledge base is a folder of Markdown files in `Data/knowledge_base/<name>/`. It is searched with BM25 over passages (a `##` section, split into pieces of at most 2,000 characters). The index is built on first use and cached in the folder's `.bm25/`; delete that to rebuild.

| `--db` | Contents | Size |
|---|---|---|
| `wikipedia` | Wikipedia articles for the ERFA courses (from DSLab-P14) | 785 articles |
| `intechopen` | Open-access IntechOpen chapters: Geology & Geophysics, Sedimentology, Soil Science, Geography | 1,519 chapters |
| `course_material` | ETH lecture scripts and summaries from `Data/Jason_data` | 627 documents |

`course_material` leaves out everything that looks like an exam or a solution (151 files).

## Evaluating models on exams

`harness take` has the student models answer the exams in `Data/exams/`, and `harness grade` scores their answers with a grader model.

```bash
uv run harness take                         # default models, every exam (run "baseline")
uv run harness grade                        # grade every answer that has a rubric
uv run harness take --exam erfa_physikiii_bfyvac29 --model CSCS-Inference/swiss-ai/Apertus-v1.5-8B
uv run harness take --db wikipedia          # run "wikipedia"
uv run harness take --prompt follow-paper   # run "follow-paper"
uv run harness take --per-question          # run "per-question"
uv run harness take --run my-test           # pick the run name yourself
uv run harness grade --grader RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash --overwrite
```

The default students and grader are listed at the top of `src/harness/exams.py`. Every `take` writes to a run folder named after its settings (`baseline`, `wikipedia`, `follow-paper`, `wikipedia+per-question`, ...), so different setups can be compared. `grade` grades all runs. Both skip results that already exist, so an interrupted run can simply be restarted; `--overwrite` redoes them.

### Harness settings

- `--prompt` picks the student instructions from `INSTRUCTIONS` in `prompts.py`. `default` is the baseline prompt and should not change. `follow-paper` tells the model to follow each part's own instructions (give exactly N items when N are asked for, keep it short when the paper says so) and to commit to one answer per point. Baseline answers were 1.6 to 6 times longer than the rubric's reference answers, while 19 of the 33 papers ask for short answers.
- `--per-question` sends one request per top-level question listed in `Questions/questions.json`, with the whole paper as context, and joins the answers. The record is saved after each question, and a rerun only asks questions that were never asked: an empty or cut-off answer counts as the model's result and is not retried. This works around the platform's 5-minute stream limit (see below).
- `--reply-seconds S` limits how long one reply may stream. When the time is up the stream is closed, and the model gets one more request with its reasoning so far and the instruction to give its final answer now, with thinking switched off (`TIME_UP_PROMPT` in `prompts.py`). Records store the limit (`harness.reply_seconds`) and whether an answer was forced (`forced_answer`). The forced reply has the same time limit; if it runs out too, what it wrote so far is the answer.

### Exam folders

```
Data/exams/<exam>/
    Questions/exam.pdf, exam.txt                  question paper and its text version (students read exam.txt)
    Questions/questions.json                      top-level questions, for --per-question
    extras/                                       page images, figure crops, transcripts (not used yet)
    exam_config.json, rubric_manifest.json        grading configuration and rubric items
    Rubrics/rubric.pdf                            questions, reference answers, marking rules
    answers/<run>/<model>.json                    written by take
    grades/<grader>_<version>/<run>/<model>.json  written by grade
```

`Data/` is not in the repository. It holds 34 exams: 33 ERFA exams prepared by Jason Zhan (DSLab-P14) as `erfa_<course>_<id>`, and `erfa_kartenpraktikumi_k9mytfrn` from his ERFA-Exam-Bench, whose question paper was generated from the benchmark tasks.

32 of the ERFA exams have a rubric (`erfa_appliedmineralogy_o9bg3sr9` is a scan with handwriting). Rubrics only cover parts that can be graded from text; drawing tasks and parts that need an unseen figure are listed under "Not scored".

- 7 rubrics come from official solutions: `bfyvac29`, `m0kj6fp1`, `pifr77kc`, `s475u9b8`, `ja9djbrh`, `86watajs`, `wxfi8saf`. The first five have grading tolerances in `exam_config.json` (`notes`).
- The other 25 have reference answers drafted with a language model, because no official solution exists. They are not authoritative and the grader is told to accept any correct answer. Check these before relying on their scores.

[docs/EXAM_INPUT_FORMAT.md](docs/EXAM_INPUT_FORMAT.md) describes how to add an exam.

### Grading

`harness grade` reuses the prompt, JSON schema and validator from `command_line_scoring/exam_common.py`, but sends the rubric and the answer as text through chat completions. (`score_exams.py` sends PDFs through the Responses API, which no Swiss AI model supports.) The result files have the same format as `score_exams.py`, so `compile_ai_grades.py` can read them.

Every grading request ends with our own marking rules (`GRADING_RULES` in `prompts.py`): follow each part's instructions (only the first N items count), only credit what the student commits to, and don't reward length. Grades are stored per rules version (`GRADING_VERSION`): `_v1` grades used the grader's prompt alone, `_v2` adds the rules. Bump the version when the rules change.

The default grader, `gpt-oss-120b`, is from a different model family than the students.

### Analysis notebooks

Install with `uv sync --group analysis` and use the `.venv` kernel. Clear the outputs before committing, as they quote exam content.

- `notebooks/scores.ipynb` loads all grades into pandas (`grades` per rubric item, `totals` per exam and model; missing answers are NaN) and plots coverage, a leaderboard, an exam × model heatmap, official vs drafted rubrics and a per-item view.
- `notebooks/hand_grading.ipynb` checks the grader against a human. The first run samples answers from the English exams and writes `Data/hand_grading/sheet.xlsx` (one row per rubric item, with the answer) and `key.csv` (which model wrote what; don't look while grading). Fill in `human_points`, then run it again to see agreement and bias per grading version.

## Harness search (Meta-Harness)

`harness.meta_harness` searches over harness code automatically, following [Meta-Harness](https://arxiv.org/abs/2603.28052): a coding agent (the *proposer*) reads an archive with every earlier candidate's code, answers, traces and grades, and writes new candidates; each is checked, answered by the student model and graded with the v2 rules.

```bash
uv run python -m harness.meta_harness.search --name NAME --proposer "COMMAND" --until 05:30 [--model M] [--test-model M ...]
```

- A candidate is one Python file with `answer_exam(exam, llm, kb) -> str` (see `runtime.py`): it gets the question paper and question list, the student model with a budget of model calls (`llm(...)`, `llm.many(...)`) and BM25 search over the knowledge bases (`kb.search(...)`). The seeds in `seeds/` are the hand-written starting points (baseline, follow-paper, per-question, per-question with Wikipedia passages).
- Before running, `sandbox.py` checks the code: only a few standard imports, no file, network or process access, and no text copied from the search exams (8 words in a row), which would be overfitting.
- Splits (`splits.py`): the 25 exams with drafted rubrics are split into 13 *search* exams, which the proposer sees, and 12 *validation* exams used to pick the winner; the 8 exams with official rubrics are the *test* set, run once at the end and never shown to the proposer.
- The proposer is any shell command run in the archive folder each iteration (`ITERATION`, `NEW_CANDIDATES` in its environment); its instructions are `PROPOSER.md`, written into the archive as `README.md`. Restrict its file access so it cannot read the exams, the held-out results or anything outside the archive.
- The archive is `Data/meta_harness/<NAME>/`: `leaderboard.md`, `candidates/<id>/` (code, notes, search answers, traces, grades), `heldout/` (validation and test runs) and `results.md` with the scores of every stage.

## Known limitations

- Until 5 Nov 2026 the platform ended every stream after about 5 minutes without a `finish_reason`; since then replies can stream for an hour or more. Use `--reply-seconds` to set a limit yourself. Longer replies are cut off (`finished` is false). Kimi and GLM often spend that time thinking on a full paper and return nothing; `--per-question` helps.
- The API key allows about 15 requests per minute across all models. Rate-limited requests are retried after the server's suggested wait; other failures are not retried.
- Figures are only available as text descriptions.
- BM25 matches words, not meaning, and German questions find little in the English corpora.
- There are very few exams available with original rubrics.
- Many exams are german-only, which we don't speak.
- We don't know enough about the subject area to manually verify things.
- Awnsers were originally too long.

## Code layout

```
cli.py ──► Agent (agent.py) ──► LLMClient (llm.py) ──► Swiss AI /v1/chat/completions
              │   ▲
              ▼   │ tool results
          ToolRegistry (tools/base.py), built by build_registry (tools/__init__.py)
              ├── search_knowledge_base ──► RetrievalBackend (tools/retrieval.py)
              └── web_search (tools/web_search.py, placeholder)
```

- `agent.py`: the loop. Call the model, run the tools it asks for, feed the results back, repeat until it answers or `max_steps` is reached.
- `llm.py`: streamed chat completions; returns the reply and its `finish_reason`.
- `tools/`: `Tool` and `ToolRegistry` (tool errors go back to the model as text), BM25 retrieval, the web-search placeholder.
- `exams.py`: `take` and `grade`.
- `exam_format.py`: turns exams into text (question paper, question list, grading request).
- `prompts.py`: system prompt, student instructions, marking rules.
- `config.py`: paths and settings from `.env`.

To add a knowledge base, drop Markdown files (one `#` title, `##` sections) into `Data/knowledge_base/<name>/`. For a different search method, subclass `RetrievalBackend`. To add a tool, wrap a function returning `str` in a `Tool` and register it in `tools/__init__.py`.
