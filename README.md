# ds-lab

A harness around frontier AI models that helps them answer university exam questions in Earth and Planetary Sciences better. The exams come from the [ERFA exam archive](https://exams.erfa.ethz.ch/) of ETH Zürich, and the models run on the [Swiss AI serving platform](https://serving.swissai.svc.cscs.ch/).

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
| `wikipedia` | Wikipedia articles for the ERFA courses | 785 articles |
| `intechopen` | Open-access IntechOpen chapters: Geology & Geophysics, Sedimentology, Soil Science, Geography | 1,519 chapters |
| `course_material` | ETH lecture scripts and summaries | 627 documents |

`course_material` leaves out everything that looks like an exam or a solution (151 files). Every search also leaves out the 41 files in `Data/meta_harness/kb_blocklist.json` that overlap with exams (29 in `intechopen`, 12 in `course_material`); their index is kept in `.bm25_scopes/clean/`.

The fourth knowledge base is `study`, built with `uv run harness build-kb` from `Data/study_collection/` (the ERFA study collection; overview in its `INDEX.md`):

| `--db` | Contents | Size |
|---|---|---|
| `study` | Per course (`study/<course>/`): ETH lecture scripts (Research Collection, Wayback, course pages), ERFA student summaries, the course catalogue entry, Wikipedia background articles. Shared (`study/_related/`): MIT OpenCourseWare and open textbooks and lecture notes from other universities | 5,068 documents, 75 MB of text |

Exams and solutions were left out of the collection: every course's `exams/` folder, `EXAM_TOPICS.md` (quotes exam questions), D-MATH and Systemanalyse old exams, mock exams, and ERFA uploads that are tests or solution sets (693 files, listed in `Data/study_collection/EXCLUDED_FILES.txt`). Sampled exam sentences from all 33 papers do not occur verbatim in `study`. Other universities' exams (MIT problem sets and exams) are kept. `build-kb` converts PDFs page by page (`## p. N`, so a passage cites its page), `.txt` and `.md`; scans without a text layer and other formats are skipped (`MANIFEST.json`: 218 PDFs without text, 3 errors).

LaTeX commands and sub/superscript markers are ignored when indexing and searching: in mostly-prose material they are rare, so a formula in a question would otherwise decide the ranking.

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
uv run harness grade --grader RCP-AIaaS/deepseek-ai/DeepSeek-V4.1-Flash-1017 --overwrite
uv run harness take --official              # only the 7 exams with official rubrics (also for grade)
uv run harness take --input pdf             # run "pdf": page images + text layer (text-only models get exam.txt)
uv run harness grade --run pdf --model RCP-AIaaS/moonshotai/Kimi-K3.1-Pro   # one run, one model
```

The default students and grader are listed at the top of `src/harness/exams.py`. Every `take` writes to a run folder named after its settings (`baseline`, `wikipedia`, `follow-paper`, `wikipedia+per-question`, ...), so different setups can be compared. `grade` grades all runs. Both skip results that already exist, so an interrupted run can simply be restarted; `--overwrite` redoes them. `grade` also redoes a grade whose answer changed after it was written.

Students end their answer with `END OF ANSWER`. A reply that is empty, cut off (token limit, no finish reason, or a server time limit) or lacks the marker gets follow-up requests that continue from the first unanswered part: at most 6 rounds of 6,000 tokens each (`MAX_FOLLOW_UPS`, `FOLLOW_UP_MAX_TOKENS` in `exams.py`). With tools, the last of the agent's `--max-steps` calls (default 8) is sent without tools and with a note that no searches are left, since some servers ignore `tool_choice="none"`.

### Harness types

What a student model gets besides the paper ([harnesses.py](src/harness/harnesses.py)). The options combine, and the run name lists them (`study+course+prefetch+briefing`, ...).

| Type | Options | Run | What the model gets |
|---|---|---|---|
| Closed book | (none) | `baseline` | The paper and the instructions |
| Agentic RAG | `--db study` | `study` | A `search_knowledge_base` tool over the whole knowledge base; the model decides what to search. Needs tool calling |
| Course-scoped RAG | `--db study --scope course` | `study+course` | The same tool, searching only the exam's course (`study/<course>/`, from the folder name `erfa_<course>_<id>`) and the related material its `RELATED.md` links to. Each scope has its own index in `.bm25_scopes/<course>/` |
| Pre-retrieval | `--db study --retrieval prefetch` | `study+prefetch` | No tools: the harness searches once per sub-question-sized piece of each page (at most 700 characters) and puts the best passages in front of the instructions (3 per query, taken round-robin, at most 30,000 characters). One request per exam, and works for models without tool calling |
| Course briefing | `--briefing` | `briefing` | The course's catalogue entry (`course/COURSE.md`: content, literature, exam mode, allowed aids) in front of the instructions |

```bash
uv run harness take --db study --scope course --retrieval prefetch --briefing   # all of it
```

The settings are saved in each answer record under `harness`. With `--per-question`, pre-retrieval searches only that question's part of the paper.

### Harness settings

- `--prompt` picks the student instructions from `INSTRUCTIONS` in `prompts.py`. `default` is the baseline prompt and should not change. `follow-paper` tells the model to follow each part's own instructions (give exactly N items when N are asked for, keep it short when the paper says so) and to commit to one answer per point. Baseline answers were 1.6 to 6 times longer than the rubric's reference answers, while 19 of the 33 papers ask for short answers.
- `--per-question` sends one request per top-level question listed in `Questions/questions.json`, with the whole paper as context, and joins the answers. The record is saved after each question and a rerun only redoes missing ones. This works around the platform's 5-minute stream limit (see below).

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

`Data/` is not in the repository. It holds 34 exams: 33 ERFA exams prepared by Xiaohua (Jason) Zhan as `erfa_<course>_<id>`, and `erfa_kartenpraktikumi_k9mytfrn` from his exam benchmark, whose question paper was generated from the benchmark tasks.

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

## Harness programs and meta-harness search

`src/harness/programs/` runs harnesses written as Python programs, `answer_exam(exam, llm, kb) -> str`, under fixed limits (24 model calls, 60 searches, 40 minutes per exam; server errors and cut streams are retried). `exam.paper` is the text version of the paper; `kb.search(query, db="course")` searches the exam's course in the `study` collection (also `study`, `wikipedia`, `intechopen`, `course_material`, `all`); `kb.calculate` does arithmetic. The API is documented in the docstring of `runtime.py`.

- Seeds: `baseline.py` (the paper in one request), `rag.py` (course passages for every page in front of the paper), `tools.py` (search and calculator tools, up to 10 calls).
- `meta.py`: the student model writes its own harness. The seeds are scored on the search exams (Mathematik III `pifr77kc` and `m0kj6fp1`, Ore Deposits); then for each of 3 iterations the model reads an archive of every candidate (code, notes, scores, lost rubric items with the grader's explanation, answer excerpts) and proposes 2 new ones, which are checked (allowed imports, no exam text copied), run and graded 3 times (median). The best on the search exams wins. Everything is kept in `Data/meta_harness/<model>_<date>/`, and a stopped search resumes from there.
- `harness compare [--model M]` runs the seeds and the meta search for one model and scores them on the test exams (Metamorphose II, Physik III, Mineral Resources I); the report goes to `Data/runs/harness_comparison_<model>_<date>.md`.

## Known limitations

- The platform ends streams without a `finish_reason`: after about 5 minutes on CSCS models, about 15 minutes on RCP models. Longer replies are cut off; the follow-up rounds above continue them. Kimi and GLM can spend that time thinking on a full paper and return nothing; `--per-question` helps.
- Some models write their reasoning into the answer (GLM 5.3) or loop (Gemma 4 on long prompts, e.g. whole papers as images or with retrieved passages). Those answers are graded as they are.
- The grader (gpt-oss-120b) is literal: a correct result in another form or by another valid method can lose points. Repeated grades of one answer vary by about ±3 percentage points.
- The API key allows about 15 requests per minute across all models. Rate-limited requests are retried after the server's suggested wait; other failures are not retried.
- Without `--input pdf`, figures are only available as text descriptions.
- BM25 matches words, not meaning, and German questions find little in the English corpora.
- There are very few exams available with original rubrics.
- Many exams are only in German, which none of us speak.
- We don't know enough about the subject area to verify answers by hand.
- Answers were originally too long (see `--prompt follow-paper`).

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
- `harnesses.py`: the harness types (`Harness`): which search backend, tools and prompt context an exam gets.
- `knowledge_base.py`: `build-kb`, study material (PDF, txt, md) to a Markdown knowledge base.
- `exams.py`: `take` and `grade`.
- `programs/`: harness programs, their runner (`runtime.py`), grading (`evaluate.py`) and the meta-harness search (`meta.py`).
- `exam_format.py`: turns exams into text (question paper, question list, grading request).
- `prompts.py`: system prompt, student instructions, marking rules.
- `config.py`: paths and settings from `.env`.

To add a knowledge base, drop Markdown files (one `#` title, `##` sections) into `Data/knowledge_base/<name>/`. For a different search method, subclass `RetrievalBackend`. To add a tool, wrap a function returning `str` in a `Tool` and register it in `tools/__init__.py`.

## License

The code in this repository is released under the MIT License (see [LICENSE](LICENSE)). The `command_line_scoring` submodule is a separate project under its own licence (GNU AGPL-3.0). The exams and knowledge-base material in `Data/` are not part of this repository and are not covered by this licence.
