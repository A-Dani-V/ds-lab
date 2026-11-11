# Exam input format

This is the exact format an exam must have so that the harness can have models answer it (`harness take`) and
grade the answers (`harness grade`). It is written to be followed by a person or by another LLM that prepares
exams. Everything here is checked against the code (`src/harness/exam_format.py`, `src/harness/exams.py`) and the
grader library it uses (`command_line_scoring/exam_common.py`); rules marked (validated) make loading fail when
broken.

An exam has two halves with different rules:

- The question paper is received material. We get exams as PDFs and keep them as close to the original as
  possible (section 3). The PDF is the input; anything else on the student side is derived from it.
- The grading files are our own working format (sections 4-7). We write them ourselves from the official
  solution, in whatever form is convenient; today that is the format of the `command_line_scoring` grader
  library, because the grader's prompt and validation come from it. This half may change.

## 1. Overview

One exam is one folder, `Data/exams/<exam-name>/`:

```
Data/exams/<exam-name>/
├── Questions/
│   ├── exam.pdf                required   the original exam PDF, as received (section 3)
│   ├── exam.txt                optional   a text version, when the PDF's text cannot be read (section 3.2)
│   └── questions.json          optional   the paper's top-level questions, for answering one at a time (section 3.3)
├── Rubrics/
│   ├── rubric.pdf              required   questions, model answers and marking rules for the grader (section 6)
│   └── solution.pdf            optional   the official solution as received, the source for the rubric
├── rubric_manifest.json        required   the scored criteria, machine-readable (section 5)
├── exam_config.json            required   settings + grader notes (section 4)
└── Prompts/prompt.template.txt required   the grader's general instructions (section 7)
```

The harness creates `answers/` (by `harness take`) and `grades/` (by `harness grade`) inside the folder; never
supply those. Section 9 describes them.

Two audiences read different files:

| Reader | Reads | Never sees |
|---|---|---|
| Student model (`harness take`) | `Questions/` only, plus the fixed instructions in `src/harness/prompts.py` | rubric, solution, notes |
| Grader model (`harness grade`) | `Rubrics/rubric.pdf` (as text), `rubric_manifest.json`, `exam_config.json` notes, `Prompts/prompt.template.txt`, one student answer | the question paper (`Questions/`), `solution.pdf` |

So the rubric must repeat every question, because the grader does not see `Questions/`, and nothing in
`Questions/` may reveal an answer, because students see all of it.

## 2. Naming and general rules

- **Folder name** `<exam-name>`: lowercase ASCII letters, digits and `_`, e.g. `erfa_physikiii_bfyvac29` (course and
  ERFA id). It is what `--exam` takes. Any folder in `Data/exams/` that contains `Questions/` is an exam that can be
  answered; it can be graded once it also has the grading files (sections 4-7). Other files in `Data/exams/` are
  ignored.
- **Text encoding**: every text and JSON file is UTF-8 (a BOM is tolerated). Use `\n` line endings.
- **JSON**: strict JSON (validated): no comments, no trailing commas, no duplicate keys, no `NaN`/`Infinity`.
  Numbers are JSON numbers (`2`, `0.5`), never strings (`"2"`). Booleans are `true`/`false`.
- **Strings** in the JSON files must not contain control characters other than newline, carriage return and tab
  (validated).
- **Identifiers** (`rubric_item`, `part_id`, `problem_id`) must match `[A-Za-z0-9][A-Za-z0-9_.()-]*`: start with
  a letter or digit, then letters, digits, `_`, `.`, `(`, `)`, `-`. No spaces, no umlauts (validated).
- **Part labels must agree everywhere.** The label of a part as printed in the question paper (e.g. `2(a)` or
  `Aufgabe 1a`), its `part_id` in the manifest, and the way the rubric names it must refer to the same thing. The
  student is told to start each answer with the part label exactly as printed; the grader matches answers to
  criteria by these labels and by content.

## 3. The question paper (`Questions/`)

What the student model reads, in this order of precedence (implemented in `exam_format.question_paper`):

1. `Questions/exam.txt` if it exists, used as-is.
2. Otherwise `Questions/exam.pdf`: the text of its text layer, all pages joined with newlines (via `pypdf`).

The student receives this text after a fixed instruction block (`EXAM_PAPER_INSTRUCTIONS` in
`src/harness/prompts.py`): answer every part in order, start each answer with its part label as printed, answer
in the language of the question, show relations and steps, give units, give the option number for multiple
choice, describe requested drawings in words, use figure captions for figures it cannot see.

### 3.1 The original PDF: `Questions/exam.pdf` (required)

The exam exactly as received, as one PDF. It is the primary input and the reference for everything derived
from it, now and in future harness versions that may work with the pages themselves.

- **Keep it unchanged**: do not retype, re-render, re-scan, compress, reorder, split or merge it, and keep every
  page, including cover sheets and pages of parts that are not graded, so page numbers always match the original.
  Several source files for one exam (e.g. one per page) are combined into one PDF in their original order.
- **The one allowed change is redaction.** Anything on a page may end up in front of a student, so visible
  answers, solutions, grader marks, scores, names and handwriting must be covered (whited out) in place. Do not
  remove the page instead.
- **Born-digital or scanned** are both accepted. If there is a choice of versions, take the born-digital one;
  else the best scan (at least 300 dpi, greyscale or colour rather than pure black and white, upright, complete
  pages). A better version replaces the file as a whole; it is not mixed with the old one.
- **Today only the text layer is used.** The current code extracts the PDF's embedded text and does not look at
  the page images. A born-digital PDF usually works as it is. A scan without a text layer, or a layout whose text
  comes out scrambled (multiple columns, formulas set as images, tables), needs `exam.txt` (3.2). Check what the
  text layer yields:
  `uv run python -c "from harness.exam_format import pdf_pages; print(pdf_pages(__import__('pathlib').Path('Data/exams/<exam>/Questions/exam.pdf')))"`.
- Figures and drawings are visible only as far as their labels and captions are real text.

### 3.2 The text version: `Questions/exam.txt` (optional)

A faithful plain-text transcription of `exam.pdf`, for when its text layer is missing or unusable. When it
exists, students read it instead of the PDF, so it must carry everything a student needs from the paper.

- **Faithful**: the complete paper, every part, in the original order, wording and language (German or English;
  do not translate). Do not add, drop, rephrase or "improve" questions; selecting which parts are graded is the
  manifest's job (section 5).
- **Page markers**: before the text of each page, a line `--- p. N ---`, N being the page number in `exam.pdf`.
- **Part labels** exactly as printed, each at the start of its own line, with the points if printed, e.g.
  `Aufgabe 1a (2 Punkte)` or `2(a) (1 point)`.
- **No answers, solutions, marks or handwriting**, even if the original shows them (they are redacted there too).
- **Formulas**: plain text or LaTeX (`$v = d/t$`, `10^{-8}`); keep units with every number.
- **Multiple choice**: every option with its number or letter exactly as in the original.
- **Tables**: as Markdown tables or aligned plain text.
- **Figures**: a bracketed line where the figure is, naming its page and giving the information a student needs,
  e.g. `[Figure, p. 3: p-V diagram of the Diesel cycle; states 1-4 with V1 = 2 L, ...]`. If a figure cannot be
  described fully, write what you can and add `(description incomplete)`.
- **Transcription errors**: if the text comes from OCR, correct errors in numbers, units, symbols and chemical
  formulas (e.g. `CaClz` → `CaCl2`, `8"Spyz` → `δ34S`); students and graders cannot recover them.

Example:

```text
--- p. 1 ---
Magmatismus und Vulkanismus - Prüfung 23.06.2005

Aufgabe 1a (2 Punkte)
Welche Phase im System Forsterit-Enstatit-SiO2 ist inkongruent, und was bedeutet inkongruent?
[Figure, p. 1: binary phase diagram forsterite-enstatite-SiO2; peritectic point R at 1150 °C, eutectic point E at 1000 °C, ...]

Aufgabe 1b (2 Punkte)
Wie lauten die peritektische Reaktion am Punkt R und die eutektische Reaktion am Punkt E?
```

Page images are not supplied: when needed they are rendered from `exam.pdf` (e.g. `pdftoppm -r 300 -png`), which
is why the PDF itself must be complete and of good quality.

### 3.3 The question list: `Questions/questions.json` (optional)

Needed only for `harness take --per-question`, which asks for one top-level question per request (with the whole
paper as context) and joins the answers. It lists the paper's top-level questions in order:

```json
{"questions": [
  {"label": "Aufgabe 1", "start": "Welche Phase im System Forsterit-Enstatit-SiO2"},
  {"label": "Aufgabe 2", "start": "Berechnen Sie die Temperatur"}
]}
```

- `label`: the question's label as printed (`"3"`, `"Aufgabe 2"`, `"Question 4."`), or a range such as `"1-20"`
  for a block of many very short items (multiple-choice or true/false statements) that is best answered at once.
- `start`: the question's first 5-10 words as printed, so the model can find it, also where labels repeat (a paper
  with several sections that each restart at 1, or several exam versions in one file).
- Top-level questions only, not their parts (a, b, c); every question, graded or not; no cover page, instructions or
  formula sheet. Students see this file, so it must not reveal anything beyond the paper itself.

`.work/scripts/build_question_index.py` drafts it with a model and checks it against the rubric's problem numbers;
review its warnings by hand.

## Grading files (our format)

Sections 4-7 describe the files we write ourselves to grade an exam. They are derived from the official solution
(`Rubrics/solution.pdf` when available) and are not received material, so their format is chosen for
convenience and can change; the rules below are what the current code and grader library require.

## 4. `exam_config.json`

Exactly these ten keys; unknown or missing keys are rejected (validated by `exam_common.load_config`). The
harness uses only `exam_id`, `exam_title`, `filename_pattern`, `identity_mode`, `notes` and `paths`; the others
must still be present and valid.

```json
{
  "schema_version": 1,
  "exam_id": "ERFA_MAGMATISMUS_FS2005_V1",
  "exam_title": "Metamorphose und Magmatismus II - Magmatismus und Vulkanismus, Prüfung 23.06.2005",
  "approved_for_scoring": false,
  "paths": {
    "manifest": "rubric_manifest.json",
    "rubric": "Rubrics/rubric.pdf",
    "prompt_template": "Prompts/prompt.template.txt",
    "prompt": "Prompts/prompt.txt",
    "exams": "RawExams",
    "evals": "evals"
  },
  "filename_pattern": "^(?P<id>[A-Za-z0-9][A-Za-z0-9._-]*)$",
  "identity_mode": "text",
  "max_combined_pdf_bytes": 50000000,
  "rubric_validation": {"mode": "headings", "approved_sha256": ""},
  "notes": "Candidate answers are typed model outputs labelled by part. ... (see below)"
}
```

| Key | Value | Rule |
|---|---|---|
| `schema_version` | `1` | integer 1 (validated) |
| `exam_id` | e.g. `"ERFA_MAGMATISMUS_FS2005_V1"` | nonempty; identical to the manifest's `exam_id` (validated). Uppercase with underscores by convention; change the `_V1` suffix when the rubric changes |
| `exam_title` | course, exam name, term | nonempty; shown to the grader |
| `approved_for_scoring` | `false` | boolean (validated); the harness ignores it |
| `paths` | exactly the six keys above | relative paths, no `..`, all distinct (validated). Keep the values shown: `manifest`, `rubric` and `prompt_template` must point at existing files; `prompt`, `exams` and `evals` are not used by the harness and need not exist |
| `filename_pattern` | `"^(?P<id>[A-Za-z0-9][A-Za-z0-9._-]*)$"` | valid regex with exactly one named group `id` (validated). Use this value: answers and grades are stored as `<model>.json` (section 9), and the grader library's `compile_ai_grades.py` finds result files with this pattern |
| `identity_mode` | `"text"` | `"numeric"` or `"text"` (validated); use `"text"` (model names are not numbers) |
| `max_combined_pdf_bytes` | `50000000` | integer 1..50,000,000 (validated); unused by the harness |
| `rubric_validation` | `{"mode": "headings", "approved_sha256": ""}` | validated. Use headings mode; it makes `prepare_exam.py` check the rubric headings against the manifest (section 8). (`sha256` mode exists for image-only rubric PDFs, but the harness cannot read those, see 6.3) |
| `notes` | string, may be empty | exam-wide instructions for the grader, inserted into its prompt verbatim |

### What to put in `notes`

The grader sees `notes` as authoritative exam-wide policy. Include:

- That answers are typed model outputs labelled by part (not handwriting).
- Tolerances: e.g. "For numeric answers use the tolerance in the item notes, otherwise about 5% (±8° for
  orientations, ±10° for stress axes)."
- Equivalences: "an equivalent answer earns full credit (equivalent algebraic form; a vector times any nonzero
  scalar; strike/dip given as the opposite azimuth ±180°)."
- Partial credit: "Award partial credit per criterion, never above the criterion maximum. Score correctness only,
  never style, length or language. Empty, irrelevant or refused answers get 0."
- Follow-through rules ("accept correct follow-through from the student's result in 2(a)").
- The multiple-choice key in words ("The MC keys are 1(a) option 2, 1(b) option 2").
- Exam-specific facts: excluded parts ("Drawing parts 3b, 4 are not scored"), assigned vs. official points.

## 5. `rubric_manifest.json`

The machine-readable list of scored criteria. The grader must return exactly one score per item, in this order.

```json
{
  "exam_id": "ERFA_MAGMATISMUS_FS2005_V1",
  "expected_total_max_points": 30,
  "items": [
    {
      "rubric_item": "1a.1",
      "rubric_name": "Inkongruente Phase benannt",
      "max_points": 1,
      "part_id": "1a",
      "problem_id": "1",
      "score_mode": "allowed",
      "notes": "",
      "dependencies": [],
      "allowed_points": [0, 1]
    },
    {
      "rubric_item": "1a.2",
      "rubric_name": "Bedeutung von inkongruent",
      "max_points": 1,
      "part_id": "1a",
      "problem_id": "1",
      "score_mode": "step",
      "notes": "Accept 'melts to a liquid of different composition plus another solid'.",
      "dependencies": [],
      "score_step": 0.5
    }
  ]
}
```

Top level: exactly `exam_id`, `expected_total_max_points`, `items` (validated).

- `exam_id`: same as in `exam_config.json` (validated).
- `expected_total_max_points`: the exact sum of all `max_points` (validated, exact decimal arithmetic).
- `items`: nonempty list, in exam order. Order matters: it is the order the grader must return.

Each item has these required keys (validated; no other keys than the optional ones below):

| Key | Rule |
|---|---|
| `rubric_item` | unique criterion id (also unique ignoring case), identifier syntax (section 2). Convention: `<part>.<n>`, e.g. `1a.1`, `1a.2`, or `2.a.b` |
| `rubric_name` | short display name, nonempty, on one line, at most about 48 characters (it must fit on one heading line of the rubric PDF, section 6) |
| `max_points` | positive number |
| `part_id` | the part this criterion scores, identifier syntax; matches the part label in the question paper and rubric (e.g. `1a`, `2(a)`, `5-1`) |
| `problem_id` | the problem the part belongs to (e.g. `1`); a `part_id` always maps to the same `problem_id` |
| `score_mode` | `"allowed"`, `"step"` or `"continuous"` (see below) |
| `notes` | string, may be empty; criterion-specific rule for the grader (tolerance, accepted alternatives) |
| `dependencies` | list of other `rubric_item` ids whose result this criterion may build on (follow-through); no self-references, no unknown ids, no cycles. Documentation for the grader, not arithmetic |

Score modes (validated, and the grader's scores are checked against them):

- `"allowed"`: requires `allowed_points`, a list ascending, unique, starting at `0` and ending at `max_points`,
  e.g. `[0, 1]` or `[0, 1, 3, 4]`. No `score_step`.
- `"step"`: requires `score_step` > 0 that divides `max_points` exactly, e.g. `0.5`. No `allowed_points`.
- `"continuous"`: any value in `0..max_points`. Neither `allowed_points` nor `score_step`.

Optional, multiple choice only: `correct_option` and `correct_answer`, both strings and always together, e.g.
`"correct_option": "2", "correct_answer": "divergent"`.

Guidance for splitting an official point value into criteria: one criterion per separately gradable element
(relation used, numeric result, unit, interpretation), with points summing to the part's official points. Use
`allowed` for all-or-nothing items (multiple choice, yes/no), `step` with `0.5` for most others.

## 6. `Rubrics/rubric.pdf`

The grader's main reference. It is read as extracted text (via `pypdf`, with `--- PDF p. N ---` markers per
page); the grader never sees images in it.

### 6.1 Required content

For every part, in exam order:

1. The part label and its points, e.g. `Aufgabe 1a - 2 points`.
2. The full question text (the grader does not see the question paper), with figure descriptions as in 3.1.
3. The reference answer, preferably the official model solution (Musterlösung), with intermediate results and
   units.
4. For each criterion of that part, in manifest order:
   - the heading line (6.2), exactly once;
   - the marking rule below it: what earns full, partial and zero credit, the tolerance, accepted equivalents,
     and follow-through rules.

Start the document with the exam title. Put nothing else on a line that could look like a heading.

### 6.2 Heading lines (checked by `prepare_exam.py`)

Each criterion has exactly one heading, a complete line of its own:

```
<rubric_item> - <rubric_name> - <max_points> point(s):
```

e.g. `1a.1 - Inkongruente Phase benannt - 1 point:` or `3.a.b - Epicentral distance value - 2 points:`.

- Separators are space, hyphen, space (` - `).
- `<max_points>` is a plain number with an optional decimal part (`2`, `1.5`), followed optionally by `point`,
  `points`, `Punkt` or `Punkte`, then an optional colon.
- The headings must appear in manifest order, there must be exactly as many headings as items, and each must
  match its item: `rubric_item` and `max_points` exactly, `rubric_name` after Unicode NFKC normalisation and
  removal of all whitespace.
- Nothing else in the PDF may match this pattern (e.g. a sentence like `Total - all parts - 30 points`).

### 6.3 PDF requirements

- Text-based (born-digital), so every heading and rule is extractable. An image-only rubric gives the grader no
  text at all, even though `sha256` validation mode would accept it.
- Each heading on one physical line: no line wraps inside a heading (keep `rubric_name` short).
- Any page size; figures may be included for humans but are invisible to the grader, so describe them in text.
- Generating it from Markdown or HTML (reportlab, pandoc, LaTeX) is fine.

## 7. `Prompts/prompt.template.txt`

The grader's general instructions. Copy `command_line_scoring/examples/minimal_exam/Prompts/prompt.template.txt`
unchanged (nonempty is required). The harness builds the grader's system prompt from it plus the manifest and
`notes` (`exam_common.generated_prompt`), and the user message from the rubric text and one answer
(`exam_format.grading_request`). Exam-specific rules belong in `notes`, item `notes` and the rubric, not here.

`Prompts/prompt.txt` is generated by `prepare_exam.py` (section 8) for reference; the harness does not read it.

## 8. Validating a new exam

From the repository root:

```bash
cd command_line_scoring
uv run --no-project --with-requirements requirements.txt \
    python prepare_exam.py --config ../Data/exams/<exam-name>/exam_config.json
```

This checks `exam_config.json`, `rubric_manifest.json` (all validated rules above) and the rubric headings
(6.2), and writes `Prompts/prompt.txt`. A good result prints
`<EXAM_ID>: <n> criteria, <total> points; rubric <p> pages`. Note that `harness grade` itself loads the config
and manifest but does not re-check the rubric headings, so run this once for every new or changed exam.

Then check by eye:

- The text students will read (`exam.txt`, or the text extracted from `exam.pdf`) contains every manifest part,
  labelled as in the manifest, and no solutions.
- Every rubric part repeats its question and has a reference answer.
- `harness take --exam <exam-name> --model <some model>` and `harness grade --exam <exam-name>` run without errors.

## 9. What the harness writes (do not supply)

- `answers/<run>/<model>.json`, written by `harness take` (`<run>` is named after the tools, e.g. `baseline`, or set
  with `--run`); `<model>` is the model id with every character outside
  `A-Za-z0-9._-` replaced by `_` (e.g. `CSCS-Inference_swiss-ai_Apertus-v1.5-70B`):
  `{"model", "run", "harness": {"system_prompt", "tools", "max_steps", "prompt", "per_question"}, "finished", "finish_reason", "steps", "answer",
  "messages"}`. `finished` is true only if the model ended the answer itself (`finish_reason` `"stop"`).
  `answer` is the student's final text; `messages` is the full conversation including tool calls.
  With `--per-question` (run `per-question`, `harness.per_question` true) there is no top-level `messages`; instead
  `questions` holds one entry per question of `questions.json`: `{"label", "finished", "finish_reason", "steps",
  "answer", "messages"}`. The top-level `answer` joins the answered questions; `finished` is true only if every
  question has an answer the model ended itself; `finish_reason` is that of the first question without one.
- `grades/<grader>_<version>/<run>/<model>.json`, written by `harness grade` (`<version>` is `GRADING_VERSION` in
  `src/harness/prompts.py`, the version of our marking rules), in the grader library's result format:
  `{"grades": [{"rubric_item", "rubric_name", "max_points", "awarded_points", "explanation"}, ...],
  "human_review_recommended", "human_review_reason"}`, one grade per manifest item in manifest order.
  `command_line_scoring/compile_ai_grades.py --evals-dir Data/exams/<exam>/grades/<grader>_<version>/<run>` turns these into
  spreadsheets.

Existing answers and grades are skipped; pass `--overwrite` to redo them after changing the exam.

## 10. Checklist for preparing an exam

1. Create `Data/exams/<exam-name>/` (section 2).
2. Put the received exam PDF in `Questions/exam.pdf`, unchanged except for redacting answers, marks and
   handwriting (3.1). Put the received official solution, if any, in `Rubrics/solution.pdf`.
3. Check the PDF's text layer (3.1). If it is missing or scrambled, write `Questions/exam.txt` as a faithful
   transcription (3.2).
4. Optionally write `Questions/questions.json` (3.3).
5. Write `rubric_manifest.json`: one item per gradable element, ids and score modes valid, total exact (5).
6. Write `Rubrics/rubric.pdf`: per part the question, reference answer, and per criterion its heading line and
   marking rule (6).
7. Write `exam_config.json` with the values in section 4 and exam-wide grader `notes`.
8. Copy `Prompts/prompt.template.txt` (7).
9. Run `prepare_exam.py` and fix every error (8).

Working examples: `Data/exams/erfa_*` (33 real ETH exams prepared by Jason Zhan, with `extras/` holding page images,
figure crops and descriptions; 32 of them with grading files); `command_line_scoring/docs/FORMATS.md` documents the grader library's side.
