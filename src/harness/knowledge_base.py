"""Build a Markdown knowledge base from a folder of study material (``harness build-kb``).

The search tools read Markdown only (:class:`~harness.tools.retrieval.MarkdownBM25Backend`). This module converts
``Data/study_collection/`` (lecture scripts, student summaries, Wikipedia articles, other universities' courses;
mostly PDFs) into ``Data/knowledge_base/<name>/``, keeping the folder layout so a course's material stays in
``<name>/<course>/`` and searches can be limited to one course (see :mod:`harness.harnesses`).

Each source file becomes ``<same path>.md``: a ``# title`` line, then one ``## p. N`` section per PDF page (so a
retrieved passage says which page it is from), or the file's text for ``.txt`` and ``.md``. PDFs without a text
layer (scans) and other formats are skipped and listed in ``MANIFEST.json``. Exams and solutions were already left
out when the collection was assembled (``EXCLUDED_FILES.txt``); as a second line of defence, any path with an
``exams`` folder or an ``EXAM_TOPICS.md`` is skipped here too.
"""

from __future__ import annotations

import json
import logging
import re
import signal
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pypdf import PdfReader

from harness.config import DATA_DIR

STUDY_COLLECTION = DATA_DIR / "study_collection"
#: Navigation pages and bookkeeping files: links and file lists, not subject matter.
SKIP_NAMES = {"INDEX.md", "RELATED.md", "README.md", "EXAM_TOPICS.md", "EXCLUDED_FILES.txt", "robots.txt"}
#: A page (or file) with less text than this is treated as empty, e.g. a scanned image or a title slide.
MIN_PAGE_CHARS = 40
MIN_FILE_CHARS = 200
#: Share of letters below which a file counts as data, not text (prose is about 75 % letters).
MIN_LETTER_SHARE = 0.4
#: Seconds one PDF may take; some are very large or malformed.
PDF_TIMEOUT = 300


def title_of(path: Path) -> str:
    """Return a readable title for a source file.

    ERFA student uploads (``documents/<slug>/00_file.pdf``) take the ``display_name`` from ``documents/<slug>.json``;
    other files use their name without a leading number (``03_Plate_tectonics.txt`` -> ``Plate tectonics``).
    """
    meta = path.parent.with_suffix(".json")
    if path.parent.parent.name == "documents" and meta.is_file():
        try:
            return json.loads(meta.read_text(encoding="utf-8"))["display_name"]
        except (ValueError, KeyError):
            pass
    return re.sub(r"^\d+_", "", path.stem).replace("_", " ").strip() or path.stem


def _clean(text: str) -> str:
    """Normalise extracted text: no NUL bytes or trailing spaces, at most one blank line in a row."""
    text = text.replace("\x00", "").replace("\r", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"(?m)^#", r"\\#", text)  # a line starting with '#' must not become a Markdown heading
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _timeout(signum, frame):
    raise TimeoutError(f"PDF took longer than {PDF_TIMEOUT} s")


def convert(path: Path) -> str | None:
    """Return the Markdown for one source file, or ``None`` if it has no usable text."""
    title = title_of(path)
    if path.suffix.lower() == ".pdf":
        signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(PDF_TIMEOUT)
        try:
            pages = [_clean(page.extract_text() or "") for page in PdfReader(path).pages]
        finally:
            signal.alarm(0)
        body = "\n\n".join(f"## p. {n}\n\n{text}" for n, text in enumerate(pages, 1) if len(text) >= MIN_PAGE_CHARS)
    else:
        body = _clean(path.read_text(encoding="utf-8", errors="replace"))
        if body.startswith("\\# "):  # a Markdown file's own title
            title, _, body = body[3:].partition("\n")
            body = body.strip()
        if path.suffix.lower() == ".md":
            body = re.sub(r"(?m)^\\#", "#", body)  # keep a Markdown file's own headings
    if len(body) < MIN_FILE_CHARS or sum(c.isalpha() for c in body) < MIN_LETTER_SHARE * len(body):
        return None  # empty, or a table of numbers (instrument data, coordinates) rather than prose
    return f"# {title.strip()}\n\n{body}\n"


def sources(root: Path) -> tuple[list[Path], Counter]:
    """Return the files under ``root`` to convert, and a count of skipped files by reason."""
    files, skipped = [], Counter()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root)
        if "exams" in rel.parts or path.name in SKIP_NAMES:
            skipped["excluded"] += 1
        elif path.suffix.lower() in {".pdf", ".txt", ".md"}:
            files.append(path)
        else:
            skipped[f"format {path.suffix.lower() or '(none)'}"] += 1
    return files, skipped


def _job(args: tuple[Path, Path]) -> tuple[str, str]:
    """Convert one file into ``target``; return (relative source, outcome)."""
    path, target = args
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    try:
        markdown = convert(path)
    except Exception as err:  # noqa: BLE001 -- a broken file must not stop the build
        return str(path), f"error: {type(err).__name__}: {err}"[:300]
    if markdown is None:
        return str(path), "no text"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(markdown, encoding="utf-8")
    return str(path), "ok"


def build(source: Path, target: Path, workers: int = 16, overwrite: bool = False) -> dict:
    """Convert every file in ``source`` into ``target`` and write ``target/MANIFEST.json``; return the manifest.

    Files whose Markdown already exists (and is newer than the source) are kept unless ``overwrite``, so an
    interrupted build can be restarted. The search index in ``target/.bm25*`` is deleted, since it is out of date.
    """
    files, skipped = sources(source)
    jobs, kept = [], 0
    for path in files:
        out = target / f"{path.relative_to(source).as_posix()}.md"
        if not overwrite and out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
            kept += 1
        else:
            jobs.append((path, out))
    print(f"{len(files)} files to convert ({kept} already done), {sum(skipped.values())} skipped", flush=True)
    outcomes: dict[str, str] = {}
    with ProcessPoolExecutor(workers) as pool:
        for i, (path, outcome) in enumerate(pool.map(_job, jobs, chunksize=4), 1):
            outcomes[str(Path(path).relative_to(source))] = outcome
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)
    for cache in target.glob(".bm25*"):
        _remove_tree(cache)
    counts = Counter(o.split(":")[0] for o in outcomes.values())
    manifest = {
        "source": str(source),
        "converted": counts["ok"] + kept,
        "no_text": sorted(p for p, o in outcomes.items() if o == "no text"),
        "errors": {p: o for p, o in outcomes.items() if o.startswith("error")},
        "skipped": dict(skipped),
    }
    old = target / "MANIFEST.json"
    if old.exists() and kept:  # keep what earlier builds found out about the files they converted
        previous = json.loads(old.read_text(encoding="utf-8"))
        manifest["no_text"] = sorted(set(manifest["no_text"]) | set(previous.get("no_text", [])))
    target.mkdir(parents=True, exist_ok=True)
    old.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{manifest['converted']} converted, {len(manifest['no_text'])} without text, "
          f"{len(manifest['errors'])} errors -> {target}", file=sys.stderr)
    return manifest


def _remove_tree(path: Path) -> None:
    """Delete a cache folder (files first, then the folders)."""
    for p in sorted(path.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        p.unlink() if p.is_file() else p.rmdir()
    path.rmdir()
