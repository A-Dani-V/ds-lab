"""Tests for the harness types, the knowledge-base builder and the exam text helpers (offline)."""

from __future__ import annotations

import json

import pytest
from fakes import FakeLLM, reply

from harness import exams
from harness.agent import Agent
from harness.exam_format import query_chunks, question_segment
from harness.harnesses import Harness, course_paths, exam_course, prefetch
from harness.knowledge_base import build, convert
from harness.tools.retrieval import Document, MarkdownBM25Backend, RetrievalBackend

PROSE = "Seismic waves travel through the Earth and are recorded by seismometers at the surface. " * 4


def study_setup(tmp_path):
    """A study collection with two courses and one related textbook, its knowledge base and an exam folder."""
    collection, kb = tmp_path / "study_collection", tmp_path / "knowledge_base"
    files = {
        "seismologie/lecture_material/script.md": f"# Seismology script\n\n## P waves\n\n{PROSE}",
        "seismologie/course/COURSE.md": "# Seismologie\n\nLecturer: A. Example. Written exam, 90 minutes. " * 5,
        "seismologie/RELATED.md": "- [Igel](../_related/lmu_igel/INDEX.md)\n",
        "_related/lmu_igel/notes.md": "# Igel notes\n\n## Surface waves\n\n" + "Rayleigh and Love surface waves. " * 10,
        "_related/other_book/notes.md": "# Other\n\n## Glaciers\n\n" + "Glaciers flow under their own weight. " * 10,
        "geochemiei/notes.md": "# Geochemistry\n\n## Isotopes\n\n" + "Radioactive isotopes decay at fixed rates. " * 10,
    }
    for rel, text in files.items():
        (collection / rel).parent.mkdir(parents=True, exist_ok=True)
        (collection / rel).write_text(text)
    for rel in files:
        if rel.endswith("notes.md") or "lecture_material" in rel:
            (kb / "study" / f"{rel}.md").parent.mkdir(parents=True, exist_ok=True)
            (kb / "study" / f"{rel}.md").write_text((collection / rel).read_text())
    exam_dir = tmp_path / "exams" / "erfa_seismologie_abc123"
    (exam_dir / "Questions").mkdir(parents=True)
    (exam_dir / "Questions" / "exam.txt").write_text(
        "--- p. 1 ---\n1(a) How fast do P waves travel through the Earth's mantle?\n"
        "--- p. 2 ---\n1(b) Which surface waves follow the body waves on a seismogram?\n")
    return collection, kb, exam_dir


def test_exam_course_keeps_underscores_in_the_course_name(tmp_path):
    assert exam_course(tmp_path / "erfa_mathematikiii_0_pifr77kc") == "mathematikiii_0"


def test_course_scope_is_the_course_and_its_related_material(tmp_path):
    collection, kb, exam_dir = study_setup(tmp_path)
    assert course_paths(kb / "study", "seismologie", collection) == [kb / "study" / "seismologie",
                                                                       kb / "study" / "_related" / "lmu_igel"]
    backend = Harness(db="study", scope="course").backend(exam_dir, kb, collection)
    sources = {d.source.split("#")[0] for q in ("waves", "glaciers", "isotopes") for d in backend.search(q)}
    assert sources == {"seismologie/lecture_material/script.md.md", "_related/lmu_igel/notes.md.md"}
    assert (kb / "study" / ".bm25_scopes" / "seismologie").is_dir()


def test_run_names_list_the_harness_settings():
    assert Harness().run_name() == "baseline"
    assert Harness(db="study").run_name() == "study"
    assert Harness(db="study", scope="course", retrieval="prefetch", briefing=True).run_name(
        "follow-paper", per_question=True) == "study+course+prefetch+briefing+per-question+follow-paper"
    with pytest.raises(ValueError):
        Harness(retrieval="prefetch")  # nothing to retrieve from


def test_prefetch_puts_passages_in_the_prompt_and_gives_no_tools(tmp_path):
    collection, kb, exam_dir = study_setup(tmp_path)
    harness = Harness(db="study", retrieval="prefetch")
    backend = harness.backend(exam_dir, kb, collection)
    student = FakeLLM([reply("1(a)\nAbout 8-13 km/s.")])
    exams.take(Agent(student, harness.tools(backend), max_steps=2), "Org/Toy", exam_dir, harness.run_name(), False,
               context=lambda text: harness.context(exam_dir, text, backend, collection),
               settings=harness.settings())

    prompt = student.requests[0]["messages"][-1]["content"]
    assert prompt.startswith("--- REFERENCE MATERIAL ---") and "(source: seismologie/lecture_material" in prompt
    assert prompt.index("REFERENCE MATERIAL") < prompt.index("--- EXAM ---") and student.requests[0]["tools"] is None
    record = json.loads((exam_dir / "answers" / "study+prefetch" / "Org_Toy.json").read_text())
    assert record["harness"]["retrieval"] == "prefetch" and record["harness"]["db"] == "study"


def test_agentic_rag_gives_the_search_tool(tmp_path):
    collection, kb, exam_dir = study_setup(tmp_path)
    harness = Harness(db="study", scope="course")
    tools = harness.tools(harness.backend(exam_dir, kb, collection))
    assert tools.names() == ["search_knowledge_base"]
    assert "Rayleigh" in tools.call("search_knowledge_base", '{"query": "surface waves"}')
    context = harness.context(exam_dir, "1(a) P waves", harness.backend(exam_dir, kb, collection), collection)
    assert context.startswith("--- COURSE MATERIAL ---") and "this course's material" in context
    assert "REFERENCE MATERIAL" not in context  # the model searches itself


def test_briefing_adds_the_course_catalogue_entry(tmp_path):
    collection, _, exam_dir = study_setup(tmp_path)
    context = Harness(briefing=True).context(exam_dir, "paper", None, collection)
    assert context.startswith("--- COURSE INFORMATION ---") and "Written exam, 90 minutes" in context


def test_prefetch_takes_every_querys_best_passage_first_and_stops_at_the_budget():
    class Fixed(RetrievalBackend):
        name = "fixed"

        def search(self, query, k=5):
            return [Document(text=f"{query}-{i}" * 10, source=f"{query}{i}.md") for i in range(k)]

    docs = prefetch(Fixed(), ["a", "b"], per_query=2)
    assert [d.source for d in docs] == ["a0.md", "b0.md", "a1.md", "b1.md"]
    assert [d.source for d in prefetch(Fixed(), ["a", "b"], per_query=2, max_chars=70)] == ["a0.md", "b0.md"]


def test_query_chunks_splits_by_page_and_drops_page_furniture():
    text = "--- p. 1 ---\nSeite 1\n--- p. 2 ---\n" + ("A long paragraph about folds. " * 30 + "\n\n") * 3
    chunks = query_chunks(text, max_chars=1000)
    assert len(chunks) == 3 and all(len(c) <= 1000 for c in chunks) and "Seite 1" not in chunks


def test_question_segment_runs_to_the_next_question():
    paper = "Intro\n1. Which unit measures speed?\n2. Name a mineral."
    questions = [{"label": "1", "start": "Which unit"}, {"label": "2", "start": "Name a mineral"}]
    assert question_segment(paper, questions, 0) == "Which unit measures speed?\n2. "
    assert question_segment(paper, questions, 1) == "Name a mineral."


def test_convert_skips_data_tables_and_keeps_markdown_headings(tmp_path):
    (tmp_path / "table.txt").write_text("1.0\t2.0\t3.0\n" * 50)
    (tmp_path / "notes.md").write_text(f"# Notes\n\n## Waves\n\n{PROSE}")
    assert convert(tmp_path / "table.txt") is None
    assert convert(tmp_path / "notes.md").startswith("# Notes\n\n## Waves\n")


def test_build_leaves_out_exams_and_navigation_pages(tmp_path):
    source, target = tmp_path / "src", tmp_path / "kb"
    for rel in ("course/exams/1/exam.txt", "course/EXAM_TOPICS.md", "course/RELATED.md", "course/notes.txt"):
        (source / rel).parent.mkdir(parents=True, exist_ok=True)
        (source / rel).write_text(PROSE)
    manifest = build(source, target, workers=1)
    assert [p.relative_to(target).as_posix() for p in target.rglob("*.md")] == ["course/notes.txt.md"]
    assert manifest["skipped"] == {"excluded": 3}


def test_long_lines_are_split_into_passages_instead_of_cut_off(tmp_path):
    sentence = "Plate boundaries are where most earthquakes happen. "
    (tmp_path / "long.md").write_text("# Long\n\n" + sentence * 100)  # one 5,000-character line
    backend = MarkdownBM25Backend(tmp_path)
    passages = [d.text for d in backend.search("plate boundaries earthquakes", k=10)]
    assert len(passages) == 3 and sum(map(len, passages)) > 4900
