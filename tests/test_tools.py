"""Tests for the tool registry and the retrieval tool."""

from __future__ import annotations

import pytest

from harness.tools import build_registry
from harness.tools.base import Tool, ToolRegistry
from harness.tools.retrieval import (
    Document,
    MarkdownBM25Backend,
    RetrievalBackend,
    make_retrieval_tool,
)

ADD = Tool(
    name="add",
    description="Add two numbers.",
    parameters={"type": "object", "properties": {"a": {}, "b": {}}},
    func=lambda a, b: str(a + b),
)


def test_registry_schema_and_call():
    registry = ToolRegistry([ADD])
    assert registry.schemas()[0]["function"]["name"] == "add"
    assert registry.call("add", '{"a": 1, "b": 2}') == "3"


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        ("missing", "{}", "unknown tool"),
        ("add", "not json", "could not parse"),
        ("add", '{"a": 1}', "Error while running add"),
    ],
)
def test_registry_returns_errors_as_strings(name, arguments, expected):
    assert expected in ToolRegistry([ADD]).call(name, arguments)


def test_build_registry_adds_only_the_requested_tools():
    assert len(build_registry(None, False)) == 0
    assert build_registry("wikipedia", True).names() == ["search_knowledge_base", "web_search"]  # loads nothing yet


def test_backend_results_are_formatted_with_sources():
    class OneDoc(RetrievalBackend):
        name = "test"

        def search(self, query, k=5):
            return [Document(text=f"about {query}", source="notes.md")]

    assert make_retrieval_tool(OneDoc()).func(query="plates") == "[1] (source: notes.md)\nabout plates"


def test_markdown_knowledge_base_finds_the_matching_section(tmp_path):
    (tmp_path / "Plate tectonics.md").write_text(
        "# Plate tectonics\n\nPlates move over the mantle and their boundaries are where most earthquakes happen.\n\n"
        "## Seafloor spreading\n\nNew oceanic crust forms at mid-ocean ridges, where hot mantle rock rises and melts, and then moves away from the ridge axis.\n")
    (tmp_path / "Minerals.md").write_text(
        "# Minerals\n\nFeldspars are the most abundant mineral group in the continental crust of the Earth.\n")
    docs = MarkdownBM25Backend(tmp_path).search("Where does new oceanic crust come from?", k=1)

    assert [d.source for d in docs] == ["Plate tectonics.md#Seafloor spreading"]
    assert (tmp_path / ".bm25").is_dir()  # the index and passages are saved for the next run
