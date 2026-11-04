"""Tools the agent can call; :func:`build_registry` assembles them for one run."""

from __future__ import annotations

from harness.tools.base import ToolRegistry
from harness.tools.retrieval import KNOWLEDGE_BASE_DIR, KNOWLEDGE_BASES, MarkdownBM25Backend, make_retrieval_tool
from harness.tools.web_search import make_web_search_tool


def build_registry(db: str | None, web: bool) -> ToolRegistry:
    """Return search over knowledge base ``db`` (a folder in ``Data/knowledge_base/``), plus ``web_search`` if ``web``."""
    tools = [make_retrieval_tool(MarkdownBM25Backend(KNOWLEDGE_BASE_DIR / db))] if db else []
    if web:
        tools.append(make_web_search_tool())
    return ToolRegistry(tools)


__all__ = ["KNOWLEDGE_BASES", "build_registry"]
