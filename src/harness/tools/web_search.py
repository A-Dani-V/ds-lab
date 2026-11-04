"""Placeholder ``web_search`` tool (``--web``). It returns a fixed result; replace ``web_search`` with a real API."""

from __future__ import annotations

from harness.tools.base import QUERY_PARAMETERS, Tool


def make_web_search_tool() -> Tool:
    """Create the ``web_search`` tool."""

    def web_search(query: str) -> str:
        return f"Web search is not configured yet, so there are no results for {query!r}; answer from your own knowledge."

    return Tool(
        name="web_search",
        description="Search the web for up-to-date information on a query.",
        parameters=QUERY_PARAMETERS,
        func=web_search,
    )
