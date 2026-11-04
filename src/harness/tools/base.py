"""The tool abstraction: a :class:`Tool` the model can call and the :class:`ToolRegistry` that runs it.

Tools always return a string, which goes back to the model verbatim as the ``role="tool"`` message.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

#: JSON-schema parameters of a tool that takes one free-text ``query``.
QUERY_PARAMETERS = {
    "type": "object",
    "properties": {"query": {"type": "string", "description": "What to search for."}},
    "required": ["query"],
}


@dataclass(frozen=True)
class Tool:
    """A function the model may call.

    Attributes:
        name: Identifier the model uses to call the tool.
        description: Explanation shown to the model; effectively part of the prompt.
        parameters: JSON schema (``type: object``) describing the arguments.
        func: Callable invoked with the parsed arguments as keyword arguments.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., str]


class ToolRegistry:
    """The tools available to an agent, looked up by name."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> list[str]:
        """Return the names of all tools."""
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        """Return all tool definitions in the OpenAI ``tools`` request format."""
        return [
            {"type": "function",
             "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in self._tools.values()
        ]

    def call(self, name: str, arguments: str) -> str:
        """Run a tool with JSON-encoded ``arguments`` and return its output.

        Errors (unknown tool, malformed JSON, an exception in the tool) are returned as text instead of
        raised, so the model sees what went wrong and can recover.
        """
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: unknown tool {name!r}. Available: {sorted(self._tools)}"
        try:
            kwargs = json.loads(arguments) if arguments else {}
        except json.JSONDecodeError as exc:
            return f"Error: could not parse arguments as JSON ({exc})."
        try:
            return str(tool.func(**kwargs))
        except Exception as exc:  # noqa: BLE001 -- surface any tool failure to the model
            return f"Error while running {name}: {type(exc).__name__}: {exc}"
