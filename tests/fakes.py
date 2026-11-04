"""Shared test helpers: a scripted fake model that returns real OpenAI SDK message objects."""

from __future__ import annotations

from typing import Any

from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageToolCall
from openai.types.chat.chat_completion import Choice

from harness.config import ROOT

#: The grader's own two-answer example exam (from the command_line_scoring submodule).
MINIMAL_EXAM = ROOT / "command_line_scoring" / "examples" / "minimal_exam"


def reply(content: str | None = None, tool_calls: tuple[tuple[str, str, str], ...] = ()) -> ChatCompletionMessage:
    """Build an assistant message; each tool call is ``(id, tool name, JSON arguments)``."""
    return ChatCompletionMessage(
        role="assistant",
        content=content,
        tool_calls=[
            ChatCompletionMessageToolCall(id=i, type="function", function={"name": name, "arguments": arguments})
            for i, name, arguments in tool_calls
        ] or None,
    )


class FakeLLM:
    """Returns pre-scripted replies in order (like ``LLMClient.complete``) and records every request."""

    def __init__(self, replies: list[ChatCompletionMessage], finish_reason: str = "stop", model: str = "Org/Model") -> None:
        self.replies = list(replies)
        self.model = model
        self.finish_reason = finish_reason
        self.requests: list[dict[str, Any]] = []

    def complete(self, messages, tools=None, **kwargs):
        self.requests.append({"messages": list(messages), "tools": tools, **kwargs})
        return Choice(index=0, message=self.replies.pop(0), finish_reason=self.finish_reason)
