"""The agent loop: call the model, run the tools it asks for, feed the results back, repeat."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from harness.prompts import EXAM_SYSTEM_PROMPT, TIME_UP_PROMPT
from harness.tools.base import ToolRegistry

#: Request options for the forced final answer after a time limit: thinking off (Kimi and GLM chat templates).
NO_THINKING: dict[str, Any] = {"extra_body": {"chat_template_kwargs": {"thinking": False}}}


class ChatModel(Protocol):
    """What the agent needs from an LLM client (see :class:`harness.llm.LLMClient`)."""

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
                 **kwargs: Any) -> Any: ...


@dataclass
class AgentResult:
    """Outcome of :meth:`Agent.run`.

    Attributes:
        answer: Final assistant text (empty if ``max_steps`` was exhausted).
        messages: Complete conversation, including every tool call and tool result.
        steps: Number of model calls made.
        finish_reason: Why the model's last reply ended (``"stop"`` when it finished, ``"length"`` when cut off;
            ``None`` if the stream ended without saying).
        finished: ``True`` only if the model ended its answer itself (``finish_reason == "stop"``) within ``max_steps``.
        forced_answer: ``True`` if the reply ran out of time (``finish_reason == "time_limit"``) and the answer comes
            from the follow-up request that asked for the final answer (see :data:`harness.prompts.TIME_UP_PROMPT`).
    """

    answer: str
    messages: list[dict[str, Any]]
    steps: int = 0
    finish_reason: str | None = None
    finished: bool = False
    forced_answer: bool = False


class Agent:
    """Tool-calling agent around a chat model.

    Args:
        llm: Object with a ``complete(messages, tools)`` method returning an OpenAI ``Choice``.
        tools: Tools the model may call. ``None`` or empty means plain question answering.
        system_prompt: System message prepended to every conversation.
        max_steps: Maximum number of model calls per question. On the last one tools are switched off
            (``tool_choice="none"``), so the model has to answer instead of calling tools forever.
        verbose: Print each tool call and its output while running.
    """

    def __init__(
        self,
        llm: ChatModel,
        tools: ToolRegistry | None = None,
        system_prompt: str = EXAM_SYSTEM_PROMPT,
        max_steps: int = 8,
        verbose: bool = False,
    ) -> None:
        self.llm = llm
        self.tools = tools or ToolRegistry()
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.verbose = verbose

    def run(self, question: str) -> AgentResult:
        """Answer one question, calling tools as the model requests."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": question},
        ]
        result = AgentResult(answer="", messages=messages)
        schemas = self.tools.schemas() or None

        for step in range(1, self.max_steps + 1):
            force_answer = {"tool_choice": "none"} if schemas and step == self.max_steps else {}
            choice = self.llm.complete(messages, tools=schemas, **force_answer)
            reply = choice.message
            result.steps += 1
            # Only these fields go back to the API; vLLM extras such as reasoning_content are dropped.
            messages.append(reply.model_dump(include={"role", "content", "tool_calls"}, exclude_none=True))
            if not reply.tool_calls:
                if choice.finish_reason == "time_limit":
                    choice = self._force_answer(messages, reply)
                    result.steps += 1
                    result.forced_answer = True
                result.answer = choice.message.content or ""
                result.finish_reason = choice.finish_reason
                result.finished = choice.finish_reason == "stop"
                return result

            for call in reply.tool_calls:
                output = self.tools.call(call.function.name, call.function.arguments)
                if self.verbose:
                    print(f"[tool] {call.function.name}({call.function.arguments})\n  -> {output}")
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})

        return result

    def _force_answer(self, messages: list[dict[str, Any]], reply: Any) -> Any:
        """Ask once more for the final answer, with thinking off, after ``reply`` ran out of time."""
        reasoning = (reply.model_extra or {}).get("reasoning") or ""
        so_far = "\n\n".join(part for part in (reasoning, reply.content or "") if part.strip()) or "(nothing yet)"
        messages.append({"role": "user", "content": TIME_UP_PROMPT.format(so_far=so_far)})
        choice = self.llm.complete(messages, **NO_THINKING)
        messages.append(choice.message.model_dump(include={"role", "content"}, exclude_none=True))
        return choice
