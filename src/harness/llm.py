"""Chat client for the Swiss AI endpoint (any OpenAI-compatible server works via ``SWISSAI_BASE_URL``)."""

from __future__ import annotations

import time
from typing import Any

from openai import OpenAI, RateLimitError
from openai.lib.streaming.chat import ChatCompletionStreamState
from openai.types.chat.chat_completion import Choice

from harness.config import Settings

#: Seconds without a streamed token before a request is given up. Slow models (6-16 tokens/s) are fine as long
#: as tokens keep coming.
TIMEOUT_SECONDS = 300
#: Retries for rate-limited requests (HTTP 429), each after the wait the server asks for.
RATE_LIMIT_RETRIES = 10


#: Reasoning that some models write inline in the reply instead of a separate field (start, end). Apertus 1.5
#: wraps it in <|inner_prefix|> ... <|inner_suffix|>, and the server passes both through as plain content.
INLINE_REASONING = (("<|inner_prefix|>", "<|inner_suffix|>"), ("<think>", "</think>"))


def split_inline_reasoning(text: str) -> tuple[str, str]:
    """Split a reply into (answer, reasoning) at inline reasoning markers; reasoning is ``""`` if there are none.

    The answer is what follows the last end marker. A reply that opens reasoning and never closes it (cut off while
    thinking) has no answer beyond what came before the start marker.
    """
    for start, end in INLINE_REASONING:
        if end in text:
            thought, _, answer = text.rpartition(end)
            return answer.strip(), thought.replace(start, "").strip()
        if start in text:
            before, _, thought = text.partition(start)
            return before.strip(), thought.strip()
    return text, ""


class LLMClient:
    """Chat-completion client bound to one model: ``model``, or ``settings.model`` if not given."""

    def __init__(self, settings: Settings, model: str | None = None) -> None:
        self.model = model or settings.model
        #: Token usage and hidden reasoning of the last reply (``None`` / ``""`` if the server sent none).
        self.last_usage: dict[str, Any] | None = None
        self.last_reasoning = ""
        # Timeouts are not retried (rerunning take/grade redoes what failed); rate limits are, in `_stream`.
        self._client = OpenAI(api_key=settings.api_key, base_url=settings.base_url,
                              timeout=TIMEOUT_SECONDS, max_retries=0)

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
                 **kwargs: Any) -> Choice:
        """Send the conversation and return the model's reply: ``.message`` plus ``.finish_reason``.

        ``tools`` is left out of the request when empty, so this also works on deployments without
        tool-calling support. ``kwargs`` are passed on to the API (e.g. ``max_tokens``, ``tool_choice``).
        """
        request: dict[str, Any] = {"model": self.model, "messages": messages,
                                   "stream_options": {"include_usage": True}, **kwargs}
        if tools:
            request["tools"] = tools
        state = ChatCompletionStreamState()  # reassembles the streamed chunks into one completion
        reasoning: list[str] = []
        self.last_usage = None
        for chunk in self._stream(request):
            if chunk.usage:  # the last chunk, with no choices
                self.last_usage = chunk.usage.model_dump(exclude_none=True)
            if not chunk.choices:
                continue
            state.handle_chunk(chunk)
            # vLLM streams hidden reasoning as `reasoning_content` (or `reasoning`), which the SDK does not keep.
            extra = chunk.choices[0].delta.model_extra or {}
            reasoning.append(extra.get("reasoning_content") or extra.get("reasoning") or "")
        self.last_reasoning = "".join(reasoning)
        if state._ChatCompletionStreamState__current_completion_snapshot is None:  # type: ignore[attr-defined]
            # Otherwise the SDK fails with a bare AssertionError. Seen when a queued request is cut off server-side.
            raise RuntimeError("the stream ended before the model sent any reply")
        # Not get_final_completion(): it raises on finish_reason "length", and we want the cut-off reply.
        choice = state.current_completion_snapshot.choices[0]
        if choice.message.content:
            choice.message.content, inline = split_inline_reasoning(choice.message.content)
            self.last_reasoning = "\n\n".join(filter(None, (self.last_reasoning, inline)))
        return choice

    def _stream(self, request: dict[str, Any]):
        """Start the streamed request, waiting out up to ``RATE_LIMIT_RETRIES`` rate limits."""
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            try:
                return self._client.chat.completions.create(**request, stream=True)
            except RateLimitError as err:
                if attempt == RATE_LIMIT_RETRIES:
                    raise
                time.sleep(float(err.response.headers.get("retry-after", 30)))

    def list_models(self) -> list[str]:
        """Return the identifiers of all models currently served by the endpoint."""
        return sorted(m.id for m in self._client.models.list())
