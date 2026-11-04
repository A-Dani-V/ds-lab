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


class LLMClient:
    """Chat-completion client bound to one model: ``model``, or ``settings.model`` if not given."""

    def __init__(self, settings: Settings, model: str | None = None) -> None:
        self.model = model or settings.model
        # Timeouts are not retried (rerunning take/grade redoes what failed); rate limits are, in `_stream`.
        self._client = OpenAI(api_key=settings.api_key, base_url=settings.base_url,
                              timeout=TIMEOUT_SECONDS, max_retries=0)

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
                 **kwargs: Any) -> Choice:
        """Send the conversation and return the model's reply: ``.message`` plus ``.finish_reason``.

        ``tools`` is left out of the request when empty, so this also works on deployments without
        tool-calling support. ``kwargs`` are passed on to the API (e.g. ``max_tokens``, ``tool_choice``).
        """
        request: dict[str, Any] = {"model": self.model, "messages": messages, **kwargs}
        if tools:
            request["tools"] = tools
        state = ChatCompletionStreamState()  # reassembles the streamed chunks into one completion
        for chunk in self._stream(request):
            state.handle_chunk(chunk)
        # Not get_final_completion(): it raises on finish_reason "length", and we want the cut-off reply.
        return state.current_completion_snapshot.choices[0]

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
