"""Chat client for the Swiss AI endpoint (any OpenAI-compatible server works via ``SWISSAI_BASE_URL``)."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import time
from pathlib import Path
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


class RateLimiter:
    """Spaces requests so that all processes together send at most ``per_minute`` in any 60 seconds.

    The send times are kept in a file shared by every process on this machine (locked while used), because the
    platform's limit counts all requests of an API key, and parallel runs would otherwise use it up with retries.
    """

    def __init__(self, per_minute: int, path: Path = Path(tempfile.gettempdir()) / "swissai_requests.json") -> None:
        self.per_minute, self.path = per_minute, path

    def wait(self) -> None:
        """Block until a request may be sent, and record it."""
        while True:
            with open(self.path, "a+") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                f.seek(0)
                now = time.time()
                try:
                    sent = [t for t in json.loads(f.read() or "[]") if now - t < 60]
                except json.JSONDecodeError:
                    sent = []
                if len(sent) < self.per_minute:
                    f.seek(0)
                    f.truncate()
                    f.write(json.dumps(sent + [now]))
                    return
                pause = 60 - (now - min(sent)) + 0.1
            time.sleep(pause)


def _limiter() -> RateLimiter | None:
    """The shared limiter if ``SWISSAI_REQUESTS_PER_MINUTE`` is set (e.g. 14 for the platform's 15)."""
    per_minute = os.environ.get("SWISSAI_REQUESTS_PER_MINUTE")
    return RateLimiter(int(per_minute)) if per_minute else None


class LLMClient:
    """Chat-completion client bound to one model: ``model``, or ``settings.model`` if not given.

    ``reply_seconds`` limits how long one reply may stream. When it runs out the stream is closed and the reply so
    far is returned with ``finish_reason == "time_limit"``. ``None`` means no limit.
    """

    def __init__(self, settings: Settings, model: str | None = None, reply_seconds: float | None = None) -> None:
        self.model = model or settings.model
        self.reply_seconds = reply_seconds
        self._limiter = _limiter()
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
        stream = self._stream(request)
        deadline = time.monotonic() + self.reply_seconds if self.reply_seconds else None
        timed_out = False
        for chunk in stream:
            state.handle_chunk(chunk)
            if deadline and time.monotonic() > deadline:
                stream.close()
                timed_out = True
                break
        # Not get_final_completion(): it raises on finish_reason "length", and we want the cut-off reply.
        choice = state.current_completion_snapshot.choices[0]
        return choice.model_copy(update={"finish_reason": "time_limit"}) if timed_out else choice

    def _stream(self, request: dict[str, Any]):
        """Start the streamed request, waiting out up to ``RATE_LIMIT_RETRIES`` rate limits."""
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            if self._limiter:
                self._limiter.wait()
            try:
                return self._client.chat.completions.create(**request, stream=True)
            except RateLimitError as err:
                if attempt == RATE_LIMIT_RETRIES:
                    raise
                time.sleep(float(err.response.headers.get("retry-after", 30)))

    def list_models(self) -> list[str]:
        """Return the identifiers of all models currently served by the endpoint."""
        return sorted(m.id for m in self._client.models.list())
