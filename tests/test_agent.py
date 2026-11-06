"""Agent-loop tests using a scripted fake model (no network access)."""

from __future__ import annotations

from fakes import FakeLLM, reply

from harness.agent import Agent
from harness.tools.base import Tool, ToolRegistry

ECHO = ToolRegistry([Tool(
    name="echo",
    description="Echo the input.",
    parameters={"type": "object", "properties": {"text": {"type": "string"}}},
    func=lambda text: f"echo:{text}",
)])


def test_plain_answer_without_tools_sends_no_tool_schemas():
    llm = FakeLLM([reply("2(a)\n42")])
    result = Agent(llm).run("q")

    assert result.answer == "2(a)\n42"
    assert result.finished and result.steps == 1
    assert llm.requests[0]["tools"] is None


def test_tool_call_is_executed_and_fed_back():
    llm = FakeLLM([reply(tool_calls=(("c1", "echo", '{"text": "hi"}'),)), reply("done")])
    result = Agent(llm, ECHO).run("q")

    assert result.answer == "done" and result.steps == 2
    # The second request contains the assistant's tool call and the tool's result.
    second = llm.requests[1]["messages"]
    assert second[-2]["tool_calls"][0]["id"] == "c1"
    assert second[-1] == {"role": "tool", "tool_call_id": "c1", "content": "echo:hi"}


def test_max_steps_stops_endless_tool_calling_and_forces_an_answer_on_the_last_step():
    llm = FakeLLM([reply(tool_calls=(("c", "echo", '{"text": "x"}'),))] * 3)
    result = Agent(llm, ECHO, max_steps=3).run("q")

    assert not result.finished and result.answer == "" and result.steps == 3
    assert [r.get("tool_choice") for r in llm.requests] == [None, None, "none"]


def test_answer_cut_off_at_the_length_limit_is_not_finished():
    result = Agent(FakeLLM([reply("2(a) The half-spreading rate is")], finish_reason="length")).run("q")
    assert result.answer and not result.finished


def test_llm_client_waits_out_a_rate_limit(monkeypatch):
    from types import SimpleNamespace

    import openai
    from openai.types.chat import ChatCompletionChunk

    from harness import llm
    from harness.config import Settings

    response = SimpleNamespace(status_code=429, headers={"retry-after": "7"}, request=None)  # the HTTP reply
    chunk = ChatCompletionChunk(id="1", created=0, model="m", object="chat.completion.chunk", choices=[
        {"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}])
    calls, waits = [], []

    def create(**request):
        calls.append(request)
        if len(calls) == 1:
            raise openai.RateLimitError("rate limited", response=response, body=None)
        return iter([chunk])

    client = llm.LLMClient(Settings(api_key="sk-test", base_url="http://test", model="m"))
    monkeypatch.setattr(client._client.chat.completions, "create", create)
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    choice = client.complete([{"role": "user", "content": "hello"}])

    assert choice.message.content == "hi" and len(calls) == 2 and waits == [7.0]


def test_a_reply_that_runs_out_of_time_is_followed_by_a_forced_answer():
    from harness.agent import NO_THINKING

    class TimedOutOnce(FakeLLM):
        def complete(self, messages, tools=None, **kwargs):
            choice = super().complete(messages, tools, **kwargs)
            return choice.model_copy(update={"finish_reason": "time_limit"}) if len(self.requests) == 1 else choice

    first = reply("1(a) draft")
    first.reasoning = "the speed is distance over time"  # what vLLM streams as the reasoning field
    llm = TimedOutOnce([first, reply("1(a)\nm/s")])
    result = Agent(llm, max_steps=3).run("Which unit measures speed?")

    assert result.answer == "1(a)\nm/s" and result.forced_answer and result.finished and result.steps == 2
    time_up = llm.requests[1]["messages"][-1]["content"]
    assert "Your time is up" in time_up and "distance over time" in time_up and "1(a) draft" in time_up
    assert llm.requests[1]["extra_body"] == NO_THINKING["extra_body"]


def test_llm_client_stops_a_reply_at_its_time_limit(monkeypatch):
    from openai.types.chat import ChatCompletionChunk

    from harness import llm
    from harness.config import Settings

    def chunks():
        for word in ("think ", "more ", "forever "):
            yield ChatCompletionChunk(id="1", created=0, model="m", object="chat.completion.chunk", choices=[
                {"index": 0, "delta": {"role": "assistant", "content": word}, "finish_reason": None}])

    clock = iter(range(0, 1000, 100))  # every call to the clock moves 100 s on
    client = llm.LLMClient(Settings(api_key="sk-test", base_url="http://test", model="m"), reply_seconds=150)
    monkeypatch.setattr(client._client.chat.completions, "create", lambda **request: chunks())
    monkeypatch.setattr(llm.time, "monotonic", lambda: next(clock))
    choice = client.complete([{"role": "user", "content": "hello"}])

    assert choice.finish_reason == "time_limit" and choice.message.content == "think more "
