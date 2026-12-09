"""Agent-loop tests using a scripted fake model (no network access)."""

from __future__ import annotations

from fakes import FakeLLM, reply

from harness.agent import Agent
from harness.prompts import FINAL_STEP_PROMPT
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

    assert result.steps == 3 and result.answer == "" and not result.finished
    assert [r["tools"] is None for r in llm.requests] == [False, False, True]  # no tools on the last step
    assert llm.requests[-1]["messages"][-1]["content"] == FINAL_STEP_PROMPT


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


def test_inline_reasoning_is_split_off_the_answer():
    from harness.llm import split_inline_reasoning
    assert split_inline_reasoning("<|inner_prefix|>Let me think.<|inner_suffix|>1(a)\nm/s") == ("1(a)\nm/s", "Let me think.")
    assert split_inline_reasoning("Plan first.<|inner_suffix|>1(a) m/s") == ("1(a) m/s", "Plan first.")
    assert split_inline_reasoning("<|inner_prefix|>Still thinking when cut off") == ("", "Still thinking when cut off")
    assert split_inline_reasoning("<think>hmm</think> 1(a)") == ("1(a)", "hmm")
    assert split_inline_reasoning("1(a) m/s") == ("1(a) m/s", "")


def test_a_tool_call_with_malformed_arguments_is_not_sent_back_as_is():
    llm = FakeLLM([reply(tool_calls=(("c1", "echo", '{"text": "cut off'),)), reply("done")])
    result = Agent(llm, ECHO).run("q")

    assert result.answer == "done"
    second = llm.requests[1]["messages"]
    assert second[-2]["tool_calls"][0]["function"]["arguments"] == "{}"  # the server would refuse the broken JSON
    assert second[-1]["content"].startswith("error: the arguments")
