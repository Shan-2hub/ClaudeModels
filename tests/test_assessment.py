from __future__ import annotations

import json
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from claude_common import (
    ClaudeClient,
    MaxTokensReached,
    OutputValidationError,
    StepLimitExceeded,
    TokenBudgetExceeded,
    UnexpectedToolUse,
)
from task1_sdk_setup import run as run_sdk_setup
from task2_tool_use import run as run_tool_use
from task3_stop_reasons import run as run_stop_reasons
from task4_long_context import run as run_long_context
from task5_cross_vendor import OpenAIClient, PROMPTS, run as run_cross_vendor


def response(text="Done.", stop_reason="end_turn", usage=None, content=None):
    blocks = content if content is not None else [NS(type="text", text=text)]
    return NS(
        content=blocks,
        stop_reason=stop_reason,
        usage=usage or NS(input_tokens=10, output_tokens=3),
    )


class FakeMessages:
    def __init__(self, responses=(), token_counts=()):
        self.responses = list(responses)
        self.token_counts = list(token_counts)
        self.calls = []
        self.count_calls = []

    def create(self, **kwargs):
        self.calls.append(deepcopy(kwargs))
        if not self.responses:
            raise AssertionError("Unexpected model call")
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def count_tokens(self, **kwargs):
        self.count_calls.append(kwargs)
        if not self.token_counts:
            raise AssertionError("Unexpected token-count call")
        return NS(input_tokens=self.token_counts.pop(0))


def claude(responses=(), token_counts=(), **kwargs):
    return ClaudeClient(
        client=NS(messages=FakeMessages(responses, token_counts)),
        sleep=lambda _: None,
        **kwargs,
    )


def test_task1_success_uses_top_level_system_and_failure_quarantines(tmp_path):
    fake = claude([response("Hello.")], trace_dir=tmp_path)
    assert run_sdk_setup("Say hello", fake) == "Hello."
    call = fake.client.messages.calls[0]
    assert call["system"]
    assert all(message["role"] != "system" for message in call["messages"])

    with pytest.raises(OutputValidationError, match="quarantined"):
        run_sdk_setup("Say hello", claude([response(text="  ")], trace_dir=tmp_path))


def test_task2_returns_tool_result_in_next_turn_and_rejects_unknown_tool(tmp_path):
    request = NS(
        type="tool_use",
        id="tool-123",
        name="word_count",
        input={"text": "one two three"},
    )
    fake = claude(
        [response(stop_reason="tool_use", content=[request]), response("3 words.")],
        trace_dir=tmp_path,
    )
    assert run_tool_use("Count: one two three", client=fake) == "3 words."
    next_messages = fake.client.messages.calls[1]["messages"]
    assert next_messages[-1]["content"] == [
        {"type": "tool_result", "tool_use_id": "tool-123", "content": "3"}
    ]

    unknown = NS(type="tool_use", id="x", name="shell", input={})
    with pytest.raises(OutputValidationError, match="Unknown"):
        run_tool_use(
            "Use a tool",
            client=claude(
                [response(stop_reason="tool_use", content=[unknown])],
                trace_dir=tmp_path,
            ),
        )


def test_task2_enforces_hop_cap(tmp_path):
    repeated = response(stop_reason="tool_use", content=[
        NS(type="tool_use", id="id", name="word_count", input={"text": "a"})
    ])
    fake = claude([repeated, repeated], trace_dir=tmp_path)
    with pytest.raises(StepLimitExceeded, match="Step limit"):
        run_tool_use("Loop", max_hops=2, client=fake)


def test_task3_handles_each_required_stop_reason(tmp_path):
    assert run_stop_reasons("Answer", claude([response("Complete")], trace_dir=tmp_path)) == "Complete"
    with pytest.raises(MaxTokensReached):
        run_stop_reasons(
            "Answer",
            claude([response(stop_reason="max_tokens")], trace_dir=tmp_path),
        )
    with pytest.raises(UnexpectedToolUse):
        run_stop_reasons(
            "Answer",
            claude([response(stop_reason="tool_use")], trace_dir=tmp_path),
        )


def test_task4_reports_measured_tokens_latency_and_cost(tmp_path):
    usage = NS(input_tokens=105, output_tokens=20)
    fake = claude(
        [response("Three findings.", usage=usage)],
        token_counts=[100, 105],
        token_budget=110_000,
        trace_dir=tmp_path,
    )
    result = run_long_context(fake, target_tokens=100)
    assert result["document_tokens"] == 100
    assert result["input_tokens"] == 105
    assert result["output_tokens"] == 20
    assert result["estimated_cost_usd"] > 0
    assert result["answer"] == "Three findings."


def test_task4_rejects_full_task_over_budget(tmp_path):
    fake = claude(
        [response("Should not be called")],
        token_counts=[100_000, 110_001],
        token_budget=110_000,
        trace_dir=tmp_path,
    )
    with pytest.raises(TokenBudgetExceeded):
        run_long_context(fake)
    assert fake.client.messages.calls == []


class FakeOpenAICompletions:
    def __init__(self, content="OpenAI answer"):
        self.content = content
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return NS(
            choices=[NS(message=NS(content=self.content))],
            usage=NS(prompt_tokens=12, completion_tokens=4),
        )


def test_task5_compares_same_ten_prompts_and_writes_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    claude_client = claude(
        [response(f"Claude answer {index}") for index in range(10)],
        trace_dir=tmp_path / "traces",
    )
    completions = FakeOpenAICompletions()
    openai_client = OpenAIClient(
        client=NS(chat=NS(completions=completions)),
        trace_dir=tmp_path / "traces",
        sleep=lambda _: None,
    )
    results, table = run_cross_vendor(claude_client, openai_client)
    assert len(results) == len(PROMPTS) == len(completions.calls) == 10
    assert "| Claude response | OpenAI response |" in table
    assert (tmp_path / "evidence/cross_vendor_results.json").is_file()
    assert json.loads((tmp_path / "evidence/cross_vendor_results.json").read_text())["results"]


def test_task5_rejects_non_ten_prompt_run(tmp_path):
    with pytest.raises(ValueError, match="exactly 10"):
        run_cross_vendor(
            claude([], trace_dir=tmp_path),
            OpenAIClient(client=NS(), trace_dir=tmp_path),
            prompts=["Only one"],
        )


def test_shared_guardrails_retry_timeout_and_budget_trace(tmp_path):
    messages = FakeMessages([TimeoutError("slow"), response("Recovered")])
    client = ClaudeClient(
        client=NS(messages=messages),
        trace_dir=tmp_path,
        sleep=lambda _: None,
    )
    result = client.create("guardrail_test", [{"role": "user", "content": "Hi"}])
    assert result.stop_reason == "end_turn"
    events = [
        json.loads(line)["event"]
        for line in (tmp_path / "guardrail_test.jsonl").read_text().splitlines()
    ]
    assert "timeout" in events
    assert "retry" in events

    limited = ClaudeClient(
        client=NS(messages=FakeMessages()),
        token_budget=1,
        trace_dir=tmp_path,
    )
    with pytest.raises(TokenBudgetExceeded):
        limited.create("guardrail_test", [{"role": "user", "content": "too long"}])
    events = [
        json.loads(line)["event"]
        for line in (tmp_path / "guardrail_test.jsonl").read_text().splitlines()
    ]
    assert "budget_rejected" in events
