from __future__ import annotations

import json

import anthropic
import httpx
import pytest

from claude_common import (
    ClaudeClient,
    ContextWindowExceeded,
    TokenBudgetExceeded,
)
from task4_long_context import SUPPORTED_TARGETS, build_document, run
from tests.fakes import FakeClaudeSDK, FakeMessages, response


def fake_client(token_counts, responses=(), *, token_budget=110_000, trace_dir=None):
    return ClaudeClient(
        client=FakeClaudeSDK(FakeMessages(responses, token_counts)),
        token_budget=token_budget,
        trace_dir=trace_dir or "traces",
        sleep=lambda _: None,
    )


@pytest.mark.parametrize("target_tokens", SUPPORTED_TARGETS)
def test_supported_sizes_and_document_measurement_range(tmp_path, target_tokens):
    agent = fake_client([target_tokens], trace_dir=tmp_path)
    document, measured, count_latency, count_calls = build_document(agent, target_tokens)
    assert document.startswith("Record 1:")
    assert measured == target_tokens
    assert count_latency >= 0
    assert count_calls == 1


def test_long_context_reports_measured_usage_and_estimated_cost(tmp_path):
    agent = fake_client(
        [10_000, 10_025],
        [
            response(
                "Three findings.",
                usage=type(
                    "Usage",
                    (),
                    {
                        "input_tokens": 10_025,
                        "output_tokens": 20,
                    },
                )(),
            )
        ],
        trace_dir=tmp_path,
    )
    result = run(agent, target_tokens=10_000, report_dir=tmp_path / "reports")
    assert result["execution_mode"] == "mocked_test"
    assert result["document_tokens"] == 10_000
    assert result["input_tokens"] == 10_025
    assert result["output_tokens"] == 20
    assert result["token_count_latency_ms"] >= 0
    assert result["inference_latency_ms"] >= 0
    assert result["end_to_end_latency_ms"] >= result["inference_latency_ms"]
    assert result["cost_is_estimate"] is True
    assert result["estimated_cost_usd"] == 0.02025
    json_report = tmp_path / "reports" / "claude_long_context_10000.json"
    markdown_report = tmp_path / "reports" / "claude_long_context_10000.md"
    assert json.loads(json_report.read_text())["execution_mode"] == "mocked_test"
    assert "not confirmed provider billing" in markdown_report.read_text().lower()


def test_full_prompt_budget_refusal_and_invalid_target(tmp_path):
    agent = fake_client([10_000, 10_501], token_budget=10_500, trace_dir=tmp_path)
    with pytest.raises(TokenBudgetExceeded):
        run(
            agent,
            target_tokens=10_000,
            token_budget=10_500,
            report_dir=tmp_path / "reports",
        )
    with pytest.raises(ValueError, match="target_tokens"):
        build_document(agent, 5_000)
    with pytest.raises(ValueError, match="token_budget cannot exceed"):
        run(agent, target_tokens=10_000, token_budget=110_001, report_dir=None)
    with pytest.raises(TokenBudgetExceeded, match="exceeds token budget"):
        run(agent, target_tokens=10_000, token_budget=9_999, report_dir=None)


def test_context_window_error_during_completion_is_classified(tmp_path):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.BadRequestError(
        "Request exceeds context window",
        response=httpx.Response(400, request=request),
        body={"error": {"message": "context window exceeded"}},
    )
    agent = fake_client([10_000, 10_020], [error], trace_dir=tmp_path)
    with pytest.raises(ContextWindowExceeded):
        run(agent, target_tokens=10_000, report_dir=None)


def test_context_window_errors_are_classified(tmp_path):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages/count_tokens")
    error = anthropic.BadRequestError(
        "Request exceeds context window",
        response=httpx.Response(400, request=request),
        body={"error": {"message": "context window exceeded"}},
    )
    agent = fake_client([error], trace_dir=tmp_path)
    with pytest.raises(ContextWindowExceeded):
        build_document(agent, 10_000)
