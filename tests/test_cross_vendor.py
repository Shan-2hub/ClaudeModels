from __future__ import annotations

import json

import anthropic
import httpx
import openai
import pytest

from claude_common import AssessmentError, ClaudeClient, ConfigurationError
from task5_cross_vendor import (
    PROMPTS,
    OpenAIClient,
    evaluate_response,
    run,
)
from tests.fakes import (
    FakeClaudeSDK,
    FakeMessages,
    FakeOpenAICompletions,
    FakeOpenAISDK,
    openai_response,
    response,
)


def test_shared_heuristic_checks_and_json_schema_quality():
    valid = evaluate_response(7, '{"status":"ok","count":3}', complete=True)
    assert valid["structured_output_valid"] is True
    assert valid["instruction_following"] == {"passed": True, "method": "heuristic"}
    assert evaluate_response(7, '{"wrong":true}', complete=True)["structured_output_valid"] is False
    assert (
        evaluate_response(6, "a " * 30, complete=True)["instruction_following"]["passed"] is False
    )
    assert (
        evaluate_response(4, "The meeting was moved to a later time.", complete=True)[
            "instruction_following"
        ]["passed"]
        is False
    )
    assert evaluate_response(1, "Leaves are green.", complete=False)["response_complete"] is False


def make_clients(tmp_path, claude_responses=None, openai_contents=None):
    claude_sdk = FakeClaudeSDK(FakeMessages(claude_responses or []))
    openai_fake = FakeOpenAICompletions(openai_contents)
    claude = ClaudeClient(client=claude_sdk, trace_dir=tmp_path, sleep=lambda _: None)
    openai_client = OpenAIClient(
        client=type(
            "OpenAIRoot",
            (),
            {"chat": type("Chat", (), {"completions": openai_fake})()},
        )(),
        trace_dir=tmp_path,
        sleep=lambda _: None,
    )
    return claude, openai_client, claude_sdk, openai_fake


def valid_claude_responses():
    return [response(f"Answer {index}") for index in range(10)]


def valid_openai_responses():
    return [openai_response(f"Answer {index}") for index in range(10)]


def test_same_ten_prompts_reports_and_summary_csv(tmp_path):
    claude, openai_client, _, openai_fake = make_clients(
        tmp_path, valid_claude_responses(), valid_openai_responses()
    )
    rows, markdown = run(claude, openai_client, output_dir=tmp_path / "evidence")
    assert len(rows) == 10
    assert len(openai_fake.calls) == 10
    assert [row["prompt"] for row in rows] == PROMPTS
    assert all(row["claude"]["api_status"] == "success" for row in rows)
    assert all(row["openai"]["api_status"] == "success" for row in rows)
    assert "heuristic" in markdown.lower()
    report = json.loads((tmp_path / "evidence" / "cross_vendor_results.json").read_text())
    assert report["execution_mode"] == "mocked_test"
    assert "word_count_difference" not in report["results"][0]["claude"]
    assert (tmp_path / "evidence" / "cross_vendor_summary.csv").is_file()


def test_cross_vendor_records_provider_failures_without_fabricating_success(
    tmp_path,
):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    auth_error = anthropic.AuthenticationError(
        "Unauthorized", response=httpx.Response(401, request=request), body=None
    )
    claude, openai_client, _, _ = make_clients(
        tmp_path,
        [auth_error] + valid_claude_responses()[1:],
        valid_openai_responses(),
    )
    rows, _ = run(claude, openai_client, output_dir=tmp_path / "evidence")
    assert rows[0]["claude"]["api_status"] == "failure"
    assert rows[0]["claude"]["error_type"] == "AuthenticationError"
    assert rows[0]["claude"]["response"] is None
    summary = json.loads((tmp_path / "evidence" / "cross_vendor_results.json").read_text())[
        "summary"
    ]
    assert summary["models"]["claude"]["failures"] == 1


def test_openai_retry_timeout_exhaustion_and_incomplete_output(tmp_path):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    rate_error = openai.RateLimitError(
        "Rate limited", response=httpx.Response(429, request=request), body=None
    )
    fake = FakeOpenAICompletions([rate_error, openai_response()])
    root = type(
        "OpenAIRoot",
        (),
        {"chat": type("Chat", (), {"completions": fake})()},
    )()
    client = OpenAIClient(client=root, trace_dir=tmp_path, sleep=lambda _: None)
    result = client.complete("hello")
    assert result["retry_count"] == 1

    timeout = openai.APITimeoutError(
        httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    )
    timed = FakeOpenAICompletions([timeout, openai_response()])
    sdk = FakeOpenAISDK(timed)
    client = OpenAIClient(client=sdk, trace_dir=tmp_path, sleep=lambda _: None)
    result = client.complete("hello", timeout=2.25, correlation_id="openai-correlation")
    assert result["retry_count"] == 1
    assert sdk.timeouts == [2.25, 2.25]
    assert timed.calls[0]["extra_headers"]["X-Correlation-ID"] == "openai-correlation"

    exhausted = FakeOpenAICompletions([rate_error, rate_error])
    root.chat.completions = exhausted
    client = OpenAIClient(client=root, max_retries=1, trace_dir=tmp_path, sleep=lambda _: None)
    with pytest.raises(openai.RateLimitError):
        client.complete("hello")

    auth_error = openai.AuthenticationError(
        "Unauthorized",
        response=httpx.Response(
            401,
            request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
        ),
        body=None,
    )
    unauthorized = FakeOpenAICompletions([auth_error, openai_response()])
    root.chat.completions = unauthorized
    client = OpenAIClient(client=root, max_retries=3, trace_dir=tmp_path, sleep=lambda _: None)
    with pytest.raises(openai.AuthenticationError):
        client.complete("hello")
    assert len(unauthorized.calls) == 1

    incomplete = FakeOpenAICompletions([openai_response(finish_reason="length")])
    root.chat.completions = incomplete
    client = OpenAIClient(client=root, trace_dir=tmp_path)
    with pytest.raises(AssessmentError, match="incomplete"):
        client.complete("hello")


def test_openai_auth_missing_budget_and_invalid_output(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigurationError):
        OpenAIClient()
    client = OpenAIClient(
        client=type(
            "OpenAIRoot",
            (),
            {"chat": type("Chat", (), {"completions": FakeOpenAICompletions([])})()},
        )(),
        token_budget=1,
        trace_dir=tmp_path,
    )
    with pytest.raises(AssessmentError, match="token budget"):
        client.complete("too long")

    invalid = FakeOpenAICompletions([openai_response(text="")])
    client = OpenAIClient(
        client=type(
            "OpenAIRoot",
            (),
            {"chat": type("Chat", (), {"completions": invalid})()},
        )(),
        trace_dir=tmp_path,
    )
    with pytest.raises(AssessmentError, match="quarantined"):
        client.complete("hello")


def test_cross_vendor_input_validation(tmp_path):
    claude, openai_client, _, _ = make_clients(tmp_path)
    with pytest.raises(ValueError, match="10 non-empty"):
        run(claude, openai_client, prompts=["only one"], output_dir=tmp_path)
