from __future__ import annotations

import json

import anthropic
import httpx
import pytest

from claude_common import (
    ClaudeClient,
    ConfigurationError,
    MaxTokensReached,
    OutputValidationError,
    TokenBudgetExceeded,
    UnexpectedToolUse,
    estimate_tokens,
)
from task1_sdk_setup import run as run_sdk_setup
from task3_stop_reasons import run as run_stop_reasons
from tests.fakes import FakeClaudeSDK, FakeMessages, response


def make_client(responses=(), *, token_counts=(), **kwargs):
    return ClaudeClient(
        client=FakeClaudeSDK(FakeMessages(responses, token_counts)),
        sleep=lambda _: None,
        **kwargs,
    )


def test_sdk_setup_passes_system_at_top_level_and_returns_valid_output(tmp_path):
    client = make_client([response("Hello.")], trace_dir=tmp_path)
    assert run_sdk_setup("Say hello", client, correlation_id="test-correlation") == "Hello."
    call = client.client.messages.calls[0]
    assert isinstance(call["system"], str)
    assert all(message["role"] != "system" for message in call["messages"])
    assert call["extra_headers"]["X-Correlation-ID"] == "test-correlation"


def test_request_timeout_is_applied_per_request_and_trace_has_ids(tmp_path):
    client = make_client([response("ok")], trace_dir=tmp_path)
    client.create(
        "sdk_test",
        [{"role": "user", "content": "secret prompt value"}],
        timeout=3.5,
        correlation_id="correlation-1",
    )
    assert client.client.timeouts == [3.5]
    records = [json.loads(line) for line in (tmp_path / "sdk_test.jsonl").read_text().splitlines()]
    assert records[0]["request_id"]
    assert records[0]["correlation_id"] == "correlation-1"
    assert records[-1]["input_tokens"] == 10
    assert "secret prompt value" not in (tmp_path / "sdk_test.jsonl").read_text()


def test_prompt_and_output_text_are_not_written_to_traces(tmp_path):
    client = make_client([response("sensitive generated output")], trace_dir=tmp_path)
    client.create(
        "redaction_test",
        [{"role": "user", "content": "sensitive prompt material"}],
    )
    content = (tmp_path / "redaction_test.jsonl").read_text()
    assert "sensitive prompt material" not in content
    assert "sensitive generated output" not in content


def test_authentication_failure_is_permanent_and_missing_key_is_explicit(tmp_path, monkeypatch):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.AuthenticationError(
        "Unauthorized", response=httpx.Response(401, request=request), body=None
    )
    client = make_client([error], max_retries=3, trace_dir=tmp_path)
    with pytest.raises(anthropic.AuthenticationError):
        client.create("auth_test", [{"role": "user", "content": "hello"}])
    assert len(client.client.messages.calls) == 1

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="ANTHROPIC_API_KEY"):
        ClaudeClient()


def test_timeout_and_rate_limit_retry_with_capped_attempts(tmp_path):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    rate_limit = anthropic.RateLimitError(
        "Rate limited", response=httpx.Response(429, request=request), body=None
    )
    delays = []
    messages = FakeMessages([TimeoutError("slow"), rate_limit, response("recovered")])
    client = ClaudeClient(
        client=FakeClaudeSDK(messages),
        max_retries=2,
        trace_dir=tmp_path,
        sleep=delays.append,
    )
    result = client.create("retry_test", [{"role": "user", "content": "hi"}])
    assert result.stop_reason == "end_turn"
    assert delays == [1, 2]
    records = [
        json.loads(line) for line in (tmp_path / "retry_test.jsonl").read_text().splitlines()
    ]
    assert [item["event"] for item in records].count("retry") == 2
    assert any(item["event"] == "timeout" for item in records)
    assert records[-1]["retry_count"] == 2


def test_retry_exhaustion_is_reported_and_token_budget_rejects(tmp_path):
    client = make_client(
        [TimeoutError("slow"), TimeoutError("slow"), TimeoutError("slow")],
        max_retries=2,
        trace_dir=tmp_path,
    )
    with pytest.raises(TimeoutError):
        client.create("exhausted", [{"role": "user", "content": "hello"}])
    assert len(client.client.messages.calls) == 3

    limited = make_client(token_budget=1, trace_dir=tmp_path)
    with pytest.raises(TokenBudgetExceeded):
        limited.create("budget", [{"role": "user", "content": "too long"}])
    assert not limited.client.messages.calls


@pytest.mark.parametrize(
    ("stop_reason", "error"),
    [
        ("max_tokens", MaxTokensReached),
        ("tool_use", UnexpectedToolUse),
        ("made_up", OutputValidationError),
        (None, OutputValidationError),
    ],
)
def test_stop_reasons_quarantine_non_end_turn_responses(tmp_path, stop_reason, error):
    with pytest.raises(error):
        run_stop_reasons(
            "Answer",
            make_client([response(stop_reason=stop_reason)], trace_dir=tmp_path),
        )


def test_malformed_response_and_invalid_token_count_are_quarantined(tmp_path):
    with pytest.raises(OutputValidationError, match="Malformed"):
        run_sdk_setup(
            "Answer",
            make_client(
                [type("R", (), {"stop_reason": "end_turn", "content": None})()],
                trace_dir=tmp_path,
            ),
        )
    invalid_counter = FakeMessages(token_counts=["not-an-integer"])
    client = ClaudeClient(client=FakeClaudeSDK(invalid_counter), trace_dir=tmp_path)
    with pytest.raises(OutputValidationError, match="Token-count"):
        client.count_tokens("bad_count", [{"role": "user", "content": "a"}])


def test_secret_scan_command_runs_on_repository():
    import subprocess

    result = subprocess.run(
        ["python", "scripts/check_secrets.py"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Secret scan passed" in result.stdout


def test_stop_reason_success_and_input_validation(tmp_path):
    assert (
        run_stop_reasons("Answer", make_client([response("Complete")], trace_dir=tmp_path))
        == "Complete"
    )
    with pytest.raises(ValueError):
        run_sdk_setup("", make_client())
    with pytest.raises(ValueError):
        run_stop_reasons(None, make_client())
    assert estimate_tokens([{"role": "user", "content": "Hi"}]) > 0


def test_shared_client_constructor_validates_limits(tmp_path):
    for options in (
        {"timeout": 0},
        {"max_retries": 9},
        {"token_budget": 0},
    ):
        with pytest.raises(ValueError):
            make_client(trace_dir=tmp_path, **options)
