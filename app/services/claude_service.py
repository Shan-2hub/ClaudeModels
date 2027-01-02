"""Claude task service adapters."""

from __future__ import annotations

from pathlib import Path

from claude_common import ClaudeClient
from task1_sdk_setup import run as run_sdk_setup
from task2_tool_use import run as run_tool_use
from task3_stop_reasons import run as run_stop_reasons
from task4_long_context import run as run_long_context


def _client(timeout: float | None, token_budget: int = 12_000) -> ClaudeClient:
    return ClaudeClient(timeout=timeout or 30.0, token_budget=token_budget)


def sdk_setup(prompt: str, timeout: float | None, correlation_id: str) -> str:
    return run_sdk_setup(
        prompt,
        _client(timeout),
        timeout=timeout,
        correlation_id=correlation_id,
    )


def tool_use(prompt: str, timeout: float | None, correlation_id: str) -> str:
    return run_tool_use(
        prompt,
        client=_client(timeout),
        timeout=timeout,
        correlation_id=correlation_id,
    )


def stop_reasons(prompt: str, timeout: float | None, correlation_id: str) -> str:
    return run_stop_reasons(
        prompt,
        _client(timeout),
        timeout=timeout,
        correlation_id=correlation_id,
    )


def long_context(
    target_tokens: int,
    token_budget: int,
    timeout: float | None,
    correlation_id: str,
) -> dict:
    report_dir = Path("evidence") / "benchmark_reports" / correlation_id
    return run_long_context(
        _client(timeout, token_budget),
        target_tokens=target_tokens,
        token_budget=token_budget,
        timeout=timeout,
        report_dir=report_dir,
        correlation_id=correlation_id,
    )
