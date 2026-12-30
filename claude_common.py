"""Shared Claude API safeguards, retries, and structured tracing."""

from __future__ import annotations

import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anthropic
from dotenv import load_dotenv

MODEL = "claude-sonnet-4-20250514"
SYSTEM_PROMPT = "You are a precise, concise assistant. Follow the user's instructions."
MAX_RETRIES = 2
DEFAULT_TIMEOUT = 30.0
DEFAULT_TOKEN_BUDGET = 12_000

load_dotenv()


class AssessmentError(Exception):
    """Base exception for expected assessment failures."""


class TokenBudgetExceeded(AssessmentError):
    pass


class OutputValidationError(AssessmentError):
    pass


class MaxTokensReached(AssessmentError):
    pass


class UnexpectedToolUse(AssessmentError):
    pass


class StepLimitExceeded(AssessmentError):
    pass


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Conservative local estimate used before regular model requests."""
    serialized = json.dumps(messages, ensure_ascii=False, default=str)
    return math.ceil(len(serialized) / 3)


def validated_text(response: Any) -> str:
    text = "".join(
        block.text
        for block in getattr(response, "content", [])
        if getattr(block, "type", None) == "text"
        and isinstance(getattr(block, "text", None), str)
    ).strip()
    if not text:
        raise OutputValidationError("Model returned no validated text; output quarantined.")
    return text


class ClaudeClient:
    def __init__(
        self,
        client: Any | None = None,
        *,
        model: str = MODEL,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = MAX_RETRIES,
        token_budget: int = DEFAULT_TOKEN_BUDGET,
        trace_dir: str | Path = "traces",
        sleep: Any = time.sleep,
    ) -> None:
        if client is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise AssessmentError(
                    "ANTHROPIC_API_KEY is missing. Add it to the project .env file."
                )
            client = anthropic.Anthropic(
                api_key=api_key, timeout=timeout, max_retries=0
            )
        self.client = client
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.token_budget = token_budget
        self.trace_dir = Path(trace_dir)
        self.sleep = sleep

    def _trace(self, task: str, event: str, **fields: Any) -> None:
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": "anthropic",
            "model": self.model,
            "task": task,
            "event": event,
            **fields,
        }
        with (self.trace_dir / f"{task}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def check_budget(
        self,
        task: str,
        messages: list[dict[str, Any]],
        measured_tokens: int | None = None,
    ) -> int:
        token_count = (
            measured_tokens if measured_tokens is not None else estimate_tokens(messages)
        )
        if token_count > self.token_budget:
            self._trace(
                task,
                "budget_rejected",
                estimated_input_tokens=token_count,
                token_budget=self.token_budget,
            )
            raise TokenBudgetExceeded(
                f"Input estimate {token_count} exceeds token budget {self.token_budget}."
            )
        return token_count

    @staticmethod
    def _is_timeout(error: Exception) -> bool:
        return isinstance(error, (TimeoutError, anthropic.APITimeoutError))

    @staticmethod
    def _is_transient(error: Exception) -> bool:
        transient_names = {
            "APITimeoutError",
            "APIConnectionError",
            "RateLimitError",
            "InternalServerError",
        }
        return isinstance(error, (TimeoutError,)) or type(error).__name__ in transient_names

    def _request(self, task: str, operation: Any, **kwargs: Any) -> Any:
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                response = operation(**kwargs)
            except Exception as error:
                elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
                if self._is_timeout(error):
                    self._trace(task, "timeout", attempt=attempt + 1, latency_ms=elapsed_ms)
                transient = self._is_transient(error)
                if transient and attempt < self.max_retries:
                    delay = min(2**attempt, 8)
                    self._trace(
                        task,
                        "retry",
                        attempt=attempt + 1,
                        delay_seconds=delay,
                        error_type=type(error).__name__,
                    )
                    self.sleep(delay)
                    continue
                self._trace(
                    task,
                    "error",
                    attempt=attempt + 1,
                    latency_ms=elapsed_ms,
                    error_type=type(error).__name__,
                )
                raise
            self._trace(
                task,
                "response",
                attempt=attempt + 1,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                stop_reason=getattr(response, "stop_reason", None),
                usage={
                    "input_tokens": getattr(getattr(response, "usage", None), "input_tokens", None),
                    "output_tokens": getattr(getattr(response, "usage", None), "output_tokens", None),
                },
            )
            return response
        raise RuntimeError("Request retry loop exited unexpectedly.")

    def create(
        self,
        task: str,
        messages: list[dict[str, Any]],
        *,
        system: str = SYSTEM_PROMPT,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
        measured_tokens: int | None = None,
    ) -> Any:
        self.check_budget(task, messages, measured_tokens)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
        }
        if tools is not None:
            kwargs["tools"] = tools
        return self._request(task, self.client.messages.create, **kwargs)

    def count_tokens(self, task: str, messages: list[dict[str, Any]]) -> int:
        counter = getattr(self.client.messages, "count_tokens", None)
        if counter is None:
            raise AssessmentError("Installed Anthropic SDK does not support count_tokens.")
        response = self._request(
            task,
            counter,
            model=self.model,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        count = getattr(response, "input_tokens", None)
        if not isinstance(count, int) or count < 0:
            raise OutputValidationError("Token-count response was invalid; result quarantined.")
        self._trace(task, "token_count", input_tokens=count)
        return count


def response_for_stop_reason(response: Any) -> str:
    """Explicitly accept end_turn and reject incomplete/unhandled stop reasons."""
    reason = getattr(response, "stop_reason", None)
    if reason == "end_turn":
        return validated_text(response)
    if reason == "max_tokens":
        raise MaxTokensReached("Model reached max_tokens; incomplete output quarantined.")
    if reason == "tool_use":
        raise UnexpectedToolUse("Model requested a tool, but this task has no tool handler.")
    raise OutputValidationError(f"Unrecognized stop reason {reason!r}; output quarantined.")
