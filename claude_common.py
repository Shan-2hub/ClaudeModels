"""Shared Claude API safeguards, retries, and redacted structured tracing."""

from __future__ import annotations

import contextvars
import json
import math
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import anthropic
from dotenv import load_dotenv

MODEL = "claude-sonnet-5-6"
SYSTEM_PROMPT = "You are a precise, concise assistant. Follow the user's instructions."
MAX_RETRIES = 2
MAX_RETRY_DELAY_SECONDS = 8
DEFAULT_TIMEOUT = 30.0
DEFAULT_TOKEN_BUDGET = 12_000

load_dotenv()

CORRELATION_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "correlation_id", default=None
)


class AssessmentError(Exception):
    """Base exception for expected assessment failures."""


class ConfigurationError(AssessmentError):
    pass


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


class ContextWindowExceeded(AssessmentError):
    pass


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """Return a rough local estimate; use count_tokens for measured size."""
    serialized = json.dumps(messages, ensure_ascii=False, default=str)
    return math.ceil(len(serialized) / 3)


def _valid_text_content(response: Any) -> str:
    content = getattr(response, "content", None)
    if not isinstance(content, (list, tuple)):
        raise OutputValidationError("Malformed model content; output quarantined.")
    text_parts = []
    for block in content:
        if getattr(block, "type", None) == "text":
            text = getattr(block, "text", None)
            if not isinstance(text, str):
                raise OutputValidationError("Malformed text block; output quarantined.")
            text_parts.append(text)
    text = "".join(text_parts).strip()
    if not text:
        raise OutputValidationError("Model returned no validated text; output quarantined.")
    return text


def validated_text(response: Any) -> str:
    return _valid_text_content(response)


def response_for_stop_reason(response: Any, on_outcome: Callable[[str], None] | None = None) -> str:
    """Accept complete end_turn text and quarantine all incomplete responses."""
    reason = getattr(response, "stop_reason", None)
    if reason == "end_turn":
        try:
            text = _valid_text_content(response)
        except OutputValidationError:
            if on_outcome:
                on_outcome("output_quarantined")
            raise
        if on_outcome:
            on_outcome("output_validated")
        return text
    if on_outcome:
        on_outcome("output_quarantined")
    if reason == "max_tokens":
        raise MaxTokensReached("Model reached max_tokens; incomplete output quarantined.")
    if reason == "tool_use":
        raise UnexpectedToolUse("Model requested a tool, but this task has no tool handler.")
    raise OutputValidationError(f"Unrecognized stop reason {reason!r}; output quarantined.")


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
        execution_mode: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number.")
        if not isinstance(max_retries, int) or not 0 <= max_retries <= 8:
            raise ValueError("max_retries must be between 0 and 8.")
        if not isinstance(token_budget, int) or token_budget < 1:
            raise ValueError("token_budget must be a positive integer.")
        is_live_client = client is None
        if client is None:
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise ConfigurationError(
                    "ANTHROPIC_API_KEY is missing. Add it to the project .env file."
                )
            client = anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=0)
        self.client = client
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.token_budget = token_budget
        self.trace_dir = Path(trace_dir)
        self.execution_mode = execution_mode or ("live_api" if is_live_client else "mocked_test")
        self.sleep = sleep

    def _trace(
        self,
        task: str,
        event: str,
        *,
        request_id: str | None = None,
        correlation_id: str | None = None,
        **fields: Any,
    ) -> None:
        safe_task = re.sub(r"[^a-zA-Z0-9_.-]", "_", task)[:80] or "unknown"
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "execution_mode": self.execution_mode,
            "provider": "anthropic",
            "model": self.model,
            "task": safe_task,
            "event": event,
            "request_id": request_id,
            "correlation_id": correlation_id or CORRELATION_ID.get(),
            **fields,
        }
        with (self.trace_dir / f"{safe_task}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def check_budget(
        self,
        task: str,
        messages: list[dict[str, Any]],
        measured_tokens: int | None = None,
        *,
        correlation_id: str | None = None,
    ) -> int:
        token_count = measured_tokens if measured_tokens is not None else estimate_tokens(messages)
        if not isinstance(token_count, int) or token_count < 0:
            raise OutputValidationError("Input token count was invalid; request rejected.")
        if token_count > self.token_budget:
            self._trace(
                task,
                "budget_rejected",
                correlation_id=correlation_id,
                input_tokens=token_count,
                token_budget=self.token_budget,
                outcome="rejected",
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
        return isinstance(
            error,
            (
                TimeoutError,
                anthropic.APITimeoutError,
                anthropic.APIConnectionError,
                anthropic.RateLimitError,
                anthropic.InternalServerError,
            ),
        )

    def _request(
        self,
        task: str,
        operation: Callable[..., Any],
        *,
        timeout: float | None = None,
        correlation_id: str | None = None,
        telemetry: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        request_timeout = self.timeout if timeout is None else timeout
        if not math.isfinite(request_timeout) or request_timeout <= 0:
            raise ValueError("timeout must be a finite positive number.")
        request_id = str(uuid.uuid4())
        correlated_id = correlation_id or CORRELATION_ID.get() or str(uuid.uuid4())
        if telemetry is not None:
            telemetry.update({"request_id": request_id, "correlation_id": correlated_id})
        self._trace(
            task,
            "request_started",
            request_id=request_id,
            correlation_id=correlated_id,
            timeout_seconds=request_timeout,
            outcome="started",
        )
        retry_count = 0
        overall_started = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                extra_headers = dict(kwargs.pop("extra_headers", {}))
                extra_headers.update(
                    {
                        "X-Correlation-ID": correlated_id,
                        "X-Client-Request-ID": request_id,
                    }
                )
                request_operation = operation
                with_options = getattr(self.client, "with_options", None)
                if callable(with_options):
                    configured = with_options(timeout=request_timeout)
                    request_operation = getattr(configured.messages, operation.__name__)
                response = request_operation(extra_headers=extra_headers, **kwargs)
            except Exception as error:
                elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
                if self._is_timeout(error):
                    self._trace(
                        task,
                        "timeout",
                        request_id=request_id,
                        correlation_id=correlated_id,
                        attempt=attempt + 1,
                        latency_ms=elapsed_ms,
                        outcome="timeout",
                    )
                if self._is_transient(error) and attempt < self.max_retries:
                    delay = min(2**attempt, MAX_RETRY_DELAY_SECONDS)
                    retry_count += 1
                    self._trace(
                        task,
                        "retry",
                        request_id=request_id,
                        correlation_id=correlated_id,
                        attempt=attempt + 1,
                        retry_count=retry_count,
                        delay_seconds=delay,
                        error_type=type(error).__name__,
                        outcome="retrying",
                    )
                    self.sleep(delay)
                    continue
                self._trace(
                    task,
                    "request_finished",
                    request_id=request_id,
                    correlation_id=correlated_id,
                    attempt=attempt + 1,
                    retry_count=retry_count,
                    latency_ms=round((time.perf_counter() - overall_started) * 1000, 2),
                    attempt_latency_ms=elapsed_ms,
                    error_type=type(error).__name__,
                    status_code=getattr(error, "status_code", None),
                    outcome="failed",
                )
                if telemetry is not None:
                    telemetry.update(
                        {
                            "retry_count": retry_count,
                            "latency_ms": round((time.perf_counter() - overall_started) * 1000, 2),
                            "attempt_latency_ms": round((time.perf_counter() - started) * 1000, 2),
                            "outcome": "failed",
                        }
                    )
                raise
            usage = getattr(response, "usage", None)
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            total_elapsed_ms = round((time.perf_counter() - overall_started) * 1000, 2)
            self._trace(
                task,
                "response_received",
                request_id=request_id,
                correlation_id=correlated_id,
                provider_request_id=getattr(response, "_request_id", None),
                attempt=attempt + 1,
                retry_count=retry_count,
                latency_ms=elapsed_ms,
                total_latency_ms=total_elapsed_ms,
                stop_reason=getattr(response, "stop_reason", None),
                input_tokens=getattr(usage, "input_tokens", None),
                output_tokens=getattr(usage, "output_tokens", None),
                outcome="received",
            )
            if telemetry is not None:
                telemetry.update(
                    {
                        "retry_count": retry_count,
                        "latency_ms": total_elapsed_ms,
                        "attempt_latency_ms": elapsed_ms,
                        "stop_reason": getattr(response, "stop_reason", None),
                        "outcome": "received",
                    }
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
        timeout: float | None = None,
        correlation_id: str | None = None,
        telemetry: dict[str, Any] | None = None,
    ) -> Any:
        budget_messages = [{"role": "system", "content": system}, *messages]
        self.check_budget(
            task,
            budget_messages,
            measured_tokens,
            correlation_id=correlation_id,
        )
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": messages,
        }
        if tools is not None:
            kwargs["tools"] = tools
        return self._request(
            task,
            self.client.messages.create,
            timeout=timeout,
            correlation_id=correlation_id,
            telemetry=telemetry,
            **kwargs,
        )

    def count_tokens(
        self,
        task: str,
        messages: list[dict[str, Any]],
        *,
        system: str = SYSTEM_PROMPT,
        timeout: float | None = None,
        correlation_id: str | None = None,
        telemetry: dict[str, Any] | None = None,
    ) -> int:
        counter = getattr(self.client.messages, "count_tokens", None)
        if counter is None:
            raise AssessmentError("Installed Anthropic SDK does not support count_tokens.")
        response = self._request(
            task,
            counter,
            timeout=timeout,
            correlation_id=correlation_id,
            telemetry=telemetry,
            model=self.model,
            system=system,
            messages=messages,
        )
        count = getattr(response, "input_tokens", None)
        if not isinstance(count, int) or count < 0:
            self._trace(
                task,
                "output_quarantined",
                correlation_id=correlation_id,
                reason="invalid_token_count",
                outcome="quarantined",
            )
            raise OutputValidationError("Token-count response was invalid; result quarantined.")
        self._trace(
            task,
            "token_count",
            correlation_id=correlation_id,
            input_tokens=count,
            outcome="measured",
        )
        if telemetry is not None:
            telemetry.update({"input_tokens": count, "outcome": "measured"})
        return count

    def text_response(
        self,
        task: str,
        response: Any,
        *,
        correlation_id: str | None = None,
        request_id: str | None = None,
    ) -> str:
        return response_for_stop_reason(
            response,
            on_outcome=lambda event: self._trace(
                task,
                event,
                request_id=request_id,
                correlation_id=correlation_id,
                stop_reason=getattr(response, "stop_reason", None),
                outcome=event,
            ),
        )
