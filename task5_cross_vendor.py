"""Evaluate the same ten prompts on Claude and OpenAI using shared heuristics."""

from __future__ import annotations

import csv
import json
import math
import os
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anthropic
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from claude_common import (
    DEFAULT_TIMEOUT,
    MAX_RETRIES,
    MAX_RETRY_DELAY_SECONDS,
    MODEL,
    SYSTEM_PROMPT,
    AssessmentError,
    ClaudeClient,
    ConfigurationError,
    OutputValidationError,
    TokenBudgetExceeded,
    estimate_tokens,
)

OPENAI_MODEL = "gpt-4.1-mini"
TOKEN_BUDGET = 12_000
load_dotenv()
PROMPTS = [
    "Explain why leaves usually appear green in one sentence.",
    "Give three practical ways to reduce household food waste.",
    "What is 17 multiplied by 24? Show the arithmetic briefly.",
    "Rewrite 'The meeting was moved to a later time' more concisely.",
    "Name two advantages and one risk of using a cache.",
    "Summarize photosynthesis in no more than 25 words.",
    "Return a JSON object with keys 'status' and 'count' set to 'ok' and 3.",
    "Give a two-step checklist for checking a bicycle tire.",
    "What information is needed to calculate the area of a rectangle?",
    "Write a neutral one-sentence reply acknowledging receipt of a request.",
]
DEFAULT_RATES = {
    MODEL: {"input": 2.00, "output": 10.00},
    OPENAI_MODEL: {"input": 0.40, "output": 1.60},
}


class OpenAIClient:
    def __init__(
        self,
        client: Any | None = None,
        *,
        model: str = OPENAI_MODEL,
        timeout: float = DEFAULT_TIMEOUT,
        max_retries: int = MAX_RETRIES,
        token_budget: int = TOKEN_BUDGET,
        trace_dir: str | Path = "traces",
        execution_mode: str | None = None,
        sleep: Any = time.sleep,
    ) -> None:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be a finite positive number.")
        if not isinstance(max_retries, int) or not 0 <= max_retries <= 8:
            raise ValueError("max_retries must be between 0 and 8.")
        if not isinstance(token_budget, int) or token_budget < 1:
            raise ValueError("token_budget must be a positive integer.")
        is_live_client = client is None
        if client is None:
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ConfigurationError(
                    "OPENAI_API_KEY is missing. Add it to the project .env file."
                )
            client = OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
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
        event: str,
        *,
        request_id: str | None = None,
        correlation_id: str | None = None,
        **fields: Any,
    ) -> None:
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "execution_mode": self.execution_mode,
            "provider": "openai",
            "model": self.model,
            "task": "task5_cross_vendor",
            "event": event,
            "request_id": request_id,
            "correlation_id": correlation_id,
            **fields,
        }
        with (self.trace_dir / "task5_cross_vendor.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    @staticmethod
    def _is_transient(error: Exception) -> bool:
        if isinstance(
            error,
            (
                TimeoutError,
                APITimeoutError,
                APIConnectionError,
                RateLimitError,
                InternalServerError,
            ),
        ):
            return True
        return isinstance(error, APIError) and getattr(error, "status_code", None) in {
            408,
            429,
        }

    def complete(
        self,
        prompt: str,
        *,
        timeout: float | None = None,
        correlation_id: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string.")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        estimated = estimate_tokens(messages)
        if estimated > self.token_budget:
            self._trace(
                "budget_rejected",
                correlation_id=correlation_id,
                estimated_input_tokens=estimated,
                token_budget=self.token_budget,
                outcome="rejected",
            )
            raise TokenBudgetExceeded(
                f"Input estimate {estimated} exceeds token budget {self.token_budget}."
            )
        request_timeout = self.timeout if timeout is None else timeout
        if not math.isfinite(request_timeout) or request_timeout <= 0:
            raise ValueError("timeout must be a finite positive number.")
        request_id = str(uuid.uuid4())
        correlated_id = correlation_id or str(uuid.uuid4())
        self._trace(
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
                options = getattr(self.client, "with_options", None)
                api_client = options(timeout=request_timeout) if callable(options) else self.client
                response = api_client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=512,
                    extra_headers={
                        "X-Correlation-ID": correlated_id,
                        "X-Client-Request-ID": request_id,
                    },
                )
            except Exception as error:
                attempt_latency_ms = round((time.perf_counter() - started) * 1000, 2)
                latency_ms = round((time.perf_counter() - overall_started) * 1000, 2)
                is_timeout = isinstance(error, (TimeoutError, APITimeoutError))
                if is_timeout:
                    self._trace(
                        "timeout",
                        request_id=request_id,
                        correlation_id=correlated_id,
                        attempt=attempt + 1,
                        latency_ms=attempt_latency_ms,
                        outcome="timeout",
                    )
                if self._is_transient(error) and attempt < self.max_retries:
                    delay = min(2**attempt, MAX_RETRY_DELAY_SECONDS)
                    retry_count += 1
                    self._trace(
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
                    "request_finished",
                    request_id=request_id,
                    correlation_id=correlated_id,
                    attempt=attempt + 1,
                    retry_count=retry_count,
                    latency_ms=latency_ms,
                    attempt_latency_ms=attempt_latency_ms,
                    error_type=type(error).__name__,
                    status_code=getattr(error, "status_code", None),
                    outcome="failed",
                )
                error.telemetry = {
                    "request_id": request_id,
                    "correlation_id": correlated_id,
                    "retry_count": retry_count,
                    "latency_ms": latency_ms,
                    "attempt_latency_ms": attempt_latency_ms,
                    "outcome": "failed",
                }
                raise
            choices = getattr(response, "choices", None)
            choice = choices[0] if isinstance(choices, list) and choices else None
            message = getattr(choice, "message", None)
            content = getattr(message, "content", None)
            if not isinstance(content, str) or not content.strip():
                latency_ms = round((time.perf_counter() - overall_started) * 1000, 2)
                self._trace(
                    "output_quarantined",
                    request_id=request_id,
                    correlation_id=correlated_id,
                    reason="empty_or_invalid_text",
                    outcome="quarantined",
                )
                error = OutputValidationError(
                    "OpenAI returned no validated text; output quarantined."
                )
                error.telemetry = {
                    "request_id": request_id,
                    "correlation_id": correlated_id,
                    "retry_count": retry_count,
                    "latency_ms": latency_ms,
                }
                raise error
            finish_reason = getattr(choice, "finish_reason", None)
            if finish_reason != "stop":
                self._trace(
                    "output_quarantined",
                    request_id=request_id,
                    correlation_id=correlated_id,
                    reason="incomplete_response",
                    finish_reason=finish_reason,
                    outcome="quarantined",
                )
                error = OutputValidationError("OpenAI response was incomplete; output quarantined.")
                error.telemetry = {
                    "request_id": request_id,
                    "correlation_id": correlated_id,
                    "retry_count": retry_count,
                    "latency_ms": round((time.perf_counter() - overall_started) * 1000, 2),
                    "attempt_latency_ms": round((time.perf_counter() - started) * 1000, 2),
                }
                raise error
            usage = getattr(response, "usage", None)
            input_tokens = getattr(usage, "prompt_tokens", None)
            output_tokens = getattr(usage, "completion_tokens", None)
            if (
                not isinstance(input_tokens, int)
                or not isinstance(output_tokens, int)
                or input_tokens < 0
                or output_tokens < 0
            ):
                self._trace(
                    "output_quarantined",
                    request_id=request_id,
                    correlation_id=correlated_id,
                    reason="invalid_usage",
                    outcome="quarantined",
                )
                error = OutputValidationError(
                    "OpenAI usage response was invalid; output quarantined."
                )
                error.telemetry = {
                    "request_id": request_id,
                    "correlation_id": correlated_id,
                    "retry_count": retry_count,
                    "latency_ms": round((time.perf_counter() - overall_started) * 1000, 2),
                    "attempt_latency_ms": round((time.perf_counter() - started) * 1000, 2),
                }
                raise error
            attempt_latency_ms = round((time.perf_counter() - started) * 1000, 2)
            latency_ms = round((time.perf_counter() - overall_started) * 1000, 2)
            result = {
                "text": content.strip(),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": latency_ms,
                "retry_count": retry_count,
                "finish_reason": finish_reason,
                "request_id": request_id,
                "correlation_id": correlated_id,
                "outcome": "success",
            }
            self._trace(
                "response_received",
                request_id=request_id,
                correlation_id=correlated_id,
                provider_request_id=getattr(response, "_request_id", None),
                attempt=attempt + 1,
                retry_count=retry_count,
                latency_ms=latency_ms,
                attempt_latency_ms=attempt_latency_ms,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                finish_reason=result["finish_reason"],
                outcome="success",
            )
            return result
        raise RuntimeError("Request retry loop exited unexpectedly.")


def evaluate_response(
    prompt_number: int,
    text: str,
    *,
    complete: bool,
) -> dict[str, Any]:
    """Apply the same transparent heuristic rubric to either vendor."""
    normalized = text.strip()
    words = normalized.split()
    normalized_words = re.sub(r"[.!?]+$", "", normalized).strip().lower()
    sentences = [part for part in re.split(r"(?<=[.!?])\s+", normalized) if part]
    list_items = re.findall(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+\S", normalized)
    instruction_checks: dict[int, bool] = {
        1: len(sentences) == 1 and "green" in normalized.lower(),
        2: len(list_items) == 3,
        3: bool(re.search(r"\b408\b", normalized)),
        4: len(words) < 9 and normalized_words != "the meeting was moved to a later time",
        5: any(word in normalized.lower() for word in ("faster", "reuse", "efficient", "speed"))
        and any(word in normalized.lower() for word in ("risk", "stale", "invalidation", "memory")),
        6: len(words) <= 25,
        7: False,
        8: len(list_items) == 2,
        9: "length" in normalized.lower() and "width" in normalized.lower(),
        10: len(sentences) == 1
        and any(
            phrase in normalized.lower()
            for phrase in ("received", "acknowledge", "noted", "got your request")
        ),
    }
    structured_valid: bool | None = None
    if prompt_number == 7:
        try:
            parsed = json.loads(normalized)
            structured_valid = (
                isinstance(parsed, dict)
                and set(parsed) == {"status", "count"}
                and parsed["status"] == "ok"
                and parsed["count"] == 3
                and not isinstance(parsed["count"], bool)
            )
        except (json.JSONDecodeError, TypeError):
            structured_valid = False
        instruction_checks[7] = structured_valid
    return {
        "instruction_following": {
            "passed": instruction_checks[prompt_number],
            "method": "heuristic",
        },
        "structured_output_valid": structured_valid,
        "response_complete": bool(normalized) and complete,
        "evaluation_note": (
            "Heuristic checks are comparable, not a semantic-quality score; "
            "human review is required for nuanced correctness."
        ),
    }


def _rates(claude_model: str, openai_model: str) -> dict[str, dict[str, float]]:
    result = {}
    for model, prefix in (
        (claude_model, "CLAUDE"),
        (openai_model, "OPENAI"),
    ):
        defaults = DEFAULT_RATES.get(model)
        input_value = os.environ.get(f"{prefix}_INPUT_USD_PER_MILLION")
        output_value = os.environ.get(f"{prefix}_OUTPUT_USD_PER_MILLION")
        if defaults is None and (input_value is None or output_value is None):
            raise ValueError(f"Unknown {prefix.lower()} model pricing; configure both rates.")
        input_rate = float(input_value if input_value is not None else defaults["input"])
        output_rate = float(output_value if output_value is not None else defaults["output"])
        if (
            not math.isfinite(input_rate)
            or not math.isfinite(output_rate)
            or input_rate < 0
            or output_rate < 0
        ):
            raise ValueError("Model pricing rates must be finite non-negative numbers.")
        result[model] = {"input": input_rate, "output": output_rate}
    return result


def _markdown_cell(value: Any) -> str:
    return " ".join(str(value).replace("|", "\\|").split())


def _write_reports(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path, Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / "cross_vendor_results.json"
    markdown_path = directory / "cross_vendor_results.md"
    csv_path = directory / "cross_vendor_summary.csv"
    provider_modes = {mode for row in rows for mode in row["execution_mode"].values()}
    execution_mode = next(iter(provider_modes)) if len(provider_modes) == 1 else "mixed"
    report = {
        "execution_mode": execution_mode,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_type": "objective API metrics plus shared heuristic checks",
        "heuristics_are_human_quality_scores": False,
        "results": rows,
        "summary": summary,
    }
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    headers = [
        "prompt_number",
        "vendor",
        "model",
        "api_status",
        "input_tokens",
        "output_tokens",
        "latency_ms",
        "retry_count",
        "estimated_cost_usd",
        "instruction_following_passed",
        "instruction_evaluation_method",
        "structured_output_valid",
        "response_complete",
        "error_type",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            for vendor in ("claude", "openai"):
                metrics = row[vendor]
                writer.writerow(
                    {
                        "prompt_number": row["prompt_number"],
                        "vendor": vendor,
                        **{key: metrics.get(key) for key in headers if key in metrics},
                    }
                )
    models = summary["models"]
    lines = [
        "# Cross-vendor evaluation",
        "",
        f"Execution mode: **{report['execution_mode']}**. "
        "Instruction-following results are shared heuristic checks, not semantic-quality scores.",
        "",
        "| Vendor | Model | Successes / 10 | Error rate | Mean latency (ms) | "
        "Mean estimated cost (USD) | Heuristic pass rate |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for vendor, metrics in models.items():
        lines.append(
            "| {vendor} | {model} | {successes} / 10 | {error_rate:.0%} | "
            "{mean_latency_ms} | {mean_estimated_cost_usd} | {heuristic_pass_rate} |".format(
                vendor=vendor, **metrics
            )
        )
    lines.extend(
        [
            "",
            "| # | Prompt | Vendor | API | Input / output tokens | Latency ms | Retry | "
            "Est. USD | Instruction heuristic | JSON valid | Complete | Response |",
            "|---:|---|---|---|---|---:|---:|---:|---|---|---|---|",
        ]
    )
    for row in rows:
        for vendor in ("claude", "openai"):
            metrics = row[vendor]
            instruction = metrics.get("instruction_following")
            lines.append(
                "| {number} | {prompt} | {vendor} | {status} | {tokens} | {latency} | "
                "{retry} | {cost} | {instruction} | {structured} | {complete} | "
                "{answer} |".format(
                    number=row["prompt_number"],
                    prompt=_markdown_cell(row["prompt"]),
                    vendor=vendor,
                    status=metrics["api_status"],
                    tokens=(f"{metrics.get('input_tokens')}/{metrics.get('output_tokens')}"),
                    latency=metrics.get("latency_ms", "—"),
                    retry=metrics.get("retry_count", 0),
                    cost=metrics.get("estimated_cost_usd", "—"),
                    instruction=(instruction.get("passed") if instruction else "—"),
                    structured=metrics.get("structured_output_valid", "—"),
                    complete=metrics.get("response_complete", "—"),
                    answer=_markdown_cell(metrics.get("response") or "—"),
                )
            )
    lines.extend(
        [
            "",
            "Estimated costs use configurable per-million-token rates and are not "
            "confirmed billing.",
            "Instruction/completeness checks are deterministic heuristics; they "
            "require human review.",
        ]
    )
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, markdown_path, csv_path


def run(
    claude: ClaudeClient | None = None,
    openai: OpenAIClient | None = None,
    prompts: list[str] | None = None,
    *,
    timeout: float | None = None,
    output_dir: str | Path = "evidence",
    correlation_id: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    selected_prompts = PROMPTS if prompts is None else prompts
    if len(selected_prompts) != 10 or any(
        not isinstance(prompt, str) or not prompt.strip() for prompt in selected_prompts
    ):
        raise ValueError("Cross-vendor comparison requires 10 non-empty prompts.")
    claude_client = claude or ClaudeClient(token_budget=TOKEN_BUDGET)
    openai_client = openai or OpenAIClient(token_budget=TOKEN_BUDGET)
    rates = _rates(claude_client.model, openai_client.model)
    result_rows: list[dict[str, Any]] = []

    for index, prompt in enumerate(selected_prompts, start=1):
        row: dict[str, Any] = {
            "prompt_number": index,
            "prompt": prompt,
            "execution_mode": {
                "claude": claude_client.execution_mode,
                "openai": openai_client.execution_mode,
            },
        }
        claude_telemetry: dict[str, Any] = {}
        try:
            response = claude_client.create(
                "task5_cross_vendor",
                [{"role": "user", "content": prompt}],
                max_tokens=512,
                timeout=timeout,
                correlation_id=correlation_id,
                telemetry=claude_telemetry,
            )
            answer = claude_client.text_response(
                "task5_cross_vendor",
                response,
                correlation_id=correlation_id,
                request_id=claude_telemetry.get("request_id"),
            )
            usage = getattr(response, "usage", None)
            input_tokens = getattr(usage, "input_tokens", None)
            output_tokens = getattr(usage, "output_tokens", None)
            if (
                not isinstance(input_tokens, int)
                or not isinstance(output_tokens, int)
                or input_tokens < 0
                or output_tokens < 0
            ):
                raise OutputValidationError(
                    "Claude usage response was invalid; output quarantined."
                )
            evaluation = evaluate_response(
                index, answer, complete=getattr(response, "stop_reason", None) == "end_turn"
            )
            row["claude"] = {
                "model": claude_client.model,
                "api_status": "success",
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": claude_telemetry.get("latency_ms"),
                "retry_count": claude_telemetry.get("retry_count", 0),
                "estimated_cost_usd": round(
                    input_tokens * rates[claude_client.model]["input"] / 1_000_000
                    + output_tokens * rates[claude_client.model]["output"] / 1_000_000,
                    8,
                ),
                "cost_is_estimate": True,
                "response": answer,
                **evaluation,
            }
        except (AssessmentError, anthropic.APIError) as error:
            telemetry = getattr(error, "telemetry", claude_telemetry)
            row["claude"] = {
                "model": claude_client.model,
                "api_status": "failure",
                "latency_ms": telemetry.get("latency_ms"),
                "retry_count": telemetry.get("retry_count", 0),
                "error_type": type(error).__name__,
                "error_status_code": getattr(error, "status_code", None),
                "response": None,
                "instruction_following": None,
                "structured_output_valid": None,
                "response_complete": False,
            }
        openai_telemetry: dict[str, Any] = {}
        try:
            openai_response = openai_client.complete(
                prompt, timeout=timeout, correlation_id=correlation_id
            )
            openai_telemetry = openai_response
            answer = openai_response["text"]
            evaluation = evaluate_response(
                index,
                answer,
                complete=openai_response.get("finish_reason") == "stop",
            )
            row["openai"] = {
                "model": openai_client.model,
                "api_status": "success",
                "input_tokens": openai_response["input_tokens"],
                "output_tokens": openai_response["output_tokens"],
                "latency_ms": openai_response["latency_ms"],
                "retry_count": openai_response["retry_count"],
                "estimated_cost_usd": round(
                    openai_response["input_tokens"]
                    * rates[openai_client.model]["input"]
                    / 1_000_000
                    + openai_response["output_tokens"]
                    * rates[openai_client.model]["output"]
                    / 1_000_000,
                    8,
                ),
                "cost_is_estimate": True,
                "response": answer,
                **evaluation,
            }
        except (AssessmentError, APIError) as error:
            telemetry = getattr(error, "telemetry", openai_telemetry)
            row["openai"] = {
                "model": openai_client.model,
                "api_status": "failure",
                "latency_ms": telemetry.get("latency_ms"),
                "retry_count": telemetry.get("retry_count", 0),
                "error_type": type(error).__name__,
                "error_status_code": getattr(error, "status_code", None),
                "response": None,
                "instruction_following": None,
                "structured_output_valid": None,
                "response_complete": False,
            }
        result_rows.append(row)

    summaries: dict[str, Any] = {}
    for vendor in ("claude", "openai"):
        vendor_rows = [row[vendor] for row in result_rows]
        successes = [row for row in vendor_rows if row["api_status"] == "success"]
        latencies = [row["latency_ms"] for row in successes if row["latency_ms"] is not None]
        costs = [row["estimated_cost_usd"] for row in successes]
        scored = [
            row["instruction_following"]["passed"]
            for row in successes
            if row["instruction_following"] is not None
        ]
        summaries[vendor] = {
            "model": successes[0]["model"]
            if successes
            else (claude_client.model if vendor == "claude" else openai_client.model),
            "attempted": len(vendor_rows),
            "successes": len(successes),
            "failures": len(vendor_rows) - len(successes),
            "error_rate": (len(vendor_rows) - len(successes)) / len(vendor_rows),
            "mean_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "mean_estimated_cost_usd": (round(sum(costs) / len(costs), 8) if costs else None),
            "heuristic_pass_rate": (
                f"{sum(scored)}/{len(scored)}" if scored else "no successful evaluations"
            ),
        }
    summary = {
        "models": summaries,
        "pricing_is_estimated": True,
        "pricing_rates_usd_per_million": rates,
    }
    json_path, markdown_path, csv_path = _write_reports(result_rows, summary, output_dir)
    return result_rows, markdown_path.read_text(encoding="utf-8")


if __name__ == "__main__":
    _, output = run()
    print(output)
