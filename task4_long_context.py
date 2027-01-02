"""Measure 10k, 50k, or 100k-token synthetic-document tasks with Claude."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anthropic

from claude_common import (
    MODEL,
    SYSTEM_PROMPT,
    ClaudeClient,
    ContextWindowExceeded,
    OutputValidationError,
    TokenBudgetExceeded,
)

SUPPORTED_TARGETS = (10_000, 50_000, 100_000)
MAX_INPUT_TOKENS = 110_000
COUNT_ADJUSTMENT_LIMIT = 8
DEFAULT_RATES = {
    MODEL: {"input": 2.00, "output": 10.00},
}
PARAGRAPH = (
    "Quarterly archive record: the Northstar logistics team reviewed delivery "
    "reliability, warehouse capacity, weather interruptions, and customer feedback. "
    "The report recommends improving route forecasts, documenting exceptions, "
    "and reviewing service metrics at the end of each month."
)


def _classify_context_error(error: Exception) -> bool:
    if getattr(error, "status_code", None) not in (400, 413):
        return False
    message = str(getattr(error, "message", "")).lower()
    return any(
        marker in message
        for marker in ("context", "token limit", "maximum input", "too many tokens")
    )


def _count(
    agent: ClaudeClient,
    messages: list[dict[str, Any]],
    *,
    system: str,
    timeout: float | None,
    correlation_id: str | None,
) -> tuple[int, float, dict[str, Any]]:
    telemetry: dict[str, Any] = {}
    started = time.perf_counter()
    try:
        count = agent.count_tokens(
            "task4_long_context",
            messages,
            system=system,
            timeout=timeout,
            correlation_id=correlation_id,
            telemetry=telemetry,
        )
    except (anthropic.BadRequestError, anthropic.APIStatusError) as error:
        if _classify_context_error(error):
            raise ContextWindowExceeded(
                "Provider rejected the input for exceeding its context/input limit."
            ) from error
        raise
    return count, round((time.perf_counter() - started) * 1000, 2), telemetry


def build_document(
    agent: ClaudeClient,
    target_tokens: int,
    *,
    timeout: float | None = None,
    correlation_id: str | None = None,
) -> tuple[str, int, float, int]:
    if target_tokens not in SUPPORTED_TARGETS:
        raise ValueError(f"target_tokens must be one of {SUPPORTED_TARGETS}.")
    paragraph_estimate = max(1, len(PARAGRAPH) // 3)
    repeats = max(1, math.ceil(target_tokens / paragraph_estimate))
    cumulative_latency_ms = 0.0
    count_calls = 0
    for _ in range(COUNT_ADJUSTMENT_LIMIT):
        document = "\n".join(f"Record {index + 1}: {PARAGRAPH}" for index in range(repeats))
        count, latency_ms, _ = _count(
            agent,
            [{"role": "user", "content": document}],
            system="",
            timeout=timeout,
            correlation_id=correlation_id,
        )
        cumulative_latency_ms += latency_ms
        count_calls += 1
        if target_tokens <= count <= min(MAX_INPUT_TOKENS, target_tokens + 1024):
            return document, count, cumulative_latency_ms, count_calls
        if count == 0:
            raise OutputValidationError("Document token count was zero; task quarantined.")
        repeats = max(1, math.ceil(repeats * target_tokens / count))
        if count < target_tokens:
            repeats += 1
    raise OutputValidationError(
        "Could not build a document in the target range after "
        f"{COUNT_ADJUSTMENT_LIMIT} measurements."
    )


def _rates(model: str) -> tuple[float, float]:
    defaults = DEFAULT_RATES.get(model)
    input_value = os.environ.get("CLAUDE_INPUT_USD_PER_MILLION")
    output_value = os.environ.get("CLAUDE_OUTPUT_USD_PER_MILLION")
    if defaults is None and (input_value is None or output_value is None):
        raise ValueError("Unknown model pricing; configure both CLAUDE input/output rates.")
    input_rate = float(input_value if input_value is not None else defaults["input"])
    output_rate = float(output_value if output_value is not None else defaults["output"])
    if not math.isfinite(input_rate) or not math.isfinite(output_rate):
        raise ValueError("Token pricing rates must be finite numbers.")
    if input_rate < 0 or output_rate < 0:
        raise ValueError("Token pricing rates cannot be negative.")
    return input_rate, output_rate


def _write_report(result: dict[str, Any], report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    stem = f"claude_long_context_{result['target_tokens']}"
    (report_dir / f"{stem}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    rows = [
        ("Execution mode", result["execution_mode"]),
        ("Model", result["model"]),
        ("Target document tokens", result["target_tokens"]),
        ("Measured document tokens", result["document_tokens"]),
        ("Full-request input tokens", result["input_tokens"]),
        ("Output tokens", result["output_tokens"]),
        ("Token-count latency (ms)", result["token_count_latency_ms"]),
        ("Inference latency (ms)", result["inference_latency_ms"]),
        ("End-to-end latency (ms)", result["end_to_end_latency_ms"]),
        ("Estimated cost (USD)", result["estimated_cost_usd"]),
        ("Pricing rates (USD / million)", result["pricing_rates_usd_per_million"]),
        ("Pricing status", "Estimate only; not confirmed provider billing."),
        ("Answer", result["answer"]),
    ]
    markdown_rows = []
    for name, value in rows:
        escaped = str(value).replace("|", "\\|").replace("\n", " ")
        markdown_rows.append(f"| {name} | {escaped} |")
    markdown = "| Metric | Value |\n|---|---|\n" + "\n".join(markdown_rows)
    (report_dir / f"{stem}.md").write_text(markdown + "\n", encoding="utf-8")


def run(
    client: ClaudeClient | None = None,
    target_tokens: int = 100_000,
    *,
    token_budget: int = MAX_INPUT_TOKENS,
    timeout: float | None = None,
    report_dir: str | Path | None = "evidence/benchmark_reports",
    correlation_id: str | None = None,
) -> dict[str, Any]:
    if not isinstance(token_budget, int) or token_budget <= 0:
        raise ValueError("token_budget must be a positive integer.")
    if target_tokens not in SUPPORTED_TARGETS:
        raise ValueError(f"target_tokens must be one of {SUPPORTED_TARGETS}.")
    if token_budget > MAX_INPUT_TOKENS:
        raise ValueError(f"token_budget cannot exceed {MAX_INPUT_TOKENS}.")
    if target_tokens > token_budget:
        raise TokenBudgetExceeded(f"Target {target_tokens} exceeds token budget {token_budget}.")
    agent = client or ClaudeClient(token_budget=token_budget)
    total_started = time.perf_counter()
    document, document_tokens, count_latency, count_calls = build_document(
        agent,
        target_tokens,
        timeout=timeout,
        correlation_id=correlation_id,
    )
    full_prompt = (
        "Analyze this archive document. Summarize its recurring operational "
        "risks and recommendations in three concise bullets.\n\n" + document
    )
    messages = [{"role": "user", "content": full_prompt}]
    full_count, full_count_latency, _ = _count(
        agent,
        messages,
        system=SYSTEM_PROMPT,
        timeout=timeout,
        correlation_id=correlation_id,
    )
    count_latency += full_count_latency
    count_calls += 1
    if full_count > token_budget:
        agent._trace(
            "task4_long_context",
            "budget_rejected",
            correlation_id=correlation_id,
            input_tokens=full_count,
            token_budget=token_budget,
            outcome="rejected",
        )
        raise TokenBudgetExceeded(f"Full task is {full_count} tokens; budget is {token_budget}.")
    agent.check_budget(
        "task4_long_context",
        messages,
        full_count,
        correlation_id=correlation_id,
    )
    telemetry: dict[str, Any] = {}
    try:
        response = agent.create(
            "task4_long_context",
            messages,
            max_tokens=512,
            measured_tokens=full_count,
            timeout=timeout,
            correlation_id=correlation_id,
            telemetry=telemetry,
        )
    except (anthropic.BadRequestError, anthropic.APIStatusError) as error:
        if _classify_context_error(error):
            raise ContextWindowExceeded(
                "Provider rejected the input for exceeding its context/input limit."
            ) from error
        raise
    answer = agent.text_response(
        "task4_long_context",
        response,
        correlation_id=correlation_id,
        request_id=telemetry.get("request_id"),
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
        raise OutputValidationError("Provider usage data was invalid; measurements quarantined.")
    input_rate, output_rate = _rates(agent.model)
    inference_latency_ms = telemetry.get("latency_ms", 0.0)
    result = {
        "execution_mode": agent.execution_mode,
        "model": agent.model,
        "target_tokens": target_tokens,
        "document_tokens": document_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "token_count_latency_ms": round(count_latency, 2),
        "token_count_calls": count_calls,
        "inference_latency_ms": inference_latency_ms,
        "end_to_end_latency_ms": round((time.perf_counter() - total_started) * 1000, 2),
        "retry_count": telemetry.get("retry_count", 0),
        "estimated_cost_usd": round(
            input_tokens * input_rate / 1_000_000 + output_tokens * output_rate / 1_000_000,
            6,
        ),
        "cost_is_estimate": True,
        "pricing_rates_usd_per_million": {
            "input": input_rate,
            "output": output_rate,
        },
        "answer": answer,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    agent._trace(
        "task4_long_context",
        "measurement",
        correlation_id=correlation_id,
        target_tokens=target_tokens,
        document_tokens=document_tokens,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        token_count_latency_ms=result["token_count_latency_ms"],
        inference_latency_ms=inference_latency_ms,
        end_to_end_latency_ms=result["end_to_end_latency_ms"],
        estimated_cost_usd=result["estimated_cost_usd"],
        outcome="success",
    )
    if report_dir is not None:
        _write_report(result, Path(report_dir))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens",
        type=int,
        choices=SUPPORTED_TARGETS,
        default=100_000,
        help="Measured document target; API charges apply.",
    )
    parser.add_argument("--timeout", type=float, default=None)
    parser.add_argument("--report-dir", default="evidence/benchmark_reports")
    arguments = parser.parse_args()
    result = run(
        target_tokens=arguments.tokens,
        timeout=arguments.timeout,
        report_dir=arguments.report_dir,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
