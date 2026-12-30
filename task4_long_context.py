"""Task 4: create and measure a 100k-token synthetic document task."""

from __future__ import annotations

import math
import time
from typing import Any

from claude_common import (
    ClaudeClient,
    OutputValidationError,
    TokenBudgetExceeded,
    response_for_stop_reason,
)

TARGET_TOKENS = 100_000
MAX_INPUT_TOKENS = 110_000
COUNT_ADJUSTMENT_LIMIT = 5
INPUT_USD_PER_MILLION = 3.00
OUTPUT_USD_PER_MILLION = 15.00

PARAGRAPH = (
    "Quarterly archive record: the Northstar logistics team reviewed delivery "
    "reliability, warehouse capacity, weather interruptions, and customer feedback. "
    "The report recommends improving route forecasts, documenting exceptions, "
    "and reviewing service metrics at the end of each month."
)


def build_document(agent: ClaudeClient, target_tokens: int = TARGET_TOKENS) -> tuple[str, int]:
    if target_tokens < 1 or target_tokens > MAX_INPUT_TOKENS:
        raise TokenBudgetExceeded(
            f"Requested target {target_tokens} exceeds allowed range 1..{MAX_INPUT_TOKENS}."
        )
    paragraph_estimate = max(1, len(PARAGRAPH) // 3)
    repeats = max(1, math.ceil(target_tokens / paragraph_estimate))
    for _ in range(COUNT_ADJUSTMENT_LIMIT):
        document = "\n".join(f"Record {index + 1}: {PARAGRAPH}" for index in range(repeats))
        messages = [{"role": "user", "content": document}]
        measured = agent.count_tokens("task4_long_context", messages)
        if target_tokens <= measured <= min(MAX_INPUT_TOKENS, target_tokens + 1024):
            agent.check_budget("task4_long_context", messages, measured)
            return document, measured
        if measured == 0:
            raise OutputValidationError("Document token count was zero; task quarantined.")
        repeats = max(1, math.ceil(repeats * target_tokens / measured))
        if measured < target_tokens:
            repeats += 1
    raise OutputValidationError(
        f"Could not build a document within {target_tokens}..{min(MAX_INPUT_TOKENS, target_tokens + 1024)} tokens."
    )


def run(
    client: ClaudeClient | None = None, target_tokens: int = TARGET_TOKENS
) -> dict[str, Any]:
    agent = client or ClaudeClient(token_budget=MAX_INPUT_TOKENS)
    total_started = time.perf_counter()
    document, measured_tokens = build_document(agent, target_tokens)
    messages = [
        {
            "role": "user",
            "content": (
                "Analyze this archive document. Summarize its recurring operational "
                "risks and recommendations in three concise bullets.\n\n"
                + document
            ),
        }
    ]
    # Count the task instruction too, so the budget check covers the actual request.
    total_tokens = agent.count_tokens("task4_long_context", messages)
    if total_tokens > MAX_INPUT_TOKENS:
        raise TokenBudgetExceeded(
            f"Full task is {total_tokens} tokens; budget is {MAX_INPUT_TOKENS}."
        )
    agent.check_budget("task4_long_context", messages, total_tokens)
    started = time.perf_counter()
    response = agent.create(
        "task4_long_context",
        messages,
        max_tokens=512,
        measured_tokens=total_tokens,
    )
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    answer = response_for_stop_reason(response)
    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "input_tokens", total_tokens)
    output_tokens = getattr(usage, "output_tokens", 0)
    if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        raise OutputValidationError("Usage data was invalid; result quarantined.")
    result = {
        "model": agent.model,
        "document_tokens": measured_tokens,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": latency_ms,
        "total_latency_ms": round((time.perf_counter() - total_started) * 1000, 2),
        "estimated_cost_usd": round(
            input_tokens * INPUT_USD_PER_MILLION / 1_000_000
            + output_tokens * OUTPUT_USD_PER_MILLION / 1_000_000,
            6,
        ),
        "answer": answer,
    }
    agent._trace(
        "task4_long_context",
        "measurement",
        document_tokens=measured_tokens,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        inference_latency_ms=latency_ms,
        total_latency_ms=result["total_latency_ms"],
        estimated_cost_usd=result["estimated_cost_usd"],
    )
    return result


if __name__ == "__main__":
    result = run()
    print(
        f"Model: {result['model']}\n"
        f"Document tokens: {result['document_tokens']}\n"
        f"Input/output tokens: {result['input_tokens']}/{result['output_tokens']}\n"
        f"Latency: {result['latency_ms']} ms\n"
        f"Estimated cost: ${result['estimated_cost_usd']:.6f}\n"
        f"Summary:\n{result['answer']}"
    )
