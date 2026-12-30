"""Task 5: send the same ten prompts to Claude and OpenAI and tabulate results."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError
from openai import InternalServerError

from claude_common import (
    ClaudeClient,
    DEFAULT_TIMEOUT,
    SYSTEM_PROMPT,
    estimate_tokens,
    response_for_stop_reason,
)
from claude_common import OutputValidationError, TokenBudgetExceeded
from dotenv import load_dotenv

OPENAI_MODEL = "gpt-4.1-mini"
TOKEN_BUDGET = 12_000
MAX_RETRIES = 2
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
        sleep: Any = time.sleep,
    ) -> None:
        if client is None:
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY is missing. Add it to the project .env file."
                )
            client = OpenAI(api_key=api_key, timeout=timeout, max_retries=0)
        self.client = client
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.token_budget = token_budget
        self.trace_dir = Path(trace_dir)
        self.sleep = sleep

    def _trace(self, event: str, **fields: Any) -> None:
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": "openai",
            "model": self.model,
            "task": "task5_cross_vendor",
            "event": event,
            **fields,
        }
        with (self.trace_dir / "task5_cross_vendor.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def complete(self, prompt: str) -> tuple[str, int, int, float]:
        messages = [{"role": "user", "content": prompt}]
        estimated = estimate_tokens(messages)
        if estimated > self.token_budget:
            self._trace(
                "budget_rejected",
                estimated_input_tokens=estimated,
                token_budget=self.token_budget,
            )
            raise TokenBudgetExceeded(
                f"Input estimate {estimated} exceeds token budget {self.token_budget}."
            )
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        *messages,
                    ],
                    max_tokens=512,
                )
            except Exception as error:
                latency = round((time.perf_counter() - started) * 1000, 2)
                timeout_error = isinstance(error, (TimeoutError, APITimeoutError))
                if timeout_error:
                    self._trace("timeout", attempt=attempt + 1, latency_ms=latency)
                transient = isinstance(
                    error,
                    (
                        TimeoutError,
                        APITimeoutError,
                        APIConnectionError,
                        RateLimitError,
                        InternalServerError,
                    ),
                )
                if transient and attempt < self.max_retries:
                    delay = min(2**attempt, 8)
                    self._trace(
                        "retry",
                        attempt=attempt + 1,
                        delay_seconds=delay,
                        error_type=type(error).__name__,
                    )
                    self.sleep(delay)
                    continue
                self._trace(
                    "error",
                    attempt=attempt + 1,
                    latency_ms=latency,
                    error_type=type(error).__name__,
                )
                raise
            choices = getattr(response, "choices", [])
            content = (
                getattr(getattr(choices[0], "message", None), "content", None)
                if choices
                else None
            )
            if not isinstance(content, str) or not content.strip():
                self._trace("output_quarantined", reason="empty_or_invalid_text")
                raise OutputValidationError(
                    "OpenAI returned no validated text; output quarantined."
                )
            usage = getattr(response, "usage", None)
            input_tokens = getattr(usage, "prompt_tokens", estimated)
            output_tokens = getattr(usage, "completion_tokens", 0)
            latency = round((time.perf_counter() - started) * 1000, 2)
            self._trace(
                "response",
                attempt=attempt + 1,
                latency_ms=latency,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
            return content.strip(), input_tokens, output_tokens, latency
        raise RuntimeError("Request retry loop exited unexpectedly.")


def _markdown_cell(value: str) -> str:
    return " ".join(value.replace("|", "\\|").split())


def run(
    claude: ClaudeClient | None = None,
    openai: OpenAIClient | None = None,
    prompts: list[str] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    selected_prompts = PROMPTS if prompts is None else prompts
    if len(selected_prompts) != 10:
        raise ValueError("Cross-vendor comparison requires exactly 10 prompts.")
    claude_client = claude or ClaudeClient(token_budget=TOKEN_BUDGET)
    openai_client = openai or OpenAIClient(token_budget=TOKEN_BUDGET)
    results = []
    for index, prompt in enumerate(selected_prompts, start=1):
        claude_response = claude_client.create(
            "task5_cross_vendor",
            [{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        claude_answer = response_for_stop_reason(claude_response)
        openai_answer, openai_input, openai_output, openai_latency = (
            openai_client.complete(prompt)
        )
        claude_usage = getattr(claude_response, "usage", None)
        results.append(
            {
                "prompt_number": index,
                "prompt": prompt,
                "claude": claude_answer,
                "openai": openai_answer,
                "claude_input_tokens": getattr(claude_usage, "input_tokens", None),
                "claude_output_tokens": getattr(claude_usage, "output_tokens", None),
                "openai_input_tokens": openai_input,
                "openai_output_tokens": openai_output,
                "openai_latency_ms": openai_latency,
                "word_count_difference": abs(
                    len(claude_answer.split()) - len(openai_answer.split())
                ),
            }
        )
    lines = [
        "| # | Prompt | Claude response | OpenAI response | Word-count difference |",
        "|---:|---|---|---|---:|",
    ]
    for item in results:
        lines.append(
            "| {prompt_number} | {prompt} | {claude} | {openai} | {word_count_difference} |".format_map(
                {
                    **item,
                    "prompt": _markdown_cell(item["prompt"]),
                    "claude": _markdown_cell(item["claude"]),
                    "openai": _markdown_cell(item["openai"]),
                }
            )
        )
    table = "\n".join(lines)
    Path("evidence").mkdir(exist_ok=True)
    Path("evidence/cross_vendor_results.json").write_text(
        json.dumps(
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "claude_model": claude_client.model,
                "openai_model": openai_client.model,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    Path("evidence/cross_vendor_results.md").write_text(table + "\n", encoding="utf-8")
    return results, table


if __name__ == "__main__":
    _, output = run()
    print(output)
