"""Cross-vendor comparison service adapter."""

from __future__ import annotations

from pathlib import Path

from claude_common import ClaudeClient
from task5_cross_vendor import OpenAIClient, run


def compare(timeout: float | None, correlation_id: str) -> tuple[list[dict], dict]:
    output_dir = Path("evidence") / "api_runs" / correlation_id
    claude = ClaudeClient(timeout=timeout or 30.0, token_budget=12_000)
    openai = OpenAIClient(timeout=timeout or 30.0, token_budget=12_000)
    rows, _ = run(
        claude,
        openai,
        timeout=timeout,
        output_dir=output_dir,
        correlation_id=correlation_id,
    )
    summary = {
        vendor: {
            "model": next(
                (row[vendor]["model"] for row in rows if row[vendor].get("model")),
                None,
            ),
            "successes": sum(row[vendor]["api_status"] == "success" for row in rows),
            "failures": sum(row[vendor]["api_status"] == "failure" for row in rows),
            "error_rate": sum(row[vendor]["api_status"] == "failure" for row in rows) / len(rows),
            "mean_latency_ms": _mean(
                row[vendor].get("latency_ms")
                for row in rows
                if row[vendor]["api_status"] == "success"
            ),
        }
        for vendor in ("claude", "openai")
    }
    return rows, summary


def _mean(values) -> float | None:
    measured = [value for value in values if isinstance(value, (int, float))]
    return round(sum(measured) / len(measured), 2) if measured else None
