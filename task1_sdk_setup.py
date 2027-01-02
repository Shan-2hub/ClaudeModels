"""Task 1: basic Claude Messages API call with a top-level system prompt."""

from __future__ import annotations

from claude_common import ClaudeClient


def run(
    prompt: str,
    client: ClaudeClient | None = None,
    *,
    timeout: float | None = None,
    correlation_id: str | None = None,
) -> str:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")
    agent = client or ClaudeClient()
    telemetry = {}
    response = agent.create(
        "task1_sdk_setup",
        [{"role": "user", "content": prompt}],
        timeout=timeout,
        correlation_id=correlation_id,
        telemetry=telemetry,
    )
    return agent.text_response(
        "task1_sdk_setup",
        response,
        correlation_id=correlation_id,
        request_id=telemetry.get("request_id"),
    )


if __name__ == "__main__":
    print(run(input("Prompt: ")))
