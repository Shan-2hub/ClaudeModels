"""Task 1: basic Claude Messages API call with a top-level system prompt."""

from __future__ import annotations

from typing import Any

from claude_common import ClaudeClient, response_for_stop_reason


def run(prompt: str, client: ClaudeClient | None = None) -> str:
    if not prompt.strip():
        raise ValueError("Prompt must not be empty.")
    agent = client or ClaudeClient()
    response = agent.create("task1_sdk_setup", [{"role": "user", "content": prompt}])
    return response_for_stop_reason(response)


if __name__ == "__main__":
    print(run(input("Prompt: ")))
