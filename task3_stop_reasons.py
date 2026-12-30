"""Task 3: explicitly handle end_turn, max_tokens, and tool_use stop reasons."""

from __future__ import annotations

from claude_common import ClaudeClient, response_for_stop_reason


def run(prompt: str, client: ClaudeClient | None = None) -> str:
    if not prompt.strip():
        raise ValueError("Prompt must not be empty.")
    agent = client or ClaudeClient()
    response = agent.create("task3_stop_reasons", [{"role": "user", "content": prompt}])
    return response_for_stop_reason(response)


if __name__ == "__main__":
    print(run(input("Prompt: ")))
