"""Task 2: execute Claude tool_use blocks and return matching tool_result blocks."""

from __future__ import annotations

from typing import Any

from claude_common import (
    ClaudeClient,
    MaxTokensReached,
    OutputValidationError,
    StepLimitExceeded,
    validated_text,
)

TOOLS = [
    {
        "name": "word_count",
        "description": "Count whitespace-separated words in text.",
        "input_schema": {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
    }
]


def word_count(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("word_count requires a string.")
    return str(len(text.split()))


IMPLEMENTATIONS = {"word_count": word_count}


def run(
    goal: str, max_hops: int = 5, client: ClaudeClient | None = None
) -> str:
    if not goal.strip():
        raise ValueError("Goal must not be empty.")
    if max_hops < 1 or max_hops > 5:
        raise ValueError("max_hops must be between 1 and 5.")
    agent = client or ClaudeClient()
    messages: list[dict[str, Any]] = [{"role": "user", "content": goal}]
    for hop in range(max_hops):
        response = agent.create(
            "task2_tool_use",
            messages,
            tools=TOOLS,
            max_tokens=1024,
        )
        messages.append({"role": "assistant", "content": response.content})
        reason = getattr(response, "stop_reason", None)
        if reason == "end_turn":
            return validated_text(response)
        if reason == "max_tokens":
            raise MaxTokensReached("Model reached max_tokens; incomplete output quarantined.")
        if reason == "tool_use":
            tool_blocks = [
                block
                for block in response.content
                if getattr(block, "type", None) == "tool_use"
            ]
            if not tool_blocks:
                raise OutputValidationError("tool_use response had no tool blocks.")
            results = []
            for block in tool_blocks:
                implementation = IMPLEMENTATIONS.get(getattr(block, "name", ""))
                if implementation is None or not isinstance(block.input, dict):
                    raise OutputValidationError("Unknown or invalid tool request quarantined.")
                result = implementation(**block.input)
                agent._trace(
                    "task2_tool_use",
                    "tool_result",
                    tool_name=block.name,
                    tool_use_id=block.id,
                    result=result,
                )
                results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": result}
                )
            messages.append({"role": "user", "content": results})
            continue
        raise OutputValidationError(f"Unrecognized stop reason {reason!r}; output quarantined.")
    agent._trace("task2_tool_use", "step_limit", max_hops=max_hops)
    raise StepLimitExceeded(f"Step limit reached after {max_hops} model calls.")


if __name__ == "__main__":
    print(run(input("Goal: ")))
