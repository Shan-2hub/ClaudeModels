"""Task 2: execute Claude tool_use blocks and return matching tool_result blocks."""

from __future__ import annotations

from typing import Any

from jsonschema import Draft202012Validator, ValidationError

from claude_common import (
    ClaudeClient,
    MaxTokensReached,
    OutputValidationError,
    StepLimitExceeded,
)

MAX_HOPS = 5
MAX_TOOL_CALLS_PER_RESPONSE = 3
MAX_TOTAL_TOOL_CALLS = 10

TOOL_SCHEMAS = {
    "word_count": {
        "type": "object",
        "properties": {"text": {"type": "string", "maxLength": 20_000}},
        "required": ["text"],
        "additionalProperties": False,
    }
}

TOOLS = [
    {
        "name": name,
        "description": "Count whitespace-separated words in text.",
        "input_schema": schema,
    }
    for name, schema in TOOL_SCHEMAS.items()
]
TOOL_VALIDATORS = {name: Draft202012Validator(schema) for name, schema in TOOL_SCHEMAS.items()}


def word_count(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("word_count requires a string.")
    return str(len(text.split()))


IMPLEMENTATIONS = {"word_count": word_count}


def run(
    goal: str,
    max_hops: int = MAX_HOPS,
    client: ClaudeClient | None = None,
    *,
    timeout: float | None = None,
    correlation_id: str | None = None,
) -> str:
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("Goal must not be empty.")
    if not isinstance(max_hops, int) or not 1 <= max_hops <= MAX_HOPS:
        raise ValueError(f"max_hops must be between 1 and {MAX_HOPS}.")
    agent = client or ClaudeClient()
    messages: list[dict[str, Any]] = [{"role": "user", "content": goal}]
    total_tool_calls = 0
    seen_tool_ids: set[str] = set()
    for _hop in range(max_hops):
        telemetry: dict[str, Any] = {}
        response = agent.create(
            "task2_tool_use",
            messages,
            tools=TOOLS,
            max_tokens=1024,
            timeout=timeout,
            correlation_id=correlation_id,
            telemetry=telemetry,
        )
        content = getattr(response, "content", None)
        if not isinstance(content, (list, tuple)):
            agent._trace(
                "task2_tool_use",
                "output_quarantined",
                request_id=telemetry.get("request_id"),
                correlation_id=correlation_id,
                reason="malformed_content",
                outcome="quarantined",
            )
            raise OutputValidationError("Malformed response content; output quarantined.")
        # Retain the SDK's original block objects/structures for the next turn.
        messages.append({"role": "assistant", "content": content})
        reason = getattr(response, "stop_reason", None)
        if reason == "end_turn":
            return agent.text_response(
                "task2_tool_use",
                response,
                correlation_id=correlation_id,
                request_id=telemetry.get("request_id"),
            )
        if reason == "max_tokens":
            agent._trace(
                "task2_tool_use",
                "output_quarantined",
                request_id=telemetry.get("request_id"),
                correlation_id=correlation_id,
                reason=reason,
                outcome="quarantined",
            )
            raise MaxTokensReached("Model reached max_tokens; incomplete output quarantined.")
        if reason == "tool_use":
            tool_blocks = [block for block in content if getattr(block, "type", None) == "tool_use"]
            if not tool_blocks or len(tool_blocks) > MAX_TOOL_CALLS_PER_RESPONSE:
                agent._trace(
                    "task2_tool_use",
                    "output_quarantined",
                    request_id=telemetry.get("request_id"),
                    correlation_id=correlation_id,
                    reason="invalid_tool_block_count",
                    outcome="quarantined",
                )
                raise OutputValidationError("Invalid tool-use block count.")
            if total_tool_calls + len(tool_blocks) > MAX_TOTAL_TOOL_CALLS:
                agent._trace(
                    "task2_tool_use",
                    "step_limit",
                    request_id=telemetry.get("request_id"),
                    correlation_id=correlation_id,
                    max_tool_calls=MAX_TOTAL_TOOL_CALLS,
                    outcome="rejected",
                )
                raise StepLimitExceeded("Total tool-call limit reached.")
            validated_calls = []
            response_tool_ids: set[str] = set()
            for block in tool_blocks:
                tool_name = getattr(block, "name", None)
                tool_use_id = getattr(block, "id", None)
                arguments = getattr(block, "input", None)
                if (
                    not isinstance(tool_name, str)
                    or tool_name not in IMPLEMENTATIONS
                    or not isinstance(tool_use_id, str)
                    or not tool_use_id.strip()
                    or len(tool_use_id) > 256
                    or tool_use_id in seen_tool_ids
                    or tool_use_id in response_tool_ids
                ):
                    agent._trace(
                        "task2_tool_use",
                        "output_quarantined",
                        request_id=telemetry.get("request_id"),
                        correlation_id=correlation_id,
                        reason="unknown_tool_or_invalid_id",
                        outcome="quarantined",
                    )
                    raise OutputValidationError(
                        "Unknown tool or invalid/duplicate tool-use ID quarantined."
                    )
                response_tool_ids.add(tool_use_id)
                implementation = IMPLEMENTATIONS.get(tool_name)
                validator = TOOL_VALIDATORS.get(tool_name)
                if implementation is None or validator is None:
                    agent._trace(
                        "task2_tool_use",
                        "output_quarantined",
                        request_id=telemetry.get("request_id"),
                        correlation_id=correlation_id,
                        reason="unknown_tool",
                        outcome="quarantined",
                    )
                    raise OutputValidationError("Unknown tool request quarantined.")
                if not isinstance(arguments, dict):
                    agent._trace(
                        "task2_tool_use",
                        "output_quarantined",
                        request_id=telemetry.get("request_id"),
                        correlation_id=correlation_id,
                        reason="invalid_tool_arguments",
                        outcome="quarantined",
                    )
                    raise OutputValidationError("Tool arguments must be a JSON object.")
                try:
                    validator.validate(arguments)
                except ValidationError as error:
                    agent._trace(
                        "task2_tool_use",
                        "output_quarantined",
                        request_id=telemetry.get("request_id"),
                        correlation_id=correlation_id,
                        reason="tool_schema_validation_failed",
                        outcome="quarantined",
                    )
                    raise OutputValidationError(
                        "Tool arguments do not match the declared schema."
                    ) from error
                validated_calls.append((tool_name, tool_use_id, arguments, implementation))
            results = []
            for tool_name, tool_use_id, arguments, implementation in validated_calls:
                seen_tool_ids.add(tool_use_id)
                total_tool_calls += 1
                result = implementation(**arguments)
                agent._trace(
                    "task2_tool_use",
                    "tool_result",
                    request_id=telemetry.get("request_id"),
                    correlation_id=correlation_id,
                    tool_name=tool_name,
                    tool_use_id=tool_use_id,
                    outcome="success",
                )
                results.append(
                    {"type": "tool_result", "tool_use_id": tool_use_id, "content": result}
                )
            messages.append({"role": "user", "content": results})
            continue
        agent._trace(
            "task2_tool_use",
            "output_quarantined",
            correlation_id=correlation_id,
            reason="unknown_stop_reason",
            outcome="quarantined",
        )
        raise OutputValidationError(f"Unrecognized stop reason {reason!r}; output quarantined.")
    agent._trace(
        "task2_tool_use",
        "step_limit",
        correlation_id=correlation_id,
        max_hops=max_hops,
        outcome="rejected",
    )
    raise StepLimitExceeded(f"Step limit reached after {max_hops} model calls.")


if __name__ == "__main__":
    print(run(input("Goal: ")))
