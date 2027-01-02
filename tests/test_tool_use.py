from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from claude_common import ClaudeClient, OutputValidationError, StepLimitExceeded
from task2_tool_use import MAX_TOOL_CALLS_PER_RESPONSE, MAX_TOTAL_TOOL_CALLS
from task2_tool_use import run as run_tool_use
from tests.fakes import FakeClaudeSDK, FakeMessages, response


def tool_call(tool_id="call-1", name="word_count", arguments=None):
    return NS(
        type="tool_use",
        id=tool_id,
        name=name,
        input={"text": "one two three"} if arguments is None else arguments,
    )


def client(responses, tmp_path):
    return FakeClaudeSDK(FakeMessages(responses))


def test_tool_use_preserves_assistant_blocks_and_matches_tool_result_id(tmp_path):
    block = tool_call()
    sdk = client(
        [
            response(stop_reason="tool_use", content=[block]),
            response("Three words."),
        ],
        tmp_path,
    )
    agent = ClaudeClient(client=sdk, trace_dir=tmp_path)
    assert run_tool_use("Count words", client=agent) == "Three words."
    second_turn = sdk.messages.calls[1]["messages"]
    assert second_turn[-2]["role"] == "assistant"
    assert second_turn[-2]["content"][0].type == block.type
    assert second_turn[-2]["content"][0].input == block.input
    assert second_turn[-1]["content"] == [
        {"type": "tool_result", "tool_use_id": "call-1", "content": "3"}
    ]


@pytest.mark.parametrize(
    "block",
    [
        tool_call(name="shell", arguments={}),
        tool_call(arguments={"text": "hi", "extra": True}),
        tool_call(arguments={}),
        tool_call(arguments={"text": 3}),
        tool_call(tool_id=""),
        tool_call(arguments=[]),
    ],
)
def test_invalid_tool_requests_are_rejected_without_execution(block, tmp_path):
    sdk = client([response(stop_reason="tool_use", content=[block])], tmp_path)
    with pytest.raises(OutputValidationError):
        run_tool_use("Use tool", client=ClaudeClient(client=sdk, trace_dir=tmp_path))


def test_duplicate_ids_and_excess_tool_blocks_are_rejected(tmp_path):
    duplicate = [tool_call(), tool_call()]
    sdk = client([response(stop_reason="tool_use", content=duplicate)], tmp_path)
    with pytest.raises(OutputValidationError, match="duplicate"):
        run_tool_use("Use tool", client=ClaudeClient(client=sdk, trace_dir=tmp_path))

    excessive = [
        tool_call(tool_id=f"call-{index}", arguments={"text": "x"})
        for index in range(MAX_TOOL_CALLS_PER_RESPONSE + 1)
    ]
    sdk = client([response(stop_reason="tool_use", content=excessive)], tmp_path)
    with pytest.raises(OutputValidationError, match="block count"):
        run_tool_use("Use tool", client=ClaudeClient(client=sdk, trace_dir=tmp_path))


def test_total_tool_call_cap_is_checked_before_execution(tmp_path):
    responses = []
    call_number = 0
    for count in (3, 3, 3):
        blocks = []
        for _ in range(count):
            call_number += 1
            blocks.append(tool_call(tool_id=f"call-{call_number}", arguments={"text": "word"}))
        responses.append(response(stop_reason="tool_use", content=blocks))
    responses.append(
        response(
            stop_reason="tool_use",
            content=[
                tool_call(tool_id=f"call-{call_number + index + 1}", arguments={"text": "word"})
                for index in range(MAX_TOTAL_TOOL_CALLS + 1 - call_number)
            ],
        )
    )
    sdk = client(responses, tmp_path)
    with pytest.raises(StepLimitExceeded, match="tool-call"):
        run_tool_use("Use tools", client=ClaudeClient(client=sdk, trace_dir=tmp_path))
    assert len(sdk.messages.calls) == 4


def test_step_limit_and_loop_input_validation(tmp_path):
    first = response(stop_reason="tool_use", content=[tool_call(tool_id="call-1")])
    second = response(stop_reason="tool_use", content=[tool_call(tool_id="call-2")])
    sdk = client([first, second], tmp_path)
    with pytest.raises(StepLimitExceeded):
        run_tool_use(
            "loop",
            max_hops=2,
            client=ClaudeClient(client=sdk, trace_dir=tmp_path),
        )
    with pytest.raises(ValueError):
        run_tool_use("loop", max_hops=6, client=ClaudeClient(client=client([], tmp_path)))
    with pytest.raises(ValueError):
        run_tool_use("", client=ClaudeClient(client=client([], tmp_path)))
