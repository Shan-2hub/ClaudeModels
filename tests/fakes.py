from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace as NS


def response(text="Done.", stop_reason="end_turn", usage=None, content=None):
    blocks = content if content is not None else [NS(type="text", text=text)]
    return NS(
        content=blocks,
        stop_reason=stop_reason,
        usage=usage or NS(input_tokens=10, output_tokens=3),
        _request_id="provider-request-id",
    )


class FakeMessages:
    def __init__(self, responses=(), token_counts=()):
        self.responses = list(responses)
        self.token_counts = list(token_counts)
        self.calls = []
        self.count_calls = []

    def create(self, **kwargs):
        self.calls.append(deepcopy(kwargs))
        if not self.responses:
            raise AssertionError("Unexpected model call")
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def count_tokens(self, **kwargs):
        self.count_calls.append(deepcopy(kwargs))
        if not self.token_counts:
            raise AssertionError("Unexpected token-count call")
        value = self.token_counts.pop(0)
        if isinstance(value, Exception):
            raise value
        return NS(input_tokens=value)


class FakeClaudeSDK:
    def __init__(self, messages):
        self.messages = messages
        self.timeouts = []

    def with_options(self, *, timeout):
        self.timeouts.append(timeout)
        return self


class FakeOpenAICompletions:
    def __init__(self, contents=None):
        self.contents = list(contents or [])
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(deepcopy(kwargs))
        if not self.contents:
            raise AssertionError("Unexpected OpenAI call")
        result = self.contents.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class FakeOpenAISDK:
    def __init__(self, completions):
        self.chat = NS(completions=completions)
        self.timeouts = []

    def with_options(self, *, timeout):
        self.timeouts.append(timeout)
        return self


def openai_response(
    text="OpenAI answer",
    *,
    finish_reason="stop",
    input_tokens=12,
    output_tokens=4,
):
    return NS(
        choices=[NS(message=NS(content=text), finish_reason=finish_reason)],
        usage=NS(prompt_tokens=input_tokens, completion_tokens=output_tokens),
        _request_id="openai-request-id",
    )
