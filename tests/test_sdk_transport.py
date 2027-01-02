from __future__ import annotations

import json

import anthropic
import httpx
import httpx2
from openai import OpenAI

from claude_common import ClaudeClient
from task5_cross_vendor import OpenAIClient


def test_real_anthropic_sdk_transport_preserves_system_and_redacts_trace(tmp_path):
    calls = []

    def handle(request):
        calls.append(request)
        if request.url.path.endswith("/messages/count_tokens"):
            return httpx2.Response(200, json={"input_tokens": 14}, request=request)
        return httpx2.Response(
            200,
            json={
                "id": "msg_offline",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-6",
                "content": [{"type": "text", "text": "offline response"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 14, "output_tokens": 3},
            },
            request=request,
        )

    transport = httpx2.MockTransport(handle)
    http_client = httpx2.Client(transport=transport)
    sdk = anthropic.Anthropic(
        api_key="offline-anthropic-test-secret",
        base_url="https://anthropic.invalid",
        http_client=http_client,
        max_retries=0,
    )
    client = ClaudeClient(client=sdk, trace_dir=tmp_path)
    count = client.count_tokens(
        "sdk_transport",
        [{"role": "user", "content": "offline prompt"}],
        system="counting system",
        timeout=1.25,
        correlation_id="transport-run",
    )
    response = client.create(
        "sdk_transport",
        [{"role": "user", "content": "private prompt phrase"}],
        system="top-level system prompt",
        timeout=2.5,
        correlation_id="transport-run",
    )
    answer = client.text_response("sdk_transport", response, correlation_id="transport-run")
    assert count == 14
    assert answer == "offline response"
    assert calls[0].extensions["timeout"]["read"] == 1.25
    assert calls[-1].extensions["timeout"]["read"] == 2.5
    request_body = json.loads(calls[-1].content)
    assert request_body["system"] == "top-level system prompt"
    assert request_body["messages"][0]["role"] == "user"
    assert calls[-1].headers["x-correlation-id"] == "transport-run"
    trace = (tmp_path / "sdk_transport.jsonl").read_text()
    assert "offline-anthropic-test-secret" not in trace
    assert "private prompt phrase" not in trace
    http_client.close()


def test_real_openai_sdk_transport_uses_timeout_and_redacts_trace(tmp_path):
    requests = []

    def handle(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl_offline",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4.1-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "offline comparison response",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 15,
                    "completion_tokens": 4,
                    "total_tokens": 19,
                },
            },
            request=request,
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handle))
    sdk = OpenAI(
        api_key="offline-openai-test-secret",
        base_url="https://openai.invalid/v1",
        http_client=http_client,
        max_retries=0,
    )
    client = OpenAIClient(client=sdk, trace_dir=tmp_path)
    result = client.complete(
        "private comparison prompt",
        timeout=3.25,
        correlation_id="comparison-run",
    )
    assert result["text"] == "offline comparison response"
    assert result["input_tokens"] == 15
    assert requests[0].extensions["timeout"]["read"] == 3.25
    assert requests[0].headers["x-correlation-id"] == "comparison-run"
    trace = (tmp_path / "task5_cross_vendor.jsonl").read_text()
    assert "offline-openai-test-secret" not in trace
    assert "private comparison prompt" not in trace
    http_client.close()
