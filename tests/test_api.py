from __future__ import annotations

import asyncio

import anthropic
import httpx
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from app.main import app

    return TestClient(app)


def test_health_and_readiness_do_not_expose_secrets(client, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {"status": "ok"}
    ready = client.get("/ready")
    assert ready.status_code == 503
    assert ready.json()["providers_configured"] == {
        "anthropic": False,
        "openai": False,
    }
    assert "key" not in ready.text.lower()

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-secret")
    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["providers_configured"] == {
        "anthropic": True,
        "openai": True,
    }
    assert "test-anthropic-secret" not in ready.text
    assert "test-openai-secret" not in ready.text


def test_prompt_validation_and_correlation_header(client):
    invalid = client.post("/tasks/sdk-setup", json={"prompt": ""})
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "request_validation_error"
    response = client.post(
        "/tasks/sdk-setup",
        json={"prompt": "hello"},
        headers={"X-Correlation-ID": "assessment-run-1"},
    )
    assert response.status_code == 503
    assert response.headers["X-Correlation-ID"] == "assessment-run-1"
    assert response.json()["error"]["correlation_id"] == "assessment-run-1"
    assert "key" not in response.text.lower()


def test_task_endpoint_success_uses_correlation_id(client, monkeypatch):
    observed = {}

    def fake_sdk(prompt, timeout, correlation_id):
        observed.update(prompt=prompt, timeout=timeout, correlation_id=correlation_id)
        return "Validated answer."

    monkeypatch.setattr("app.routes.tasks.claude_service.sdk_setup", fake_sdk)
    response = client.post(
        "/tasks/sdk-setup",
        json={"prompt": "hello", "timeout": 4},
        headers={"X-Correlation-ID": "run-123"},
    )
    assert response.status_code == 200
    assert response.json()["output"] == "Validated answer."
    assert observed == {
        "prompt": "hello",
        "timeout": 4.0,
        "correlation_id": "run-123",
    }


def test_remaining_task_routes_use_validated_service_results(client, monkeypatch):
    monkeypatch.setattr("app.routes.tasks.claude_service.tool_use", lambda *args: "tool")
    monkeypatch.setattr("app.routes.tasks.claude_service.stop_reasons", lambda *args: "stop")
    monkeypatch.setattr(
        "app.routes.tasks.claude_service.long_context",
        lambda *args: {
            "execution_mode": "mocked_test",
            "target_tokens": 10_000,
            "estimated_cost_usd": 0.0,
        },
    )
    monkeypatch.setattr(
        "app.routes.tasks.comparison_service.compare",
        lambda *args: ([{"prompt_number": 1}], {"claude": {}, "openai": {}}),
    )
    assert client.post("/tasks/tool-use", json={"prompt": "count"}).json()["output"] == "tool"
    assert client.post("/tasks/stop-reasons", json={"prompt": "answer"}).json()["output"] == "stop"
    long_context = client.post(
        "/tasks/long-context",
        json={"target_tokens": 10_000, "token_budget": 20_000},
    )
    assert long_context.status_code == 200
    comparison = client.post("/tasks/cross-vendor", json={})
    assert comparison.status_code == 200
    assert comparison.json()["summary"]["claude"] == {}


def test_long_context_schema_limits_and_payload_size(client):
    invalid_target = client.post("/tasks/long-context", json={"target_tokens": 200_000})
    assert invalid_target.status_code == 422
    too_large = client.post(
        "/tasks/sdk-setup",
        content=b'{"prompt":"' + b"a" * (65 * 1024) + b'"}',
        headers={"Content-Type": "application/json"},
    )
    assert too_large.status_code == 413
    assert too_large.json()["error"]["code"] == "request_too_large"


def test_chunked_body_limit_without_content_length():
    from app.main import MAX_REQUEST_BYTES, RequestSizeLimitMiddleware

    chunks = [
        {"type": "http.request", "body": b"a" * (MAX_REQUEST_BYTES // 2), "more_body": True},
        {"type": "http.request", "body": b"b" * (MAX_REQUEST_BYTES // 2 + 1), "more_body": False},
    ]
    responses = []

    async def receive():
        return chunks.pop(0)

    async def send(message):
        responses.append(message)

    async def downstream(scope, receive, send):
        raise AssertionError("oversized request must be rejected before routing")

    middleware = RequestSizeLimitMiddleware(downstream)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/tasks/sdk-setup",
        "headers": [(b"x-correlation-id", b"chunked-test")],
    }
    asyncio.run(middleware(scope, receive, send))
    assert responses[0]["status"] == 413
    assert (b"x-correlation-id", b"chunked-test") in responses[0]["headers"]


def test_provider_rate_limit_maps_to_retryable_service_error(client, monkeypatch):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.RateLimitError(
        "Rate limited", response=httpx.Response(429, request=request), body=None
    )

    def rate_limited(*args, **kwargs):
        raise error

    monkeypatch.setattr("app.routes.tasks.claude_service.sdk_setup", rate_limited)
    response = client.post("/tasks/sdk-setup", json={"prompt": "hello"})
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"
    assert response.json()["error"]["code"] == "provider_rate_limited"
