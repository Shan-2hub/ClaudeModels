"""FastAPI application for the ClaudeModels assessment tasks."""

from __future__ import annotations

import re
import uuid
from collections.abc import Awaitable, Callable

import anthropic
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from openai import APIError as OpenAIAPIError
from openai import APITimeoutError as OpenAITimeoutError
from openai import RateLimitError as OpenAIRateLimitError

from app.routes.health import router as health_router
from app.routes.tasks import router as tasks_router
from app.schemas import ErrorResponse
from claude_common import (
    CORRELATION_ID,
    AssessmentError,
    ConfigurationError,
    ContextWindowExceeded,
    MaxTokensReached,
    OutputValidationError,
    StepLimitExceeded,
    TokenBudgetExceeded,
    UnexpectedToolUse,
)

MAX_REQUEST_BYTES = 64 * 1024
CORRELATION_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")


def _correlation_id(value: str) -> str:
    if value in {".", ".."} or not CORRELATION_PATTERN.fullmatch(value):
        return str(uuid.uuid4())
    return value


class RequestSizeLimitMiddleware:
    def __init__(
        self,
        app: Callable[..., Awaitable[None]],
        max_bytes: int = MAX_REQUEST_BYTES,
    ) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        buffered = []
        total_bytes = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            buffered.append(message)
            total_bytes += len(message.get("body", b""))
            if total_bytes > self.max_bytes:
                headers = dict(scope.get("headers", []))
                supplied_id = headers.get(b"x-correlation-id", b"").decode("ascii", errors="ignore")
                correlation_id = _correlation_id(supplied_id)
                response = JSONResponse(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    content={
                        "error": {
                            "code": "request_too_large",
                            "message": "Request body exceeds the size limit.",
                            "correlation_id": correlation_id,
                        }
                    },
                    headers={"X-Correlation-ID": correlation_id},
                )
                await response(scope, receive, send)
                return
            if not message.get("more_body", False):
                break

        index = 0

        async def replay_body():
            nonlocal index
            if index < len(buffered):
                message = buffered[index]
                index += 1
                return message
            return await receive()

        await self.app(scope, replay_body, send)


app = FastAPI(
    title="ClaudeModels Assessment API",
    version="1.0.0",
    description="Bounded API adapter for the Topic 14 assessment tasks.",
)
app.add_middleware(RequestSizeLimitMiddleware)
app.include_router(health_router)
app.include_router(tasks_router)


def _error_body(request: Request, code: str, message: str) -> dict:
    return ErrorResponse(
        error={
            "code": code,
            "message": message,
            "correlation_id": getattr(request.state, "correlation_id", "unknown"),
        }
    ).model_dump()


@app.middleware("http")
async def request_context(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_REQUEST_BYTES:
        correlation_id = str(uuid.uuid4())
        request.state.correlation_id = correlation_id
        return JSONResponse(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            content=_error_body(
                request,
                "request_too_large",
                "Request body exceeds the size limit.",
            ),
            headers={"X-Correlation-ID": correlation_id},
        )
    supplied = request.headers.get("X-Correlation-ID", "")
    correlation_id = _correlation_id(supplied)
    request.state.correlation_id = correlation_id
    token = CORRELATION_ID.set(correlation_id)
    try:
        response = await call_next(request)
        response.headers["X-Correlation-ID"] = correlation_id
        return response
    finally:
        CORRELATION_ID.reset(token)


@app.exception_handler(ConfigurationError)
async def configuration_error(request: Request, error: ConfigurationError):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=_error_body(
            request, "provider_not_configured", "Required model provider is not configured."
        ),
    )


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=_error_body(request, "request_validation_error", "Request data failed validation."),
    )


@app.exception_handler(TokenBudgetExceeded)
async def token_budget_error(request: Request, error: TokenBudgetExceeded):
    return JSONResponse(
        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        content=_error_body(request, "token_budget_exceeded", str(error)),
    )


@app.exception_handler(ContextWindowExceeded)
async def context_window_error(request: Request, error: ContextWindowExceeded):
    return JSONResponse(
        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
        content=_error_body(request, "context_window_exceeded", str(error)),
    )


async def incomplete_model_response(request: Request, error: AssessmentError):
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content=_error_body(request, "model_output_rejected", str(error)),
    )


for incomplete_error in (
    MaxTokensReached,
    StepLimitExceeded,
    OutputValidationError,
    UnexpectedToolUse,
):
    app.add_exception_handler(incomplete_error, incomplete_model_response)


@app.exception_handler(anthropic.APITimeoutError)
@app.exception_handler(OpenAITimeoutError)
async def provider_timeout(request: Request, error: Exception):
    return JSONResponse(
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        content=_error_body(request, "provider_timeout", "Model provider request timed out."),
    )


@app.exception_handler(anthropic.RateLimitError)
@app.exception_handler(OpenAIRateLimitError)
async def provider_rate_limit(request: Request, error: Exception):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=_error_body(
            request,
            "provider_rate_limited",
            "Model provider is temporarily rate limited.",
        ),
        headers={"Retry-After": "1"},
    )


@app.exception_handler(anthropic.APIError)
@app.exception_handler(OpenAIAPIError)
async def provider_error(request: Request, error: Exception):
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content=_error_body(request, "provider_error", "Model provider request failed."),
    )


@app.exception_handler(AssessmentError)
async def assessment_error(request: Request, error: AssessmentError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=_error_body(request, "assessment_error", str(error)),
    )


@app.exception_handler(Exception)
async def unexpected_error(request: Request, error: Exception):
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=_error_body(request, "internal_error", "An unexpected server error occurred."),
    )
