"""Assessment task endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.schemas import (
    CrossVendorRequest,
    CrossVendorResponse,
    LongContextRequest,
    LongContextResponse,
    PromptRequest,
    TaskResponse,
)
from app.services import claude_service, comparison_service

router = APIRouter(prefix="/tasks", tags=["tasks"])


@router.post("/sdk-setup", response_model=TaskResponse)
def sdk_setup(body: PromptRequest, request: Request) -> TaskResponse:
    correlation_id = request.state.correlation_id
    output = claude_service.sdk_setup(body.prompt, body.timeout, correlation_id)
    return TaskResponse(task="sdk-setup", correlation_id=correlation_id, output=output)


@router.post("/tool-use", response_model=TaskResponse)
def tool_use(body: PromptRequest, request: Request) -> TaskResponse:
    correlation_id = request.state.correlation_id
    output = claude_service.tool_use(body.prompt, body.timeout, correlation_id)
    return TaskResponse(task="tool-use", correlation_id=correlation_id, output=output)


@router.post("/stop-reasons", response_model=TaskResponse)
def stop_reasons(body: PromptRequest, request: Request) -> TaskResponse:
    correlation_id = request.state.correlation_id
    output = claude_service.stop_reasons(body.prompt, body.timeout, correlation_id)
    return TaskResponse(task="stop-reasons", correlation_id=correlation_id, output=output)


@router.post("/long-context", response_model=LongContextResponse)
def long_context(body: LongContextRequest, request: Request) -> LongContextResponse:
    correlation_id = request.state.correlation_id
    result = claude_service.long_context(
        body.target_tokens, body.token_budget, body.timeout, correlation_id
    )
    return LongContextResponse(task="long-context", correlation_id=correlation_id, result=result)


@router.post("/cross-vendor", response_model=CrossVendorResponse)
def cross_vendor(body: CrossVendorRequest, request: Request) -> CrossVendorResponse:
    correlation_id = request.state.correlation_id
    results, summary = comparison_service.compare(body.timeout, correlation_id)
    return CrossVendorResponse(
        task="cross-vendor",
        correlation_id=correlation_id,
        summary=summary,
        results=results,
    )
