"""Validated API request and response schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PromptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=12_000)
    timeout: float | None = Field(default=None, gt=0, le=120)


class LongContextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_tokens: Literal[10_000, 50_000, 100_000] = 10_000
    token_budget: int = Field(default=110_000, ge=10_000, le=110_000)
    timeout: float | None = Field(default=None, gt=0, le=120)

    @model_validator(mode="after")
    def ensure_target_fits_budget(self) -> LongContextRequest:
        if self.target_tokens > self.token_budget:
            raise ValueError("target_tokens must not exceed token_budget.")
        return self


class CrossVendorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timeout: float | None = Field(default=None, gt=0, le=120)


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    providers_configured: dict[str, bool]


class TaskResponse(BaseModel):
    task: str
    correlation_id: str
    output: str


class LongContextResponse(BaseModel):
    task: str
    correlation_id: str
    result: dict[str, Any]


class CrossVendorResponse(BaseModel):
    task: str
    correlation_id: str
    summary: dict[str, Any]
    results: list[dict[str, Any]]


class ErrorDetail(BaseModel):
    code: str
    message: str
    correlation_id: str


class ErrorResponse(BaseModel):
    error: ErrorDetail
