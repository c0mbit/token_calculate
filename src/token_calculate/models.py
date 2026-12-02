from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ProviderName(StrEnum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"


class CompressionMode(StrEnum):
    OFF = "off"
    SAFE_MINIFY = "safe-minify"
    AGGRESSIVE = "aggressive"


class CircuitBreakerAction(StrEnum):
    WARN = "warn"
    BLOCK = "block"


class ContextAlertLevel(StrEnum):
    OK = "ok"
    WARNING = "warning"
    CRITICAL = "critical"


class TokenizerStrategy(StrEnum):
    TIKTOKEN_O200K = "tiktoken_o200k"
    TIKTOKEN_CL100K = "tiktoken_cl100k"
    ANTHROPIC_CALIBRATED = "anthropic_calibrated"
    GEMINI_CALIBRATED = "gemini_calibrated"


class ModelPricing(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str = Field(min_length=1, max_length=128)
    provider: ProviderName
    display_name: str = Field(min_length=1, max_length=128)
    context_window: int = Field(gt=0)
    max_output_tokens: int = Field(gt=0)
    input_cost_per_million: float = Field(ge=0.0)
    output_cost_per_million: float = Field(ge=0.0)
    reasoning_cost_per_million: float = Field(ge=0.0)
    cached_input_cost_per_million: float = Field(default=0.0, ge=0.0)
    supports_reasoning: bool = Field(default=False)
    tokenizer_strategy: TokenizerStrategy = Field(default=TokenizerStrategy.TIKTOKEN_O200K)
    default_what_if: bool = Field(default=False)
    aliases: tuple[str, ...] = Field(default=())


class PricingCatalogDocument(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    models: tuple[ModelPricing, ...] = Field(min_length=1)


class ComponentTokenBreakdown(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    system_prompt: int = Field(default=0, ge=0)
    conversation_history: int = Field(default=0, ge=0)
    tool_schemas: int = Field(default=0, ge=0)
    attached_files: int = Field(default=0, ge=0)
    other: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    system_prompt_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    conversation_history_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    tool_schemas_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    attached_files_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    other_pct: float = Field(default=0.0, ge=0.0, le=100.0)


class ForecastCorridor(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    min_reasoning_tokens: int = Field(ge=0)
    expected_reasoning_tokens: int = Field(ge=0)
    high_reasoning_tokens: int = Field(ge=0)
    min_output_tokens: int = Field(ge=0)
    expected_output_tokens: int = Field(ge=0)
    high_output_tokens: int = Field(ge=0)
    min_total_cost_usd: float = Field(ge=0.0)
    expected_total_cost_usd: float = Field(ge=0.0)
    high_total_cost_usd: float = Field(ge=0.0)
    sample_size: int = Field(ge=0)
    is_cold_start: bool


class WhatIfModelComparison(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str
    provider: ProviderName
    display_name: str
    context_window: int = Field(gt=0)
    input_tokens: int = Field(ge=0)
    expected_reasoning_tokens: int = Field(ge=0)
    expected_output_tokens: int = Field(ge=0)
    projected_total_tokens: int = Field(ge=0)
    context_utilization_pct: float = Field(ge=0.0)
    remaining_context_tokens: int
    fits_context: bool
    estimated_cost_usd: float = Field(ge=0.0)


class CompressionResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: CompressionMode
    original_input_tokens: int = Field(ge=0)
    compressed_input_tokens: int = Field(ge=0)
    saved_tokens: int = Field(ge=0)
    saved_usd: float = Field(ge=0.0)
    compressed_payload: dict[str, Any]


class ToolCallSignature(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=256)
    arguments_hash: str = Field(min_length=1, max_length=128)


class CircuitBreakerStatus(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    triggered: bool
    action_taken: str
    reasons: tuple[str, ...] = Field(default=())
    thinking_to_output_ratio: float = Field(ge=0.0)
    water_index_warning: bool = Field(default=False)
    recommendation: str | None = Field(default=None)
    consecutive_identical_tool_calls: int = Field(default=0, ge=0)


class DryRunRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str = Field(default="default", min_length=1, max_length=128)
    provider: ProviderName = Field(default=ProviderName.OPENAI)
    model_id: str = Field(default="o3-mini", min_length=1, max_length=128)
    payload: dict[str, Any]
    compression_mode: CompressionMode | None = Field(default=None)
    what_if_models: tuple[str, ...] | None = Field(default=None, max_length=8)


class DryRunResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    provider: ProviderName
    model_id: str
    original_breakdown: ComponentTokenBreakdown
    compressed_breakdown: ComponentTokenBreakdown
    compression_mode: CompressionMode
    saved_tokens: int = Field(ge=0)
    saved_usd: float = Field(ge=0.0)
    forecast: ForecastCorridor
    what_if: tuple[WhatIfModelComparison, ...]
    context_utilization_pct: float = Field(ge=0.0)
    context_alert_level: ContextAlertLevel
    remaining_context_tokens: int
    budget_warning: str | None = Field(default=None)


class PostResponseReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    step_id: str
    session_id: str
    provider: ProviderName
    model_id: str
    input_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    saved_tokens: int = Field(ge=0)
    saved_usd: float = Field(ge=0.0)
    remaining_budget_usd: float
    estimated_remaining_requests: int | None
    context_utilization_pct: float = Field(ge=0.0)
    remaining_context_tokens: int
    context_alert_level: ContextAlertLevel
    thinking_to_output_ratio: float = Field(ge=0.0)
    circuit_breaker: CircuitBreakerStatus


class SessionSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str = Field(min_length=1, max_length=128)
    budget_limit_usd: float = Field(ge=0.0)
    compression_mode: CompressionMode
    circuit_breaker_action: CircuitBreakerAction
    max_reasoning_tokens: int = Field(ge=1)
    max_identical_tool_calls: int = Field(ge=2, le=50)
    max_thinking_to_output_ratio: float = Field(ge=0.5, le=100.0)
    privacy_mode: bool


class SessionSettingsUpdate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    budget_limit_usd: float | None = Field(default=None, ge=0.0)
    compression_mode: CompressionMode | None = Field(default=None)
    circuit_breaker_action: CircuitBreakerAction | None = Field(default=None)
    max_reasoning_tokens: int | None = Field(default=None, ge=1)
    max_identical_tool_calls: int | None = Field(default=None, ge=2, le=50)
    max_thinking_to_output_ratio: float | None = Field(default=None, ge=0.5, le=100.0)
    privacy_mode: bool | None = Field(default=None)


class StepRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    step_id: str
    session_id: str
    created_at: datetime
    provider: ProviderName
    model_id: str
    compression_mode: CompressionMode
    original_input_tokens: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0.0)
    saved_tokens: int = Field(ge=0)
    saved_usd: float = Field(ge=0.0)
    thinking_to_output_ratio: float = Field(ge=0.0)
    context_utilization_pct: float = Field(ge=0.0)
    context_alert_level: ContextAlertLevel
    circuit_breaker_triggered: bool
    circuit_breaker_action: str
    circuit_breaker_reasons: tuple[str, ...] = Field(default=())
    tool_signatures: tuple[ToolCallSignature, ...] = Field(default=())
    request_hash: str
    response_hash: str
    request_preview: str | None = Field(default=None)
    response_preview: str | None = Field(default=None)


class SessionSummary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    settings: SessionSettings
    total_steps: int = Field(ge=0)
    total_input_tokens: int = Field(ge=0)
    total_reasoning_tokens: int = Field(ge=0)
    total_output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    total_cost_usd: float = Field(ge=0.0)
    total_saved_tokens: int = Field(ge=0)
    total_saved_usd: float = Field(ge=0.0)
    remaining_budget_usd: float
    estimated_remaining_requests: int | None
    avg_thinking_to_output_ratio: float = Field(ge=0.0)
    circuit_breaker_triggers: int = Field(ge=0)
    latest_context_utilization_pct: float = Field(ge=0.0)
    latest_context_alert_level: ContextAlertLevel


class SessionReceipt(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    generated_at: datetime
    summary: SessionSummary
    steps: tuple[StepRecord, ...]
