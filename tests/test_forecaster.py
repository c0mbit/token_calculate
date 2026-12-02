from __future__ import annotations

from datetime import UTC, datetime

import pytest

from token_calculate.forecaster import build_what_if_matrix, forecast_corridor
from token_calculate.models import (
    CompressionMode,
    ContextAlertLevel,
    ProviderName,
    StepRecord,
)
from token_calculate.pricing import DEFAULT_MODEL_PRICING, PricingCatalog


def _make_step(model_id: str, reasoning: int, output: int) -> StepRecord:
    return StepRecord(
        step_id=f"s_{reasoning}_{output}",
        session_id="default",
        created_at=datetime.now(UTC),
        provider=ProviderName.OPENAI,
        model_id=model_id,
        compression_mode=CompressionMode.SAFE_MINIFY,
        original_input_tokens=1000,
        input_tokens=900,
        reasoning_tokens=reasoning,
        output_tokens=output,
        total_tokens=900 + reasoning + output,
        cost_usd=0.01,
        saved_tokens=100,
        saved_usd=0.0001,
        thinking_to_output_ratio=round(reasoning / max(output, 1), 2),
        context_utilization_pct=1.0,
        context_alert_level=ContextAlertLevel.OK,
        circuit_breaker_triggered=False,
        circuit_breaker_action="pass",
        request_hash="req",
        response_hash="res",
    )


@pytest.mark.unit
def test_forecast_corridor_cold_start_handles_reasoning_and_non_reasoning() -> None:
    catalog = PricingCatalog(DEFAULT_MODEL_PRICING)
    o3 = catalog.get_model("o3-mini", ProviderName.OPENAI)
    gpt4o = catalog.get_model("gpt-4o", ProviderName.OPENAI)

    corridor_o3 = forecast_corridor(2000, o3, catalog, ())
    corridor_4o = forecast_corridor(2000, gpt4o, catalog, ())

    assert corridor_o3.is_cold_start is True
    assert corridor_o3.min_reasoning_tokens <= corridor_o3.expected_reasoning_tokens
    assert corridor_o3.expected_reasoning_tokens <= corridor_o3.high_reasoning_tokens
    assert corridor_4o.expected_reasoning_tokens == 0
    assert corridor_o3.min_total_cost_usd <= corridor_o3.expected_total_cost_usd


@pytest.mark.unit
def test_forecast_corridor_uses_session_history_quantiles() -> None:
    catalog = PricingCatalog(DEFAULT_MODEL_PRICING)
    o3 = catalog.get_model("o3-mini", ProviderName.OPENAI)
    history = (
        _make_step("o3-mini", 400, 100),
        _make_step("o3-mini", 800, 200),
        _make_step("o3-mini", 2000, 500),
    )

    corridor = forecast_corridor(1000, o3, catalog, history)

    assert corridor.is_cold_start is False
    assert corridor.sample_size == 3
    assert corridor.expected_reasoning_tokens == 800
    assert corridor.expected_output_tokens == 200


@pytest.mark.unit
def test_build_what_if_matrix_detects_context_overflow() -> None:
    catalog = PricingCatalog(DEFAULT_MODEL_PRICING)
    o3 = catalog.get_model("o3-mini", ProviderName.OPENAI)
    corridor = forecast_corridor(150000, o3, catalog, ())
    candidates = catalog.get_what_if_models()

    matrix = build_what_if_matrix(150000, corridor, candidates, catalog)

    by_id = {item.model_id: item for item in matrix}
    assert by_id["gpt-4o"].fits_context is False
    assert by_id["gemini-2.5-pro"].fits_context is True
    assert len(matrix) == 4
