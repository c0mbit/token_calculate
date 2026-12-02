from __future__ import annotations

import math

from token_calculate.models import (
    ForecastCorridor,
    ModelPricing,
    StepRecord,
    WhatIfModelComparison,
)
from token_calculate.pricing import PricingCatalog


def _quantile(sorted_values: list[int], q: float) -> int:
    if not sorted_values:
        return 0
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return sorted_values[lower]
    fraction = pos - lower
    interpolated = sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction
    return round(interpolated)


def _clamp_tokens(value: int, maximum: int) -> int:
    return max(0, min(value, maximum))


def forecast_corridor(
    input_tokens: int,
    model: ModelPricing,
    pricing_catalog: PricingCatalog,
    history: tuple[StepRecord, ...],
) -> ForecastCorridor:
    same_model_steps = [step for step in history if step.model_id == model.model_id]
    relevant_steps = same_model_steps if len(same_model_steps) >= 2 else list(history)

    if relevant_steps:
        outputs = sorted(step.output_tokens for step in relevant_steps)
        reasonings = sorted(step.reasoning_tokens for step in relevant_steps)

        min_out = _clamp_tokens(_quantile(outputs, 0.1), model.max_output_tokens)
        exp_out = _clamp_tokens(_quantile(outputs, 0.5), model.max_output_tokens)
        high_out = _clamp_tokens(_quantile(outputs, 0.9), model.max_output_tokens)

        if model.supports_reasoning:
            min_reas = _clamp_tokens(_quantile(reasonings, 0.1), model.max_output_tokens)
            exp_reas = _clamp_tokens(_quantile(reasonings, 0.5), model.max_output_tokens)
            high_reas = _clamp_tokens(_quantile(reasonings, 0.9), model.max_output_tokens)
        else:
            min_reas = 0
            exp_reas = 0
            high_reas = 0

        is_cold_start = False
        sample_size = len(relevant_steps)
    else:
        min_out = _clamp_tokens(max(64, int(input_tokens * 0.08)), model.max_output_tokens)
        exp_out = _clamp_tokens(max(256, int(input_tokens * 0.25)), model.max_output_tokens)
        high_out = _clamp_tokens(max(768, int(input_tokens * 0.60)), model.max_output_tokens)

        if model.supports_reasoning:
            min_reas = _clamp_tokens(max(128, int(input_tokens * 0.15)), model.max_output_tokens)
            exp_reas = _clamp_tokens(max(512, int(input_tokens * 0.45)), model.max_output_tokens)
            high_reas = _clamp_tokens(max(1536, int(input_tokens * 1.10)), model.max_output_tokens)
        else:
            min_reas = 0
            exp_reas = 0
            high_reas = 0

        is_cold_start = True
        sample_size = 0

    min_cost = pricing_catalog.calculate_cost_usd(model, input_tokens, min_reas, min_out)
    exp_cost = pricing_catalog.calculate_cost_usd(model, input_tokens, exp_reas, exp_out)
    high_cost = pricing_catalog.calculate_cost_usd(model, input_tokens, high_reas, high_out)

    return ForecastCorridor(
        min_reasoning_tokens=min_reas,
        expected_reasoning_tokens=exp_reas,
        high_reasoning_tokens=high_reas,
        min_output_tokens=min_out,
        expected_output_tokens=exp_out,
        high_output_tokens=high_out,
        min_total_cost_usd=min_cost,
        expected_total_cost_usd=exp_cost,
        high_total_cost_usd=high_cost,
        sample_size=sample_size,
        is_cold_start=is_cold_start,
    )


def build_what_if_matrix(
    input_tokens: int,
    forecast: ForecastCorridor,
    candidate_models: tuple[ModelPricing, ...],
    pricing_catalog: PricingCatalog,
) -> tuple[WhatIfModelComparison, ...]:
    comparisons: list[WhatIfModelComparison] = []
    for candidate in candidate_models:
        exp_reasoning = (
            min(forecast.expected_reasoning_tokens, candidate.max_output_tokens)
            if candidate.supports_reasoning
            else 0
        )
        exp_output = min(forecast.expected_output_tokens, candidate.max_output_tokens)
        projected_total = input_tokens + exp_reasoning + exp_output
        utilization = round((projected_total / candidate.context_window) * 100.0, 2)
        remaining = candidate.context_window - projected_total
        cost_usd = pricing_catalog.calculate_cost_usd(
            candidate, input_tokens, exp_reasoning, exp_output
        )
        comparisons.append(
            WhatIfModelComparison(
                model_id=candidate.model_id,
                provider=candidate.provider,
                display_name=candidate.display_name,
                context_window=candidate.context_window,
                input_tokens=input_tokens,
                expected_reasoning_tokens=exp_reasoning,
                expected_output_tokens=exp_output,
                projected_total_tokens=projected_total,
                context_utilization_pct=utilization,
                remaining_context_tokens=remaining,
                fits_context=remaining >= 0,
                estimated_cost_usd=cost_usd,
            )
        )
    return tuple(comparisons)
