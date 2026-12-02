from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from token_calculate.models import (
    CircuitBreakerStatus,
    ContextAlertLevel,
    SessionSettings,
    StepRecord,
    ToolCallSignature,
)


def canonicalize_tool_signature(name: str, arguments: Any) -> ToolCallSignature:
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
            canonical_args = json.dumps(parsed, sort_keys=True, ensure_ascii=False)
        except ValueError:
            canonical_args = arguments.strip()
    else:
        canonical_args = json.dumps(arguments, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical_args.encode("utf-8")).hexdigest()[:16]
    return ToolCallSignature(name=name.strip() or "unknown_tool", arguments_hash=digest)


def count_consecutive_identical_tool_calls(
    current_signatures: tuple[ToolCallSignature, ...],
    history: tuple[StepRecord, ...],
) -> int:
    if not current_signatures:
        return 0

    last_sig = current_signatures[-1]
    streak = 0
    for sig in reversed(current_signatures):
        if sig == last_sig:
            streak += 1
        else:
            return streak

    for step in reversed(history):
        if not step.tool_signatures:
            break
        for sig in reversed(step.tool_signatures):
            if sig == last_sig:
                streak += 1
            else:
                return streak
    return streak


def compute_thinking_to_output_ratio(reasoning_tokens: int, output_tokens: int) -> float:
    if reasoning_tokens <= 0:
        return 0.0
    return round(reasoning_tokens / max(output_tokens, 1), 2)


def evaluate_circuit_breaker(
    settings: SessionSettings,
    reasoning_tokens: int,
    output_tokens: int,
    current_signatures: tuple[ToolCallSignature, ...],
    history: tuple[StepRecord, ...],
    projected_total_session_cost_usd: float,
) -> CircuitBreakerStatus:
    reasons: list[str] = []

    if reasoning_tokens > settings.max_reasoning_tokens:
        reasons.append(
            f"Reasoning tokens ({reasoning_tokens}) exceeded limit "
            f"({settings.max_reasoning_tokens})"
        )

    consecutive_tools = count_consecutive_identical_tool_calls(current_signatures, history)
    if consecutive_tools >= settings.max_identical_tool_calls:
        reasons.append(
            f"Repeated identical tool call ({consecutive_tools}x >= "
            f"{settings.max_identical_tool_calls}x)"
        )

    if (
        settings.budget_limit_usd > 0
        and projected_total_session_cost_usd > settings.budget_limit_usd
    ):
        reasons.append(
            f"Session cost (${projected_total_session_cost_usd:.4f}) exceeded budget "
            f"(${settings.budget_limit_usd:.4f})"
        )

    ratio = compute_thinking_to_output_ratio(reasoning_tokens, output_tokens)
    water_warning = reasoning_tokens > 0 and ratio > settings.max_thinking_to_output_ratio

    recommendation: str | None = None
    if water_warning and consecutive_tools >= settings.max_identical_tool_calls:
        recommendation = (
            f"Thinking-to-Output ratio is {ratio}x and agent is looping on tools. "
            "Break loop, lower reasoning_effort, or switch to a deterministic non-reasoning model."
        )
    elif water_warning:
        recommendation = (
            f"High Thinking-to-Output ratio ({ratio}x > {settings.max_thinking_to_output_ratio}x). "
            "Consider lowering reasoning_effort or switching to a lighter model."
        )
    elif consecutive_tools >= settings.max_identical_tool_calls:
        recommendation = (
            "Agent repeated identical tool calls. Inspect tool response or inject guidance."
        )

    triggered = len(reasons) > 0
    action_taken = settings.circuit_breaker_action.value if triggered else "pass"

    return CircuitBreakerStatus(
        triggered=triggered,
        action_taken=action_taken,
        reasons=tuple(reasons),
        thinking_to_output_ratio=ratio,
        water_index_warning=water_warning,
        recommendation=recommendation,
        consecutive_identical_tool_calls=consecutive_tools,
    )


def compute_context_alert(
    total_tokens: int,
    context_window: int,
    warning_threshold_pct: float = 70.0,
    critical_threshold_pct: float = 80.0,
) -> tuple[float, int, ContextAlertLevel]:
    utilization = round((total_tokens / max(context_window, 1)) * 100.0, 2)
    remaining = context_window - total_tokens
    if utilization >= critical_threshold_pct:
        level = ContextAlertLevel.CRITICAL
    elif utilization >= warning_threshold_pct:
        level = ContextAlertLevel.WARNING
    else:
        level = ContextAlertLevel.OK
    return (utilization, remaining, level)


def estimate_remaining_requests(
    remaining_budget_usd: float,
    latest_cost_usd: float,
    history_costs: tuple[float, ...],
) -> int | None:
    if remaining_budget_usd <= 0:
        return 0
    non_zero_costs = [c for c in history_costs if c > 0]
    if latest_cost_usd > 0:
        non_zero_costs.append(latest_cost_usd)
    if not non_zero_costs:
        return None
    avg_cost = sum(non_zero_costs) / len(non_zero_costs)
    if avg_cost <= 0:
        return None
    return max(0, math.floor(remaining_budget_usd / avg_cost))
