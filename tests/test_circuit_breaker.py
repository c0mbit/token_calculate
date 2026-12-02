from __future__ import annotations

from datetime import UTC, datetime

import pytest

from token_calculate.circuit_breaker import (
    canonicalize_tool_signature,
    compute_context_alert,
    estimate_remaining_requests,
    evaluate_circuit_breaker,
)
from token_calculate.models import (
    CircuitBreakerAction,
    CompressionMode,
    ContextAlertLevel,
    ProviderName,
    SessionSettings,
    StepRecord,
)


def _settings(action: CircuitBreakerAction = CircuitBreakerAction.WARN) -> SessionSettings:
    return SessionSettings(
        session_id="default",
        budget_limit_usd=1.0,
        compression_mode=CompressionMode.SAFE_MINIFY,
        circuit_breaker_action=action,
        max_reasoning_tokens=5000,
        max_identical_tool_calls=3,
        max_thinking_to_output_ratio=6.0,
        privacy_mode=False,
    )


@pytest.mark.unit
def test_evaluate_circuit_breaker_detects_tool_loop_across_history() -> None:
    sig = canonicalize_tool_signature("read_file", '{"b": 2, "a": 1}')
    sig_reordered = canonicalize_tool_signature("read_file", {"a": 1, "b": 2})
    assert sig == sig_reordered

    step = StepRecord(
        step_id="s1",
        session_id="default",
        created_at=datetime.now(UTC),
        provider=ProviderName.OPENAI,
        model_id="o3-mini",
        compression_mode=CompressionMode.SAFE_MINIFY,
        original_input_tokens=100,
        input_tokens=100,
        reasoning_tokens=100,
        output_tokens=50,
        total_tokens=250,
        cost_usd=0.01,
        saved_tokens=0,
        saved_usd=0.0,
        thinking_to_output_ratio=2.0,
        context_utilization_pct=1.0,
        context_alert_level=ContextAlertLevel.OK,
        circuit_breaker_triggered=False,
        circuit_breaker_action="pass",
        tool_signatures=(sig, sig),
        request_hash="r",
        response_hash="o",
    )

    status = evaluate_circuit_breaker(
        settings=_settings(CircuitBreakerAction.BLOCK),
        reasoning_tokens=400,
        output_tokens=50,
        current_signatures=(sig_reordered,),
        history=(step,),
        projected_total_session_cost_usd=0.02,
    )

    assert status.triggered is True
    assert status.action_taken == "block"
    assert status.consecutive_identical_tool_calls == 3
    assert any("Repeated identical tool call" in r for r in status.reasons)


@pytest.mark.unit
def test_evaluate_circuit_breaker_flags_high_water_index_and_reasoning_limit() -> None:
    status = evaluate_circuit_breaker(
        settings=_settings(CircuitBreakerAction.WARN),
        reasoning_tokens=6000,
        output_tokens=100,
        current_signatures=(),
        history=(),
        projected_total_session_cost_usd=1.25,
    )

    assert status.triggered is True
    assert status.action_taken == "warn"
    assert status.thinking_to_output_ratio == 60.0
    assert status.water_index_warning is True
    assert status.recommendation is not None
    assert "reasoning_effort" in status.recommendation
    assert len(status.reasons) == 2


@pytest.mark.unit
def test_context_alert_thresholds_and_remaining_requests() -> None:
    pct_ok, rem_ok, lvl_ok = compute_context_alert(500, 1000)
    pct_warn, _rem_warn, lvl_warn = compute_context_alert(720, 1000)
    pct_crit, _rem_crit, lvl_crit = compute_context_alert(850, 1000)

    assert pct_ok == 50.0 and rem_ok == 500 and lvl_ok == ContextAlertLevel.OK
    assert pct_warn == 72.0 and lvl_warn == ContextAlertLevel.WARNING
    assert pct_crit == 85.0 and lvl_crit == ContextAlertLevel.CRITICAL
    assert estimate_remaining_requests(0.50, 0.10, (0.10,)) == 5
    assert estimate_remaining_requests(0.0, 0.10, ()) == 0
    assert estimate_remaining_requests(1.0, 0.0, ()) is None
