from __future__ import annotations

import json
from datetime import UTC, datetime

from token_calculate.models import SessionReceipt, SessionSummary, StepRecord


def build_session_receipt(
    summary: SessionSummary,
    steps: tuple[StepRecord, ...],
) -> SessionReceipt:
    return SessionReceipt(
        generated_at=datetime.now(UTC),
        summary=summary,
        steps=steps,
    )


def export_receipt_json(receipt: SessionReceipt) -> str:
    return json.dumps(receipt.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n"


def export_receipt_markdown(receipt: SessionReceipt) -> str:
    s = receipt.summary
    remaining_req_str = (
        f"~{s.estimated_remaining_requests}"
        if s.estimated_remaining_requests is not None
        else "N/A"
    )
    lines = [
        f"# Token Calculate — Session Receipt (`{s.session_id}`)",
        "",
        f"- **Generated:** {receipt.generated_at.isoformat()}",
        f"- **Steps:** {s.total_steps}",
        f"- **Privacy Mode:** {'Enabled (hashes only)' if s.settings.privacy_mode else 'Disabled'}",
        f"- **Compression Mode:** `{s.settings.compression_mode.value}`",
        f"- **Circuit Breaker Policy:** `{s.settings.circuit_breaker_action.value}`",
        "",
        "## Financial & Token Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Input Tokens | {s.total_input_tokens:,} |",
        f"| Reasoning Tokens | {s.total_reasoning_tokens:,} |",
        f"| Output Tokens | {s.total_output_tokens:,} |",
        f"| Total Tokens | {s.total_tokens:,} |",
        f"| Total Spend | ${s.total_cost_usd:.6f} |",
        f"| Budget Limit | ${s.settings.budget_limit_usd:.4f} |",
        f"| Remaining Budget | ${s.remaining_budget_usd:.6f} |",
        f"| Est. Remaining Requests | {remaining_req_str} |",
        f"| Saved by Compressor | {s.total_saved_tokens:,} tokens (${s.total_saved_usd:.6f}) |",
        f"| Avg Water Index (Thinking/Output) | {s.avg_thinking_to_output_ratio:.2f}x |",
        f"| Latest Context Utilization | {s.latest_context_utilization_pct:.2f}% "
        f"({s.latest_context_alert_level.value}) |",
        f"| Circuit Breaker Triggers | {s.circuit_breaker_triggers} |",
        "",
        "## Step Breakdown",
        "",
    ]

    if not receipt.steps:
        lines.append("_No requests recorded in this session yet._")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| # | Time (UTC) | Provider / Model | In | Think | Out | Saved | Cost | Water | "
            "Context | CB |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )

    for idx, step in enumerate(receipt.steps, start=1):
        cb_label = step.circuit_breaker_action if step.circuit_breaker_triggered else "ok"
        lines.append(
            f"| {idx} | {step.created_at.strftime('%H:%M:%S')} | "
            f"`{step.provider.value}/{step.model_id}` | "
            f"{step.input_tokens:,} | {step.reasoning_tokens:,} | {step.output_tokens:,} | "
            f"{step.saved_tokens:,} | ${step.cost_usd:.6f} | "
            f"{step.thinking_to_output_ratio:.2f}x | {step.context_utilization_pct:.1f}% | "
            f"{cb_label} |"
        )

    return "\n".join(lines) + "\n"
