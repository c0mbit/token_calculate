from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from token_calculate.config import AppConfig
from token_calculate.exporter import (
    build_session_receipt,
    export_receipt_json,
    export_receipt_markdown,
)
from token_calculate.models import (
    CompressionMode,
    ContextAlertLevel,
    ProviderName,
    SessionSettingsUpdate,
    StepRecord,
)
from token_calculate.storage import SQLiteStorage


@pytest.mark.unit
def test_sqlite_storage_enforces_privacy_mode_and_exports_receipts(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    config = AppConfig(db_path=db_path, privacy_mode=True)
    storage = SQLiteStorage(db_path, config)

    step = StepRecord(
        step_id="step01",
        session_id="sec-session",
        created_at=datetime.now(UTC),
        provider=ProviderName.ANTHROPIC,
        model_id="claude-sonnet-4-5",
        compression_mode=CompressionMode.SAFE_MINIFY,
        original_input_tokens=500,
        input_tokens=450,
        reasoning_tokens=300,
        output_tokens=100,
        total_tokens=850,
        cost_usd=0.0075,
        saved_tokens=50,
        saved_usd=0.00015,
        thinking_to_output_ratio=3.0,
        context_utilization_pct=0.43,
        context_alert_level=ContextAlertLevel.OK,
        circuit_breaker_triggered=False,
        circuit_breaker_action="pass",
        request_hash="abc123",
        response_hash="def456",
        request_preview="sensitive user prompt",
        response_preview="sensitive model answer",
    )

    stored = storage.record_step(step)
    assert stored.request_preview is None
    assert stored.response_preview is None

    summary = storage.get_session_summary("sec-session")
    assert summary.total_steps == 1
    assert summary.total_saved_tokens == 50
    assert summary.remaining_budget_usd == pytest.approx(4.9925)

    receipt = build_session_receipt(summary, storage.list_steps("sec-session"))
    json_out = export_receipt_json(receipt)
    md_out = export_receipt_markdown(receipt)

    parsed = json.loads(json_out)
    assert parsed["summary"]["session_id"] == "sec-session"
    assert parsed["steps"][0]["request_preview"] is None
    assert "Token Calculate — Session Receipt" in md_out
    assert "Saved by Compressor" in md_out

    updated = storage.update_settings(
        "sec-session",
        SessionSettingsUpdate(budget_limit_usd=10.0, privacy_mode=False),
    )
    assert updated.budget_limit_usd == 10.0
    assert updated.privacy_mode is False
