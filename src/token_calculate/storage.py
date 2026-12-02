from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from token_calculate.circuit_breaker import estimate_remaining_requests
from token_calculate.config import AppConfig
from token_calculate.models import (
    CircuitBreakerAction,
    CompressionMode,
    ContextAlertLevel,
    ProviderName,
    SessionSettings,
    SessionSettingsUpdate,
    SessionSummary,
    StepRecord,
    ToolCallSignature,
)


class SQLiteStorage:
    def __init__(self, db_path: Path, config: AppConfig) -> None:
        self._db_path = db_path
        self._config = config
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def _init_schema(self) -> None:
        if self._db_path.parent and not self._db_path.parent.exists():
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    budget_limit_usd REAL NOT NULL,
                    compression_mode TEXT NOT NULL,
                    circuit_breaker_action TEXT NOT NULL,
                    max_reasoning_tokens INTEGER NOT NULL,
                    max_identical_tool_calls INTEGER NOT NULL,
                    max_thinking_to_output_ratio REAL NOT NULL,
                    privacy_mode INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS steps (
                    step_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    compression_mode TEXT NOT NULL,
                    original_input_tokens INTEGER NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    reasoning_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    total_tokens INTEGER NOT NULL,
                    cost_usd REAL NOT NULL,
                    saved_tokens INTEGER NOT NULL,
                    saved_usd REAL NOT NULL,
                    thinking_to_output_ratio REAL NOT NULL,
                    context_utilization_pct REAL NOT NULL,
                    context_alert_level TEXT NOT NULL,
                    circuit_breaker_triggered INTEGER NOT NULL,
                    circuit_breaker_action TEXT NOT NULL,
                    circuit_breaker_reasons_json TEXT NOT NULL,
                    tool_signatures_json TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    response_hash TEXT NOT NULL,
                    request_preview TEXT,
                    response_preview TEXT,
                    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_steps_session_created
                ON steps(session_id, created_at);
                """
            )

    def _default_settings(self, session_id: str) -> SessionSettings:
        return SessionSettings(
            session_id=session_id,
            budget_limit_usd=self._config.default_session_budget_usd,
            compression_mode=self._config.default_compression_mode,
            circuit_breaker_action=self._config.default_circuit_breaker_action,
            max_reasoning_tokens=self._config.max_reasoning_tokens,
            max_identical_tool_calls=self._config.max_identical_tool_calls,
            max_thinking_to_output_ratio=self._config.max_thinking_to_output_ratio,
            privacy_mode=self._config.privacy_mode,
        )

    def get_or_create_settings(self, session_id: str) -> SessionSettings:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is not None:
                return self._row_to_settings(row)

            defaults = self._default_settings(session_id)
            now_iso = datetime.now(UTC).isoformat()
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, budget_limit_usd, compression_mode, circuit_breaker_action,
                    max_reasoning_tokens, max_identical_tool_calls, max_thinking_to_output_ratio,
                    privacy_mode, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    defaults.session_id,
                    defaults.budget_limit_usd,
                    defaults.compression_mode.value,
                    defaults.circuit_breaker_action.value,
                    defaults.max_reasoning_tokens,
                    defaults.max_identical_tool_calls,
                    defaults.max_thinking_to_output_ratio,
                    1 if defaults.privacy_mode else 0,
                    now_iso,
                ),
            )
            return defaults

    def update_settings(
        self,
        session_id: str,
        patch: SessionSettingsUpdate,
    ) -> SessionSettings:
        with self._lock, self._connect() as conn:
            current = self.get_or_create_settings(session_id)
            updates = patch.model_dump(exclude_none=True)
            updated = current.model_copy(update=updates)
            now_iso = datetime.now(UTC).isoformat()
            conn.execute(
                """
                UPDATE sessions
                SET budget_limit_usd = ?,
                    compression_mode = ?,
                    circuit_breaker_action = ?,
                    max_reasoning_tokens = ?,
                    max_identical_tool_calls = ?,
                    max_thinking_to_output_ratio = ?,
                    privacy_mode = ?,
                    updated_at = ?
                WHERE session_id = ?
                """,
                (
                    updated.budget_limit_usd,
                    updated.compression_mode.value,
                    updated.circuit_breaker_action.value,
                    updated.max_reasoning_tokens,
                    updated.max_identical_tool_calls,
                    updated.max_thinking_to_output_ratio,
                    1 if updated.privacy_mode else 0,
                    now_iso,
                    session_id,
                ),
            )
            return updated

    def record_step(self, step: StepRecord) -> StepRecord:
        with self._lock, self._connect() as conn:
            settings = self.get_or_create_settings(step.session_id)
            sanitized_step = (
                step.model_copy(update={"request_preview": None, "response_preview": None})
                if settings.privacy_mode
                else step
            )
            conn.execute(
                """
                INSERT INTO steps (
                    step_id, session_id, created_at, provider, model_id, compression_mode,
                    original_input_tokens, input_tokens, reasoning_tokens, output_tokens,
                    total_tokens, cost_usd, saved_tokens, saved_usd,
                    thinking_to_output_ratio, context_utilization_pct, context_alert_level,
                    circuit_breaker_triggered, circuit_breaker_action,
                    circuit_breaker_reasons_json, tool_signatures_json,
                    request_hash, response_hash, request_preview, response_preview
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitized_step.step_id,
                    sanitized_step.session_id,
                    sanitized_step.created_at.isoformat(),
                    sanitized_step.provider.value,
                    sanitized_step.model_id,
                    sanitized_step.compression_mode.value,
                    sanitized_step.original_input_tokens,
                    sanitized_step.input_tokens,
                    sanitized_step.reasoning_tokens,
                    sanitized_step.output_tokens,
                    sanitized_step.total_tokens,
                    sanitized_step.cost_usd,
                    sanitized_step.saved_tokens,
                    sanitized_step.saved_usd,
                    sanitized_step.thinking_to_output_ratio,
                    sanitized_step.context_utilization_pct,
                    sanitized_step.context_alert_level.value,
                    1 if sanitized_step.circuit_breaker_triggered else 0,
                    sanitized_step.circuit_breaker_action,
                    json.dumps(list(sanitized_step.circuit_breaker_reasons)),
                    json.dumps(
                        [sig.model_dump(mode="json") for sig in sanitized_step.tool_signatures]
                    ),
                    sanitized_step.request_hash,
                    sanitized_step.response_hash,
                    sanitized_step.request_preview,
                    sanitized_step.response_preview,
                ),
            )
            return sanitized_step

    def list_steps(self, session_id: str) -> tuple[StepRecord, ...]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM steps WHERE session_id = ? ORDER BY created_at ASC",
                (session_id,),
            ).fetchall()
            return tuple(self._row_to_step(row) for row in rows)

    def list_session_ids(self) -> tuple[str, ...]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT session_id FROM sessions ORDER BY updated_at DESC"
            ).fetchall()
            return tuple(str(row["session_id"]) for row in rows)

    def clear_session(self, session_id: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM steps WHERE session_id = ?", (session_id,))

    def get_session_summary(self, session_id: str) -> SessionSummary:
        settings = self.get_or_create_settings(session_id)
        steps = self.list_steps(session_id)
        total_input = sum(s.input_tokens for s in steps)
        total_reasoning = sum(s.reasoning_tokens for s in steps)
        total_output = sum(s.output_tokens for s in steps)
        total_tokens = sum(s.total_tokens for s in steps)
        total_cost = round(sum(s.cost_usd for s in steps), 8)
        total_saved_tokens = sum(s.saved_tokens for s in steps)
        total_saved_usd = round(sum(s.saved_usd for s in steps), 8)
        remaining_budget = round(settings.budget_limit_usd - total_cost, 8)
        cb_triggers = sum(1 for s in steps if s.circuit_breaker_triggered)

        ratios = [s.thinking_to_output_ratio for s in steps if s.reasoning_tokens > 0]
        avg_ratio = round(sum(ratios) / len(ratios), 2) if ratios else 0.0

        latest_util = steps[-1].context_utilization_pct if steps else 0.0
        latest_alert = steps[-1].context_alert_level if steps else ContextAlertLevel.OK
        latest_cost = steps[-1].cost_usd if steps else 0.0
        history_costs = tuple(s.cost_usd for s in steps[:-1]) if len(steps) > 1 else ()
        est_requests = estimate_remaining_requests(remaining_budget, latest_cost, history_costs)

        return SessionSummary(
            session_id=session_id,
            settings=settings,
            total_steps=len(steps),
            total_input_tokens=total_input,
            total_reasoning_tokens=total_reasoning,
            total_output_tokens=total_output,
            total_tokens=total_tokens,
            total_cost_usd=total_cost,
            total_saved_tokens=total_saved_tokens,
            total_saved_usd=total_saved_usd,
            remaining_budget_usd=remaining_budget,
            estimated_remaining_requests=est_requests,
            avg_thinking_to_output_ratio=avg_ratio,
            circuit_breaker_triggers=cb_triggers,
            latest_context_utilization_pct=latest_util,
            latest_context_alert_level=latest_alert,
        )

    def _row_to_settings(self, row: sqlite3.Row) -> SessionSettings:
        return SessionSettings(
            session_id=str(row["session_id"]),
            budget_limit_usd=float(row["budget_limit_usd"]),
            compression_mode=CompressionMode(str(row["compression_mode"])),
            circuit_breaker_action=CircuitBreakerAction(str(row["circuit_breaker_action"])),
            max_reasoning_tokens=int(row["max_reasoning_tokens"]),
            max_identical_tool_calls=int(row["max_identical_tool_calls"]),
            max_thinking_to_output_ratio=float(row["max_thinking_to_output_ratio"]),
            privacy_mode=bool(row["privacy_mode"]),
        )

    def _row_to_step(self, row: sqlite3.Row) -> StepRecord:
        reasons_raw = json.loads(str(row["circuit_breaker_reasons_json"]))
        sigs_raw = json.loads(str(row["tool_signatures_json"]))
        return StepRecord(
            step_id=str(row["step_id"]),
            session_id=str(row["session_id"]),
            created_at=datetime.fromisoformat(str(row["created_at"])),
            provider=ProviderName(str(row["provider"])),
            model_id=str(row["model_id"]),
            compression_mode=CompressionMode(str(row["compression_mode"])),
            original_input_tokens=int(row["original_input_tokens"]),
            input_tokens=int(row["input_tokens"]),
            reasoning_tokens=int(row["reasoning_tokens"]),
            output_tokens=int(row["output_tokens"]),
            total_tokens=int(row["total_tokens"]),
            cost_usd=float(row["cost_usd"]),
            saved_tokens=int(row["saved_tokens"]),
            saved_usd=float(row["saved_usd"]),
            thinking_to_output_ratio=float(row["thinking_to_output_ratio"]),
            context_utilization_pct=float(row["context_utilization_pct"]),
            context_alert_level=ContextAlertLevel(str(row["context_alert_level"])),
            circuit_breaker_triggered=bool(row["circuit_breaker_triggered"]),
            circuit_breaker_action=str(row["circuit_breaker_action"]),
            circuit_breaker_reasons=tuple(str(r) for r in reasons_raw),
            tool_signatures=tuple(ToolCallSignature.model_validate(s) for s in sigs_raw),
            request_hash=str(row["request_hash"]),
            response_hash=str(row["response_hash"]),
            request_preview=row["request_preview"],
            response_preview=row["response_preview"],
        )
