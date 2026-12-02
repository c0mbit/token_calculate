from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import re
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx

from token_calculate.circuit_breaker import (
    canonicalize_tool_signature,
    compute_context_alert,
    compute_thinking_to_output_ratio,
    count_consecutive_identical_tool_calls,
    estimate_remaining_requests,
    evaluate_circuit_breaker,
)
from token_calculate.compressor import compress_payload
from token_calculate.config import AppConfig
from token_calculate.exporter import (
    build_session_receipt,
    export_receipt_json,
    export_receipt_markdown,
)
from token_calculate.forecaster import build_what_if_matrix, forecast_corridor
from token_calculate.models import (
    CircuitBreakerAction,
    CompressionMode,
    DryRunRequest,
    DryRunResult,
    ModelPricing,
    PostResponseReport,
    ProviderName,
    SessionSettings,
    SessionSettingsUpdate,
    SessionSummary,
    StepRecord,
)
from token_calculate.pricing import PricingCatalog
from token_calculate.providers.anthropic_adapter import AnthropicAdapter
from token_calculate.providers.base import ParsedUpstreamUsage, ProviderAdapter, StreamAccumulator
from token_calculate.providers.gemini_adapter import GeminiAdapter
from token_calculate.providers.openai_adapter import OpenAIAdapter
from token_calculate.storage import SQLiteStorage
from token_calculate.tokenizer import count_payload_components, count_text_tokens

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_SENSITIVE_HEADERS = frozenset(
    {
        "authorization",
        "x-api-key",
        "x-goog-api-key",
        "host",
        "content-length",
        "connection",
        "accept-encoding",
    }
)


class ProxyBlockedError(Exception):
    def __init__(
        self,
        message: str,
        status_code: int = 429,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details or {}


class UpstreamRequestError(Exception):
    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _sha256_json(data: Any) -> str:
    serialized = json.dumps(data, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe_preview(value: Any, limit: int = 400) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if len(text) <= limit:
        return text
    return text[:limit] + "..."


def validate_session_id(raw_session_id: str | None) -> str:
    if not raw_session_id:
        return "default"
    cleaned = raw_session_id.strip()
    if not _SESSION_ID_RE.match(cleaned):
        raise ValueError("Session ID must match ^[A-Za-z0-9._-]{1,64}$")
    return cleaned


class ProxyService:
    def __init__(
        self,
        config: AppConfig,
        storage: SQLiteStorage,
        pricing: PricingCatalog,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._config = config
        self._storage = storage
        self._pricing = pricing
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(config.upstream_timeout_seconds, connect=15.0),
            trust_env=False,
        )
        self._adapters: dict[ProviderName, ProviderAdapter] = {
            ProviderName.OPENAI: OpenAIAdapter(),
            ProviderName.ANTHROPIC: AnthropicAdapter(),
            ProviderName.GEMINI: GeminiAdapter(),
        }
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()

    @property
    def config(self) -> AppConfig:
        return self._config

    @property
    def pricing(self) -> PricingCatalog:
        return self._pricing

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def subscribe_events(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        self._subscribers.add(queue)
        return queue

    def unsubscribe_events(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    def _publish_event(self, event_type: str, payload: dict[str, Any]) -> None:
        event = {"type": event_type, "payload": payload}
        for queue in tuple(self._subscribers):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(event)

    def is_stream_request(
        self,
        provider: ProviderName,
        path: str,
        payload: dict[str, Any],
    ) -> bool:
        return self._adapters[provider].is_stream_request(path, payload)

    def _base_url_for_provider(self, provider: ProviderName) -> str:
        if provider == ProviderName.ANTHROPIC:
            return self._config.anthropic_base_url
        if provider == ProviderName.GEMINI:
            return self._config.gemini_base_url
        return self._config.openai_base_url

    def _forward_headers(
        self,
        provider: ProviderName,
        incoming_headers: dict[str, str],
    ) -> dict[str, str]:
        forwarded: dict[str, str] = {"content-type": "application/json"}
        lower_map = {k.lower(): v for k, v in incoming_headers.items()}

        if provider == ProviderName.OPENAI:
            if "authorization" in lower_map:
                forwarded["authorization"] = lower_map["authorization"]
            elif env_key := self._env_key("OPENAI_API_KEY"):
                forwarded["authorization"] = f"Bearer {env_key}"
        elif provider == ProviderName.ANTHROPIC:
            if "x-api-key" in lower_map:
                forwarded["x-api-key"] = lower_map["x-api-key"]
            elif env_key := self._env_key("ANTHROPIC_API_KEY"):
                forwarded["x-api-key"] = env_key
            forwarded["anthropic-version"] = lower_map.get("anthropic-version", "2023-06-01")
            if "anthropic-beta" in lower_map:
                forwarded["anthropic-beta"] = lower_map["anthropic-beta"]
        elif provider == ProviderName.GEMINI:
            if "x-goog-api-key" in lower_map:
                forwarded["x-goog-api-key"] = lower_map["x-goog-api-key"]
            elif env_key := self._env_key("GEMINI_API_KEY"):
                forwarded["x-goog-api-key"] = env_key

        for key, value in lower_map.items():
            if (
                key not in _SENSITIVE_HEADERS
                and not key.startswith("x-tc-")
                and key not in forwarded
                and key in {"accept", "user-agent", "openai-organization"}
            ):
                forwarded[key] = value
        return forwarded

    def _env_key(self, env_name: str) -> str | None:
        val = os.environ.get(env_name, "").strip()
        return val if val else None

    async def get_sessions(self) -> tuple[str, ...]:
        ids = await asyncio.to_thread(self._storage.list_session_ids)
        if "default" not in ids:
            await asyncio.to_thread(self._storage.get_or_create_settings, "default")
            ids = await asyncio.to_thread(self._storage.list_session_ids)
        return ids

    async def get_session_summary(self, session_id: str) -> SessionSummary:
        valid_id = validate_session_id(session_id)
        return await asyncio.to_thread(self._storage.get_session_summary, valid_id)

    async def get_session_steps(self, session_id: str) -> tuple[StepRecord, ...]:
        valid_id = validate_session_id(session_id)
        return await asyncio.to_thread(self._storage.list_steps, valid_id)

    async def update_session_settings(
        self,
        session_id: str,
        patch: SessionSettingsUpdate,
    ) -> SessionSettings:
        valid_id = validate_session_id(session_id)
        updated = await asyncio.to_thread(self._storage.update_settings, valid_id, patch)
        self._publish_event("settings_updated", updated.model_dump(mode="json"))
        return updated

    async def clear_session(self, session_id: str) -> None:
        valid_id = validate_session_id(session_id)
        await asyncio.to_thread(self._storage.clear_session, valid_id)
        self._publish_event("session_cleared", {"session_id": valid_id})

    async def export_receipt(self, session_id: str, fmt: str) -> tuple[str, str]:
        valid_id = validate_session_id(session_id)
        summary = await asyncio.to_thread(self._storage.get_session_summary, valid_id)
        steps = await asyncio.to_thread(self._storage.list_steps, valid_id)
        receipt = build_session_receipt(summary, steps)
        if fmt.lower() == "markdown" or fmt.lower() == "md":
            return (export_receipt_markdown(receipt), "text/markdown; charset=utf-8")
        return (export_receipt_json(receipt), "application/json; charset=utf-8")

    async def upsert_model_pricing(self, model: ModelPricing) -> tuple[ModelPricing, ...]:
        updated = self._pricing.upsert_model(model)
        await asyncio.to_thread(updated.to_file, self._config.pricing_catalog_path)
        self._pricing = updated
        self._publish_event("pricing_updated", model.model_dump(mode="json"))
        return self._pricing.list_models()

    async def dry_run(self, request: DryRunRequest) -> DryRunResult:
        valid_id = validate_session_id(request.session_id)
        settings = await asyncio.to_thread(self._storage.get_or_create_settings, valid_id)
        history = await asyncio.to_thread(self._storage.list_steps, valid_id)
        summary = await asyncio.to_thread(self._storage.get_session_summary, valid_id)

        model_pricing = self._pricing.get_model(request.model_id, request.provider)
        compression_mode = request.compression_mode or settings.compression_mode

        original_breakdown = count_payload_components(
            request.payload,
            request.provider,
            model_pricing.tokenizer_strategy,
        )
        compression = compress_payload(
            payload=request.payload,
            provider=request.provider,
            mode=compression_mode,
            model_pricing=model_pricing,
            pricing_catalog=self._pricing,
        )
        compressed_breakdown = count_payload_components(
            compression.compressed_payload,
            request.provider,
            model_pricing.tokenizer_strategy,
        )

        forecast = forecast_corridor(
            input_tokens=compressed_breakdown.total_tokens,
            model=model_pricing,
            pricing_catalog=self._pricing,
            history=history,
        )

        candidate_models = self._pricing.get_what_if_models(request.what_if_models)
        what_if = build_what_if_matrix(
            input_tokens=compressed_breakdown.total_tokens,
            forecast=forecast,
            candidate_models=candidate_models,
            pricing_catalog=self._pricing,
        )

        projected_total = (
            compressed_breakdown.total_tokens
            + forecast.expected_reasoning_tokens
            + forecast.expected_output_tokens
        )
        utilization, remaining_ctx, alert_level = compute_context_alert(
            total_tokens=projected_total,
            context_window=model_pricing.context_window,
            warning_threshold_pct=self._config.context_warning_threshold_pct,
            critical_threshold_pct=self._config.context_critical_threshold_pct,
        )

        budget_warning: str | None = None
        if settings.budget_limit_usd > 0:
            projected_session_cost = summary.total_cost_usd + forecast.expected_total_cost_usd
            if projected_session_cost > settings.budget_limit_usd:
                budget_warning = (
                    f"Projected spend (${projected_session_cost:.4f}) exceeds session budget "
                    f"(${settings.budget_limit_usd:.4f})."
                )

        return DryRunResult(
            session_id=valid_id,
            provider=request.provider,
            model_id=model_pricing.model_id,
            original_breakdown=original_breakdown,
            compressed_breakdown=compressed_breakdown,
            compression_mode=compression_mode,
            saved_tokens=compression.saved_tokens,
            saved_usd=compression.saved_usd,
            forecast=forecast,
            what_if=what_if,
            context_utilization_pct=utilization,
            context_alert_level=alert_level,
            remaining_context_tokens=remaining_ctx,
            budget_warning=budget_warning,
        )

    def _resolve_effective_settings(
        self,
        settings: SessionSettings,
        incoming_headers: dict[str, str],
    ) -> SessionSettings:
        lower = {k.lower(): v.strip() for k, v in incoming_headers.items()}
        updates: dict[str, Any] = {}
        if compression_val := lower.get("x-tc-compression"):
            updates["compression_mode"] = CompressionMode(compression_val)
        if cb_val := lower.get("x-tc-cb-action"):
            updates["circuit_breaker_action"] = CircuitBreakerAction(cb_val)
        return settings.model_copy(update=updates) if updates else settings

    def _finalize_step(
        self,
        session_id: str,
        settings: SessionSettings,
        history: tuple[StepRecord, ...],
        summary: SessionSummary,
        provider: ProviderName,
        model_pricing: ModelPricing,
        original_input_tokens: int,
        compressed_input_tokens: int,
        saved_tokens: int,
        saved_usd: float,
        usage: ParsedUpstreamUsage,
        request_payload: dict[str, Any],
    ) -> tuple[StepRecord, PostResponseReport]:
        input_tokens = (
            usage.input_tokens if usage.input_tokens is not None else compressed_input_tokens
        )
        reasoning_tokens = usage.reasoning_tokens or 0
        output_tokens = usage.output_tokens or 0
        total_tokens = input_tokens + reasoning_tokens + output_tokens

        cost_usd = self._pricing.calculate_cost_usd(
            model=model_pricing,
            input_tokens=input_tokens,
            reasoning_tokens=reasoning_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=usage.cached_input_tokens,
        )

        projected_session_cost = summary.total_cost_usd + cost_usd
        cb_status = evaluate_circuit_breaker(
            settings=settings,
            reasoning_tokens=reasoning_tokens,
            output_tokens=output_tokens,
            current_signatures=usage.tool_signatures,
            history=history,
            projected_total_session_cost_usd=projected_session_cost,
        )

        utilization, remaining_ctx, alert_level = compute_context_alert(
            total_tokens=total_tokens,
            context_window=model_pricing.context_window,
            warning_threshold_pct=self._config.context_warning_threshold_pct,
            critical_threshold_pct=self._config.context_critical_threshold_pct,
        )

        remaining_budget = round(settings.budget_limit_usd - projected_session_cost, 8)
        history_costs = tuple(s.cost_usd for s in history)
        est_requests = estimate_remaining_requests(remaining_budget, cost_usd, history_costs)
        ratio = compute_thinking_to_output_ratio(reasoning_tokens, output_tokens)

        step = StepRecord(
            step_id=uuid.uuid4().hex[:12],
            session_id=session_id,
            created_at=datetime.now(UTC),
            provider=provider,
            model_id=model_pricing.model_id,
            compression_mode=settings.compression_mode,
            original_input_tokens=original_input_tokens,
            input_tokens=input_tokens,
            reasoning_tokens=reasoning_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            saved_tokens=saved_tokens,
            saved_usd=saved_usd,
            thinking_to_output_ratio=ratio,
            context_utilization_pct=utilization,
            context_alert_level=alert_level,
            circuit_breaker_triggered=cb_status.triggered,
            circuit_breaker_action=cb_status.action_taken,
            circuit_breaker_reasons=cb_status.reasons,
            tool_signatures=usage.tool_signatures,
            request_hash=_sha256_json(request_payload),
            response_hash=_sha256_text(usage.reasoning_text + "\n" + usage.output_text),
            request_preview=None if settings.privacy_mode else _safe_preview(request_payload),
            response_preview=None if settings.privacy_mode else _safe_preview(usage.output_text),
        )
        stored_step = self._storage.record_step(step)

        report = PostResponseReport(
            step_id=stored_step.step_id,
            session_id=session_id,
            provider=provider,
            model_id=model_pricing.model_id,
            input_tokens=input_tokens,
            reasoning_tokens=reasoning_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            saved_tokens=saved_tokens,
            saved_usd=saved_usd,
            remaining_budget_usd=remaining_budget,
            estimated_remaining_requests=est_requests,
            context_utilization_pct=utilization,
            remaining_context_tokens=remaining_ctx,
            context_alert_level=alert_level,
            thinking_to_output_ratio=ratio,
            circuit_breaker=cb_status,
        )
        return (stored_step, report)

    def build_response_headers(self, report: PostResponseReport) -> dict[str, str]:
        headers = {
            "X-TC-Step-Id": report.step_id,
            "X-TC-Input-Tokens": str(report.input_tokens),
            "X-TC-Reasoning-Tokens": str(report.reasoning_tokens),
            "X-TC-Output-Tokens": str(report.output_tokens),
            "X-TC-Total-Tokens": str(report.total_tokens),
            "X-TC-Cost-Usd": f"{report.cost_usd:.6f}",
            "X-TC-Saved-Tokens": str(report.saved_tokens),
            "X-TC-Saved-Usd": f"{report.saved_usd:.6f}",
            "X-TC-Remaining-Budget-Usd": f"{report.remaining_budget_usd:.6f}",
            "X-TC-Context-Utilization-Pct": f"{report.context_utilization_pct:.2f}",
            "X-TC-Context-Alert": report.context_alert_level.value,
            "X-TC-Water-Ratio": f"{report.thinking_to_output_ratio:.2f}",
            "X-TC-CB-Triggered": "true" if report.circuit_breaker.triggered else "false",
            "X-TC-CB-Action": report.circuit_breaker.action_taken,
        }
        if report.estimated_remaining_requests is not None:
            headers["X-TC-Est-Remaining-Requests"] = str(report.estimated_remaining_requests)
        return headers

    async def execute_non_stream(
        self,
        provider: ProviderName,
        path: str,
        query: str,
        payload: dict[str, Any],
        incoming_headers: dict[str, str],
    ) -> tuple[int, dict[str, Any], dict[str, str], PostResponseReport]:
        adapter = self._adapters[provider]
        session_id = validate_session_id(
            {k.lower(): v for k, v in incoming_headers.items()}.get("x-tc-session")
        )
        base_settings = await asyncio.to_thread(self._storage.get_or_create_settings, session_id)
        settings = self._resolve_effective_settings(base_settings, incoming_headers)
        history = await asyncio.to_thread(self._storage.list_steps, session_id)
        summary = await asyncio.to_thread(self._storage.get_session_summary, session_id)

        if (
            settings.circuit_breaker_action == CircuitBreakerAction.BLOCK
            and settings.budget_limit_usd > 0
            and summary.total_cost_usd >= settings.budget_limit_usd
        ):
            raise ProxyBlockedError(
                message=(
                    f"Session budget exhausted (${summary.total_cost_usd:.4f} / "
                    f"${settings.budget_limit_usd:.4f})."
                ),
                status_code=429,
                details={
                    "session_id": session_id,
                    "total_cost_usd": summary.total_cost_usd,
                    "budget_limit_usd": settings.budget_limit_usd,
                },
            )

        model_id = adapter.extract_model_id(path, payload)
        model_pricing = self._pricing.get_model(model_id, provider)
        compression = compress_payload(
            payload=payload,
            provider=provider,
            mode=settings.compression_mode,
            model_pricing=model_pricing,
            pricing_catalog=self._pricing,
        )
        upstream_payload = adapter.prepare_upstream_payload(
            compression.compressed_payload, is_stream=False
        )
        upstream_url = adapter.build_upstream_url(
            self._base_url_for_provider(provider), path, query
        )
        headers = self._forward_headers(provider, incoming_headers)

        try:
            response = await self._client.post(
                upstream_url,
                json=upstream_payload,
                headers=headers,
            )
        except httpx.HTTPError as exc:
            raise UpstreamRequestError(
                f"Upstream request failed: {exc.__class__.__name__}"
            ) from exc

        try:
            response_json = response.json()
        except ValueError as exc:
            raise UpstreamRequestError(
                f"Upstream returned non-JSON payload (HTTP {response.status_code})"
            ) from exc

        if not isinstance(response_json, dict):
            raise UpstreamRequestError("Upstream JSON response must be an object")

        if response.status_code >= 400:
            empty = self._empty_report(session_id, provider, model_pricing.model_id, summary)
            return (response.status_code, response_json, {}, empty)

        usage = adapter.parse_response(response_json, model_pricing.tokenizer_strategy)
        stored_step, report = await asyncio.to_thread(
            self._finalize_step,
            session_id,
            settings,
            history,
            summary,
            provider,
            model_pricing,
            compression.original_input_tokens,
            compression.compressed_input_tokens,
            compression.saved_tokens,
            compression.saved_usd,
            usage,
            payload,
        )

        self._publish_event(
            "step_recorded",
            {
                "step": stored_step.model_dump(mode="json"),
                "report": report.model_dump(mode="json"),
            },
        )

        if (
            report.circuit_breaker.triggered
            and settings.circuit_breaker_action == CircuitBreakerAction.BLOCK
        ):
            raise ProxyBlockedError(
                message="; ".join(report.circuit_breaker.reasons),
                status_code=429,
                details=report.model_dump(mode="json"),
            )

        return (response.status_code, response_json, self.build_response_headers(report), report)

    def _empty_report(
        self,
        session_id: str,
        provider: ProviderName,
        model_id: str,
        summary: SessionSummary,
    ) -> PostResponseReport:
        from token_calculate.models import CircuitBreakerStatus, ContextAlertLevel

        return PostResponseReport(
            step_id="error",
            session_id=session_id,
            provider=provider,
            model_id=model_id,
            input_tokens=0,
            reasoning_tokens=0,
            output_tokens=0,
            total_tokens=0,
            cost_usd=0.0,
            saved_tokens=0,
            saved_usd=0.0,
            remaining_budget_usd=summary.remaining_budget_usd,
            estimated_remaining_requests=summary.estimated_remaining_requests,
            context_utilization_pct=summary.latest_context_utilization_pct,
            remaining_context_tokens=0,
            context_alert_level=ContextAlertLevel.OK,
            thinking_to_output_ratio=0.0,
            circuit_breaker=CircuitBreakerStatus(
                triggered=False,
                action_taken="pass",
                thinking_to_output_ratio=0.0,
            ),
        )

    async def stream_proxy(
        self,
        provider: ProviderName,
        path: str,
        query: str,
        payload: dict[str, Any],
        incoming_headers: dict[str, str],
    ) -> tuple[AsyncIterator[bytes], dict[str, str]]:
        adapter = self._adapters[provider]
        session_id = validate_session_id(
            {k.lower(): v for k, v in incoming_headers.items()}.get("x-tc-session")
        )
        base_settings = await asyncio.to_thread(self._storage.get_or_create_settings, session_id)
        settings = self._resolve_effective_settings(base_settings, incoming_headers)
        history = await asyncio.to_thread(self._storage.list_steps, session_id)
        summary = await asyncio.to_thread(self._storage.get_session_summary, session_id)

        if (
            settings.circuit_breaker_action == CircuitBreakerAction.BLOCK
            and settings.budget_limit_usd > 0
            and summary.total_cost_usd >= settings.budget_limit_usd
        ):
            raise ProxyBlockedError(
                message=(
                    f"Session budget exhausted (${summary.total_cost_usd:.4f} / "
                    f"${settings.budget_limit_usd:.4f})."
                ),
                status_code=429,
                details={
                    "session_id": session_id,
                    "total_cost_usd": summary.total_cost_usd,
                    "budget_limit_usd": settings.budget_limit_usd,
                },
            )

        model_id = adapter.extract_model_id(path, payload)
        model_pricing = self._pricing.get_model(model_id, provider)
        compression = compress_payload(
            payload=payload,
            provider=provider,
            mode=settings.compression_mode,
            model_pricing=model_pricing,
            pricing_catalog=self._pricing,
        )
        upstream_payload = adapter.prepare_upstream_payload(
            compression.compressed_payload, is_stream=True
        )
        upstream_url = adapter.build_upstream_url(
            self._base_url_for_provider(provider), path, query
        )
        headers = self._forward_headers(provider, incoming_headers)
        stream_headers = {
            "X-TC-Session": session_id,
            "X-TC-Compression": settings.compression_mode.value,
            "X-TC-Original-Input-Tokens": str(compression.original_input_tokens),
            "X-TC-Input-Tokens": str(compression.compressed_input_tokens),
            "X-TC-Saved-Tokens": str(compression.saved_tokens),
            "X-TC-Saved-Usd": f"{compression.saved_usd:.6f}",
            "X-TC-CB-Action": settings.circuit_breaker_action.value,
        }

        state = StreamAccumulator()
        current_event: str | None = None
        aborted = False
        abort_reason = ""
        upstream_failed = False

        async def iterator() -> AsyncIterator[bytes]:
            nonlocal current_event, aborted, abort_reason, upstream_failed
            try:
                async with self._client.stream(
                    "POST",
                    upstream_url,
                    json=upstream_payload,
                    headers=headers,
                ) as upstream_resp:
                    if upstream_resp.status_code >= 400:
                        upstream_failed = True
                        error_body = await upstream_resp.aread()
                        yield error_body
                        return

                    async for raw_line in upstream_resp.aiter_lines():
                        line = raw_line.rstrip("\r")
                        if line.startswith("event:"):
                            current_event = line[6:].strip()
                        elif line.startswith("data:"):
                            data_str = line[5:].strip()
                            if data_str and data_str != "[DONE]":
                                try:
                                    parsed_chunk = json.loads(data_str)
                                    if isinstance(parsed_chunk, dict):
                                        adapter.parse_stream_event(
                                            current_event, parsed_chunk, state
                                        )
                                except ValueError:
                                    pass
                        elif line == "":
                            current_event = None

                        yield (raw_line + "\n").encode("utf-8")

                        if settings.circuit_breaker_action == CircuitBreakerAction.BLOCK:
                            live_reasoning = (
                                state.reasoning_tokens
                                if state.reasoning_tokens is not None
                                else count_text_tokens(
                                    "".join(state.reasoning_chunks),
                                    model_pricing.tokenizer_strategy,
                                )
                            )
                            live_tool_streak = count_consecutive_identical_tool_calls(
                                tuple(state.completed_signatures), history
                            )
                            if live_reasoning > settings.max_reasoning_tokens:
                                aborted = True
                                abort_reason = (
                                    f"Stream aborted by Circuit Breaker: reasoning tokens "
                                    f"({live_reasoning}) > limit ({settings.max_reasoning_tokens})"
                                )
                            elif live_tool_streak >= settings.max_identical_tool_calls:
                                aborted = True
                                abort_reason = (
                                    f"Stream aborted by Circuit Breaker: identical tool loop "
                                    f"({live_tool_streak}x >= {settings.max_identical_tool_calls}x)"
                                )
                            if aborted:
                                if line != "":
                                    yield b"\n"
                                cb_payload = json.dumps({"error": abort_reason})
                                cb_line = (
                                    "event: token_calculate_circuit_breaker\n"
                                    f"data: {cb_payload}\n\n"
                                )
                                yield cb_line.encode()
                                yield b"data: [DONE]\n\n"
                                break
            finally:
                if not upstream_failed:
                    usage = state.to_usage(
                        fallback_input_tokens=compression.compressed_input_tokens,
                        strategy=model_pricing.tokenizer_strategy,
                        canonicalize_fn=canonicalize_tool_signature,
                    )
                    stored_step, report = await asyncio.to_thread(
                        self._finalize_step,
                        session_id,
                        settings,
                        history,
                        summary,
                        provider,
                        model_pricing,
                        compression.original_input_tokens,
                        compression.compressed_input_tokens,
                        compression.saved_tokens,
                        compression.saved_usd,
                        usage,
                        payload,
                    )
                    self._publish_event(
                        "step_recorded",
                        {
                            "step": stored_step.model_dump(mode="json"),
                            "report": report.model_dump(mode="json"),
                            "aborted": aborted,
                            "abort_reason": abort_reason,
                        },
                    )

        return (iterator(), stream_headers)
