from __future__ import annotations

import copy
from typing import Any

from token_calculate.circuit_breaker import canonicalize_tool_signature
from token_calculate.models import ProviderName, TokenizerStrategy, ToolCallSignature
from token_calculate.providers.base import ParsedUpstreamUsage, ProviderAdapter, StreamAccumulator
from token_calculate.tokenizer import count_text_tokens


class AnthropicAdapter(ProviderAdapter):
    provider = ProviderName.ANTHROPIC

    def extract_model_id(self, path: str, payload: dict[str, Any]) -> str:
        model = payload.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()
        return "claude-sonnet-4-5"

    def is_stream_request(self, path: str, payload: dict[str, Any]) -> bool:
        return bool(payload.get("stream", False))

    def prepare_upstream_payload(
        self,
        payload: dict[str, Any],
        is_stream: bool,
    ) -> dict[str, Any]:
        return copy.deepcopy(payload)

    def build_upstream_url(self, base_url: str, path: str, query: str) -> str:
        normalized_path = path if path.startswith("/") else f"/{path}"
        url = f"{base_url.rstrip('/')}{normalized_path}"
        return f"{url}?{query}" if query else url

    def parse_response(
        self,
        response_json: dict[str, Any],
        strategy: TokenizerStrategy,
    ) -> ParsedUpstreamUsage:
        usage = response_json.get("usage")
        usage_dict = usage if isinstance(usage, dict) else {}

        input_tokens = usage_dict.get("input_tokens")
        cached_tokens = int(usage_dict.get("cache_read_input_tokens", 0) or 0)
        reported_output_tokens = usage_dict.get("output_tokens")

        output_parts: list[str] = []
        reasoning_parts: list[str] = []
        signatures: list[ToolCallSignature] = []

        content = response_json.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                block_type = str(block.get("type", "")).lower()
                if block_type == "thinking" and isinstance(block.get("thinking"), str):
                    reasoning_parts.append(block["thinking"])
                elif block_type == "text" and isinstance(block.get("text"), str):
                    output_parts.append(block["text"])
                elif block_type == "tool_use":
                    signatures.append(
                        canonicalize_tool_signature(
                            str(block.get("name", "")),
                            block.get("input", {}),
                        )
                    )

        output_text = "".join(output_parts)
        reasoning_text = "".join(reasoning_parts)

        reasoning_tokens = count_text_tokens(reasoning_text, strategy) if reasoning_text else 0
        if reported_output_tokens is not None:
            reported_int = int(reported_output_tokens)
            reasoning_tokens = min(reasoning_tokens, reported_int)
            output_tokens = max(0, reported_int - reasoning_tokens)
        else:
            output_tokens = count_text_tokens(output_text, strategy)

        return ParsedUpstreamUsage(
            input_tokens=int(input_tokens) if input_tokens is not None else None,
            reasoning_tokens=reasoning_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_tokens,
            output_text=output_text,
            reasoning_text=reasoning_text,
            tool_signatures=tuple(signatures),
        )

    def parse_stream_event(
        self,
        event_name: str | None,
        data_json: dict[str, Any],
        state: StreamAccumulator,
    ) -> None:
        ev_type = str(data_json.get("type") or event_name or "")

        if ev_type == "message_start":
            message = data_json.get("message")
            if isinstance(message, dict):
                usage = message.get("usage")
                if isinstance(usage, dict):
                    if "input_tokens" in usage:
                        state.input_tokens = int(usage["input_tokens"])
                    if "cache_read_input_tokens" in usage:
                        state.cached_input_tokens = int(usage["cache_read_input_tokens"] or 0)
            return

        if ev_type == "content_block_start":
            index = int(data_json.get("index", 0))
            block = data_json.get("content_block")
            if isinstance(block, dict):
                block_type = str(block.get("type", "")).lower()
                state.active_block_types[index] = block_type
                if block_type == "tool_use":
                    name = str(block.get("name", ""))
                    state.tool_buffers[str(index)] = (name, [])
            return

        if ev_type == "content_block_delta":
            index = int(data_json.get("index", 0))
            delta = data_json.get("delta")
            if not isinstance(delta, dict):
                return
            delta_type = str(delta.get("type", "")).lower()
            if delta_type == "thinking_delta" and isinstance(delta.get("thinking"), str):
                state.reasoning_chunks.append(delta["thinking"])
            elif delta_type == "text_delta" and isinstance(delta.get("text"), str):
                state.output_chunks.append(delta["text"])
            elif delta_type == "input_json_delta" and isinstance(delta.get("partial_json"), str):
                key = str(index)
                if key in state.tool_buffers:
                    state.tool_buffers[key][1].append(delta["partial_json"])
            return

        if ev_type == "content_block_stop":
            index = int(data_json.get("index", 0))
            key = str(index)
            if key in state.tool_buffers:
                name, parts = state.tool_buffers.pop(key)
                state.completed_signatures.append(canonicalize_tool_signature(name, "".join(parts)))
            return

        if ev_type == "message_delta":
            usage = data_json.get("usage")
            if isinstance(usage, dict) and "output_tokens" in usage:
                total_out = int(usage["output_tokens"])
                if state.reasoning_chunks:
                    reasoning_est = count_text_tokens(
                        "".join(state.reasoning_chunks),
                        TokenizerStrategy.ANTHROPIC_CALIBRATED,
                    )
                    state.reasoning_tokens = min(reasoning_est, total_out)
                    state.output_tokens = max(0, total_out - state.reasoning_tokens)
                else:
                    state.reasoning_tokens = 0
                    state.output_tokens = total_out
