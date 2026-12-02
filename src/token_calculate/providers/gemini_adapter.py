from __future__ import annotations

import copy
import re
from typing import Any

from token_calculate.circuit_breaker import canonicalize_tool_signature
from token_calculate.models import ProviderName, TokenizerStrategy, ToolCallSignature
from token_calculate.providers.base import ParsedUpstreamUsage, ProviderAdapter, StreamAccumulator
from token_calculate.tokenizer import count_text_tokens

_GEMINI_MODEL_PATH = re.compile(r"/models/([^/:]+)")


class GeminiAdapter(ProviderAdapter):
    provider = ProviderName.GEMINI

    def extract_model_id(self, path: str, payload: dict[str, Any]) -> str:
        match = _GEMINI_MODEL_PATH.search(path)
        if match:
            return match.group(1)
        model = payload.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()
        return "gemini-2.5-pro"

    def is_stream_request(self, path: str, payload: dict[str, Any]) -> bool:
        return "streamGenerateContent" in path

    def prepare_upstream_payload(
        self,
        payload: dict[str, Any],
        is_stream: bool,
    ) -> dict[str, Any]:
        return copy.deepcopy(payload)

    def build_upstream_url(self, base_url: str, path: str, query: str) -> str:
        normalized_path = path if path.startswith("/") else f"/{path}"
        url = f"{base_url.rstrip('/')}{normalized_path}"
        if "streamGenerateContent" in normalized_path and "alt=" not in query:
            effective_query = f"{query}&alt=sse" if query else "alt=sse"
        else:
            effective_query = query
        return f"{url}?{effective_query}" if effective_query else url

    def parse_response(
        self,
        response_json: dict[str, Any],
        strategy: TokenizerStrategy,
    ) -> ParsedUpstreamUsage:
        usage = response_json.get("usageMetadata")
        usage_dict = usage if isinstance(usage, dict) else {}

        input_tokens = usage_dict.get("promptTokenCount")
        cached_tokens = int(usage_dict.get("cachedContentTokenCount", 0) or 0)
        thoughts_tokens = usage_dict.get("thoughtsTokenCount")
        candidates_tokens = usage_dict.get("candidatesTokenCount")

        output_parts: list[str] = []
        reasoning_parts: list[str] = []
        signatures: list[ToolCallSignature] = []

        candidates = response_json.get("candidates")
        if isinstance(candidates, list):
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                content = candidate.get("content")
                if not isinstance(content, dict):
                    continue
                parts = content.get("parts")
                if not isinstance(parts, list):
                    continue
                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    if "functionCall" in part and isinstance(part["functionCall"], dict):
                        fc = part["functionCall"]
                        signatures.append(
                            canonicalize_tool_signature(
                                str(fc.get("name", "")),
                                fc.get("args", {}),
                            )
                        )
                    elif isinstance(part.get("text"), str):
                        if part.get("thought"):
                            reasoning_parts.append(part["text"])
                        else:
                            output_parts.append(part["text"])

        output_text = "".join(output_parts)
        reasoning_text = "".join(reasoning_parts)

        resolved_reasoning = (
            int(thoughts_tokens)
            if thoughts_tokens is not None
            else (count_text_tokens(reasoning_text, strategy) if reasoning_text else 0)
        )
        resolved_output = (
            int(candidates_tokens)
            if candidates_tokens is not None
            else count_text_tokens(output_text, strategy)
        )

        return ParsedUpstreamUsage(
            input_tokens=int(input_tokens) if input_tokens is not None else None,
            reasoning_tokens=resolved_reasoning,
            output_tokens=resolved_output,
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
        usage = data_json.get("usageMetadata")
        if isinstance(usage, dict):
            if "promptTokenCount" in usage:
                state.input_tokens = int(usage["promptTokenCount"])
            if "cachedContentTokenCount" in usage:
                state.cached_input_tokens = int(usage["cachedContentTokenCount"] or 0)
            if "thoughtsTokenCount" in usage:
                state.reasoning_tokens = int(usage["thoughtsTokenCount"] or 0)
            if "candidatesTokenCount" in usage:
                state.output_tokens = int(usage["candidatesTokenCount"] or 0)

        candidates = data_json.get("candidates")
        if isinstance(candidates, list):
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                content = candidate.get("content")
                if not isinstance(content, dict):
                    continue
                parts = content.get("parts")
                if not isinstance(parts, list):
                    continue
                for part in parts:
                    if not isinstance(part, dict):
                        continue
                    if "functionCall" in part and isinstance(part["functionCall"], dict):
                        fc = part["functionCall"]
                        state.completed_signatures.append(
                            canonicalize_tool_signature(
                                str(fc.get("name", "")),
                                fc.get("args", {}),
                            )
                        )
                    elif isinstance(part.get("text"), str):
                        if part.get("thought"):
                            state.reasoning_chunks.append(part["text"])
                        else:
                            state.output_chunks.append(part["text"])
