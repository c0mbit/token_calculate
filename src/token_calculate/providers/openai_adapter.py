from __future__ import annotations

import copy
from typing import Any

from token_calculate.circuit_breaker import canonicalize_tool_signature
from token_calculate.models import ProviderName, TokenizerStrategy, ToolCallSignature
from token_calculate.providers.base import ParsedUpstreamUsage, ProviderAdapter, StreamAccumulator
from token_calculate.tokenizer import count_text_tokens


class OpenAIAdapter(ProviderAdapter):
    provider = ProviderName.OPENAI

    def extract_model_id(self, path: str, payload: dict[str, Any]) -> str:
        model = payload.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()
        return "o3-mini"

    def is_stream_request(self, path: str, payload: dict[str, Any]) -> bool:
        return bool(payload.get("stream", False))

    def prepare_upstream_payload(
        self,
        payload: dict[str, Any],
        is_stream: bool,
    ) -> dict[str, Any]:
        prepared = copy.deepcopy(payload)
        if is_stream and "messages" in prepared and "stream_options" not in prepared:
            prepared["stream_options"] = {"include_usage": True}
        return prepared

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

        input_tokens = usage_dict.get("prompt_tokens")
        if input_tokens is None:
            input_tokens = usage_dict.get("input_tokens")

        cached_tokens = 0
        prompt_details = usage_dict.get("prompt_tokens_details") or usage_dict.get(
            "input_tokens_details"
        )
        if isinstance(prompt_details, dict):
            cached_tokens = int(prompt_details.get("cached_tokens", 0) or 0)

        reasoning_tokens: int | None = None
        output_tokens: int | None = None
        completion_details = usage_dict.get("completion_tokens_details") or usage_dict.get(
            "output_tokens_details"
        )
        if isinstance(completion_details, dict) and "reasoning_tokens" in completion_details:
            reasoning_tokens = int(completion_details.get("reasoning_tokens", 0) or 0)

        total_completion = usage_dict.get("completion_tokens")
        if total_completion is None:
            total_completion = usage_dict.get("output_tokens")

        output_parts: list[str] = []
        reasoning_parts: list[str] = []
        signatures: list[ToolCallSignature] = []

        choices = response_json.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                message = choice.get("message")
                if not isinstance(message, dict):
                    continue
                content = message.get("content")
                if isinstance(content, str):
                    output_parts.append(content)
                reasoning_content = message.get("reasoning_content")
                if isinstance(reasoning_content, str):
                    reasoning_parts.append(reasoning_content)
                tool_calls = message.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        if not isinstance(tc, dict):
                            continue
                        func = tc.get("function")
                        if isinstance(func, dict):
                            signatures.append(
                                canonicalize_tool_signature(
                                    str(func.get("name", "")),
                                    func.get("arguments", "{}"),
                                )
                            )

        responses_output = response_json.get("output")
        if isinstance(responses_output, list):
            for item in responses_output:
                if not isinstance(item, dict):
                    continue
                item_type = str(item.get("type", "")).lower()
                if item_type == "function_call":
                    signatures.append(
                        canonicalize_tool_signature(
                            str(item.get("name", "")),
                            item.get("arguments", "{}"),
                        )
                    )
                elif item_type == "reasoning":
                    summary = item.get("summary")
                    if isinstance(summary, list):
                        for part in summary:
                            if isinstance(part, dict) and isinstance(part.get("text"), str):
                                reasoning_parts.append(part["text"])
                elif item_type == "message":
                    content_items = item.get("content")
                    if isinstance(content_items, list):
                        for part in content_items:
                            if isinstance(part, dict) and isinstance(part.get("text"), str):
                                output_parts.append(part["text"])

        output_text = "".join(output_parts)
        reasoning_text = "".join(reasoning_parts)

        if reasoning_tokens is None:
            reasoning_tokens = count_text_tokens(reasoning_text, strategy) if reasoning_text else 0

        if total_completion is not None:
            total_comp_int = int(total_completion)
            output_tokens = max(0, total_comp_int - reasoning_tokens)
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
        if event_name == "response.output_text.delta":
            delta = data_json.get("delta")
            if isinstance(delta, str):
                state.output_chunks.append(delta)
            return

        if event_name == "response.reasoning_summary_text.delta":
            delta = data_json.get("delta")
            if isinstance(delta, str):
                state.reasoning_chunks.append(delta)
            return

        if event_name == "response.output_item.done":
            item = data_json.get("item")
            if isinstance(item, dict) and str(item.get("type", "")).lower() == "function_call":
                state.completed_signatures.append(
                    canonicalize_tool_signature(
                        str(item.get("name", "")),
                        item.get("arguments", "{}"),
                    )
                )
            return

        if event_name == "response.completed":
            response_obj = data_json.get("response")
            if isinstance(response_obj, dict):
                usage = response_obj.get("usage")
                if isinstance(usage, dict):
                    self._apply_usage_dict(usage, state)
            return

        usage = data_json.get("usage")
        if isinstance(usage, dict):
            self._apply_usage_dict(usage, state)

        choices = data_json.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    continue
                if isinstance(delta.get("content"), str):
                    state.output_chunks.append(delta["content"])
                if isinstance(delta.get("reasoning_content"), str):
                    state.reasoning_chunks.append(delta["reasoning_content"])
                tool_calls = delta.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        if not isinstance(tc, dict):
                            continue
                        tc_idx = str(tc.get("index", 0))
                        func = tc.get("function")
                        if isinstance(func, dict):
                            existing_name, existing_args = state.tool_buffers.get(tc_idx, ("", []))
                            new_name = str(func.get("name") or existing_name)
                            arg_delta = func.get("arguments")
                            if isinstance(arg_delta, str):
                                existing_args.append(arg_delta)
                            state.tool_buffers[tc_idx] = (new_name, existing_args)
                if choice.get("finish_reason") == "tool_calls" and state.tool_buffers:
                    for key in sorted(state.tool_buffers):
                        tc_name, tc_parts = state.tool_buffers.pop(key)
                        if tc_name:
                            state.completed_signatures.append(
                                canonicalize_tool_signature(tc_name, "".join(tc_parts))
                            )

    def _apply_usage_dict(self, usage: dict[str, Any], state: StreamAccumulator) -> None:
        in_tok = usage.get("prompt_tokens")
        if in_tok is None:
            in_tok = usage.get("input_tokens")
        if in_tok is not None:
            state.input_tokens = int(in_tok)

        prompt_details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details")
        if isinstance(prompt_details, dict) and "cached_tokens" in prompt_details:
            state.cached_input_tokens = int(prompt_details.get("cached_tokens", 0) or 0)

        reasoning_tok = 0
        details = usage.get("completion_tokens_details") or usage.get("output_tokens_details")
        if isinstance(details, dict) and "reasoning_tokens" in details:
            reasoning_tok = int(details.get("reasoning_tokens", 0) or 0)
            state.reasoning_tokens = reasoning_tok

        total_out = usage.get("completion_tokens")
        if total_out is None:
            total_out = usage.get("output_tokens")
        if total_out is not None:
            state.output_tokens = max(0, int(total_out) - reasoning_tok)
