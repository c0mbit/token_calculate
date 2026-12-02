from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from typing import Any

import tiktoken

from token_calculate.models import (
    ComponentTokenBreakdown,
    ProviderName,
    TokenizerStrategy,
)

_TOKEN_WORD_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_MULTI_DIGIT_RUN = re.compile(r"\d{2,}")
_IMAGE_TOKENS_DEFAULT = 256
_FILE_BYTES_PER_TOKEN = 4.0

_STRATEGY_ENCODING: dict[TokenizerStrategy, tuple[str, float]] = {
    TokenizerStrategy.TIKTOKEN_O200K: ("o200k_base", 1.0),
    TokenizerStrategy.TIKTOKEN_CL100K: ("cl100k_base", 1.0),
    TokenizerStrategy.ANTHROPIC_CALIBRATED: ("cl100k_base", 1.08),
    TokenizerStrategy.GEMINI_CALIBRATED: ("o200k_base", 1.02),
}


@lru_cache(maxsize=4)
def _load_tiktoken_encoding(encoding_name: str) -> tiktoken.Encoding | None:
    try:
        return tiktoken.get_encoding(encoding_name)
    except Exception:
        return None


def _heuristic_token_count(text: str) -> int:
    if not text:
        return 0
    parts = _TOKEN_WORD_PATTERN.findall(text)
    char_estimate = math.ceil(len(text) / 3.8)
    part_estimate = math.ceil(len(parts) * 1.15)
    return max(1, round((char_estimate + part_estimate) / 2.0))


def count_text_tokens(text: str, strategy: TokenizerStrategy) -> int:
    if not text:
        return 0
    encoding_name, multiplier = _STRATEGY_ENCODING[strategy]
    encoding = _load_tiktoken_encoding(encoding_name)
    if encoding is not None:
        base_count = len(encoding.encode(text, disallowed_special=()))
    else:
        base_count = _heuristic_token_count(text)
    if strategy == TokenizerStrategy.GEMINI_CALIBRATED:
        digit_extra = sum(
            max(0, len(match.group(0)) - math.ceil(len(match.group(0)) / 3))
            for match in _MULTI_DIGIT_RUN.finditer(text)
        )
        return max(1, round(base_count * multiplier + digit_extra * 0.9))
    return max(1, math.ceil(base_count * multiplier))


def count_json_tokens(value: Any, strategy: TokenizerStrategy) -> int:
    if value is None:
        return 0
    if isinstance(value, str):
        return count_text_tokens(value, strategy)
    serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return count_text_tokens(serialized, strategy)


def _is_attachment_block(block: dict[str, Any]) -> bool:
    block_type = str(block.get("type", "")).lower()
    if block_type in {"image_url", "input_image", "image", "document", "file", "input_file"}:
        return True
    return any(
        key in block
        for key in ("inlineData", "inline_data", "fileData", "file_data", "image_url", "source")
    )


def _count_attachment_block_tokens(block: dict[str, Any], strategy: TokenizerStrategy) -> int:
    if "source" in block and isinstance(block["source"], dict):
        source = block["source"]
        data = source.get("data")
        if isinstance(data, str):
            media_type = str(source.get("media_type", "")).lower()
            if media_type.startswith("text/"):
                return max(1, math.ceil(len(data) / _FILE_BYTES_PER_TOKEN))
            return _IMAGE_TOKENS_DEFAULT
    if "inlineData" in block or "inline_data" in block:
        inline = block.get("inlineData") or block.get("inline_data")
        if isinstance(inline, dict):
            mime = str(inline.get("mimeType") or inline.get("mime_type") or "").lower()
            raw_data = inline.get("data", "")
            if isinstance(raw_data, str) and mime.startswith("text/"):
                return max(1, math.ceil(len(raw_data) / _FILE_BYTES_PER_TOKEN))
        return _IMAGE_TOKENS_DEFAULT
    if "text" in block and isinstance(block["text"], str):
        return count_text_tokens(block["text"], strategy)
    return _IMAGE_TOKENS_DEFAULT


def _split_message_content(
    content: Any,
    strategy: TokenizerStrategy,
) -> tuple[int, int]:
    if content is None:
        return (0, 0)
    if isinstance(content, str):
        return (count_text_tokens(content, strategy), 0)
    if isinstance(content, list):
        history_tokens = 0
        attachment_tokens = 0
        for item in content:
            if isinstance(item, dict) and _is_attachment_block(item):
                attachment_tokens += _count_attachment_block_tokens(item, strategy)
            elif (
                isinstance(item, dict)
                and isinstance(item.get("text"), str)
                and set(item.keys()) <= {"type", "text", "thought"}
            ):
                history_tokens += count_text_tokens(item["text"], strategy)
            else:
                history_tokens += count_json_tokens(item, strategy)
        return (history_tokens, attachment_tokens)
    return (count_json_tokens(content, strategy), 0)


def _extract_openai_components(
    payload: dict[str, Any],
    strategy: TokenizerStrategy,
) -> tuple[int, int, int, int, int]:
    system_tokens = 0
    history_tokens = 0
    tool_tokens = 0
    file_tokens = 0

    if "instructions" in payload and payload["instructions"] is not None:
        system_tokens += count_json_tokens(payload["instructions"], strategy)

    messages = payload.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                history_tokens += count_json_tokens(msg, strategy)
                continue
            role = str(msg.get("role", "")).lower()
            text_toks, attach_toks = _split_message_content(msg.get("content"), strategy)
            extra_toks = 0
            for extra_key in ("tool_calls", "function_call", "name", "tool_call_id"):
                if extra_key in msg and msg[extra_key] is not None:
                    extra_toks += count_json_tokens(msg[extra_key], strategy)
            msg_overhead = 4
            if role in {"system", "developer"}:
                system_tokens += text_toks + extra_toks + msg_overhead
                file_tokens += attach_toks
            else:
                history_tokens += text_toks + extra_toks + msg_overhead
                file_tokens += attach_toks

    responses_input = payload.get("input")
    if isinstance(responses_input, str):
        history_tokens += count_text_tokens(responses_input, strategy)
    elif isinstance(responses_input, list):
        for item in responses_input:
            if isinstance(item, dict):
                role = str(item.get("role", "")).lower()
                text_toks, attach_toks = _split_message_content(item.get("content"), strategy)
                if role in {"system", "developer"}:
                    system_tokens += text_toks + 4
                else:
                    history_tokens += text_toks + count_json_tokens(
                        {k: v for k, v in item.items() if k not in {"role", "content"}},
                        strategy,
                    )
                file_tokens += attach_toks
            else:
                history_tokens += count_json_tokens(item, strategy)

    for tool_key in ("tools", "functions", "tool_choice"):
        if tool_key in payload and payload[tool_key] is not None:
            tool_tokens += count_json_tokens(payload[tool_key], strategy)

    handled = {"instructions", "messages", "input", "tools", "functions", "tool_choice"}
    other_payload = {k: v for k, v in payload.items() if k not in handled and v is not None}
    other_tokens = count_json_tokens(other_payload, strategy) if other_payload else 0
    return (system_tokens, history_tokens, tool_tokens, file_tokens, other_tokens)


def _extract_anthropic_components(
    payload: dict[str, Any],
    strategy: TokenizerStrategy,
) -> tuple[int, int, int, int, int]:
    system_tokens = 0
    history_tokens = 0
    tool_tokens = 0
    file_tokens = 0

    if "system" in payload and payload["system"] is not None:
        sys_text, sys_attach = _split_message_content(payload["system"], strategy)
        system_tokens += sys_text
        file_tokens += sys_attach

    messages = payload.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                history_tokens += count_json_tokens(msg, strategy)
                continue
            text_toks, attach_toks = _split_message_content(msg.get("content"), strategy)
            history_tokens += text_toks + 4
            file_tokens += attach_toks

    for tool_key in ("tools", "tool_choice"):
        if tool_key in payload and payload[tool_key] is not None:
            tool_tokens += count_json_tokens(payload[tool_key], strategy)

    handled = {"system", "messages", "tools", "tool_choice"}
    other_payload = {k: v for k, v in payload.items() if k not in handled and v is not None}
    other_tokens = count_json_tokens(other_payload, strategy) if other_payload else 0
    return (system_tokens, history_tokens, tool_tokens, file_tokens, other_tokens)


def _extract_gemini_components(
    payload: dict[str, Any],
    strategy: TokenizerStrategy,
) -> tuple[int, int, int, int, int]:
    system_tokens = 0
    history_tokens = 0
    tool_tokens = 0
    file_tokens = 0

    for sys_key in ("systemInstruction", "system_instruction"):
        if sys_key in payload and payload[sys_key] is not None:
            sys_val = payload[sys_key]
            parts = sys_val.get("parts") if isinstance(sys_val, dict) else sys_val
            sys_text, sys_attach = _split_message_content(parts, strategy)
            system_tokens += sys_text
            file_tokens += sys_attach

    contents = payload.get("contents")
    if isinstance(contents, list):
        for entry in contents:
            if not isinstance(entry, dict):
                history_tokens += count_json_tokens(entry, strategy)
                continue
            parts = entry.get("parts")
            text_toks, attach_toks = _split_message_content(parts, strategy)
            history_tokens += text_toks + 1
            file_tokens += attach_toks

    for tool_key in ("tools", "toolConfig", "tool_config"):
        if tool_key in payload and payload[tool_key] is not None:
            tool_tokens += count_json_tokens(payload[tool_key], strategy) + 16

    handled = {
        "systemInstruction",
        "system_instruction",
        "contents",
        "tools",
        "toolConfig",
        "tool_config",
    }
    other_payload = {k: v for k, v in payload.items() if k not in handled and v is not None}
    other_tokens = count_json_tokens(other_payload, strategy) if other_payload else 0
    return (system_tokens, history_tokens, tool_tokens, file_tokens, other_tokens)


def _pct(part: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round((part / total) * 100.0, 2)


def count_payload_components(
    payload: dict[str, Any],
    provider: ProviderName,
    strategy: TokenizerStrategy,
) -> ComponentTokenBreakdown:
    if provider == ProviderName.ANTHROPIC:
        sys_t, hist_t, tool_t, file_t, other_t = _extract_anthropic_components(payload, strategy)
    elif provider == ProviderName.GEMINI:
        sys_t, hist_t, tool_t, file_t, other_t = _extract_gemini_components(payload, strategy)
    else:
        sys_t, hist_t, tool_t, file_t, other_t = _extract_openai_components(payload, strategy)

    total = sys_t + hist_t + tool_t + file_t + other_t
    return ComponentTokenBreakdown(
        system_prompt=sys_t,
        conversation_history=hist_t,
        tool_schemas=tool_t,
        attached_files=file_t,
        other=other_t,
        total_tokens=total,
        system_prompt_pct=_pct(sys_t, total),
        conversation_history_pct=_pct(hist_t, total),
        tool_schemas_pct=_pct(tool_t, total),
        attached_files_pct=_pct(file_t, total),
        other_pct=_pct(other_t, total),
    )
