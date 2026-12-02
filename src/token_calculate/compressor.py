from __future__ import annotations

import copy
import json
import re
from typing import Any

from token_calculate.models import (
    CompressionMode,
    CompressionResult,
    ModelPricing,
    ProviderName,
)
from token_calculate.pricing import PricingCatalog
from token_calculate.tokenizer import count_payload_components

_MULTI_BLANK_LINES = re.compile(r"\n{3,}")
_TRAILING_SPACES = re.compile(r"[ \t]+\n")
_EXCESSIVE_INLINE_SPACES = re.compile(r"(?<=\S)[ \t]{2,}")
_CRITICAL_LINE_PATTERN = re.compile(
    r"(?:exit\s*code\s*\d+|exited with code\s*\d+|traceback|exception|error:|failed|"
    r"assertionerror|fatal|panic|decision:|approved|confirmed|conclusion:|selected:)",
    re.IGNORECASE,
)
_FILE_PATH_PATTERN = re.compile(
    r"(?:[A-Za-z]:\\[\w.\-\\/]+|(?:\.{0,2}/)?(?:[\w.\-]+/)+[\w.\-]+\.[A-Za-z0-9]+(?::\d+)?)"
)
_PRESERVED_RECENT_TURNS = 4
_AGGRESSIVE_TOOL_CHAR_LIMIT = 800
_AGGRESSIVE_MESSAGE_CHAR_LIMIT = 1200


def _try_minify_json_string(text: str) -> str:
    stripped = text.strip()
    if not ((stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    )):
        return text
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return text
    return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))


def _clean_whitespace(text: str, aggressive: bool) -> str:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _TRAILING_SPACES.sub("\n", normalized)
    normalized = _MULTI_BLANK_LINES.sub("\n\n", normalized)
    if aggressive:
        lines = [
            _EXCESSIVE_INLINE_SPACES.sub(" ", line).rstrip()
            for line in normalized.split("\n")
        ]
        normalized = "\n".join(line for line in lines if line)
    return normalized.strip()


def _extract_critical_entities(middle_text: str, budget_chars: int) -> str:
    if not middle_text or budget_chars <= 0:
        return ""
    preserved: list[str] = []
    seen: set[str] = set()
    used_chars = 0

    for raw_line in middle_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        candidate: str | None = None
        if _CRITICAL_LINE_PATTERN.search(line):
            candidate = line[:160]
        else:
            paths = _FILE_PATH_PATTERN.findall(line)
            if paths:
                candidate = " ".join(dict.fromkeys(paths))[:140]
        if candidate and candidate not in seen:
            addition = len(candidate) + (3 if preserved else 0)
            if used_chars + addition > budget_chars:
                break
            seen.add(candidate)
            preserved.append(candidate)
            used_chars += addition

    return " | ".join(preserved)


def _truncate_text(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head_len = max(100, limit // 2)
    tail_len = max(80, limit // 3)
    omitted = len(text) - head_len - tail_len
    if omitted <= 20:
        return text
    middle = text[head_len : len(text) - tail_len]
    preserved_budget = min(360, max(120, omitted // 3))
    critical = _extract_critical_entities(middle, preserved_budget)
    if critical:
        marker = f"...[compacted {omitted} chars | preserved: {critical}]..."
    else:
        marker = f"...[compacted {omitted} chars]..."
    compacted = f"{text[:head_len]}\n{marker}\n{text[-tail_len:]}"
    if len(compacted) >= len(text):
        return f"{text[:head_len]}\n...[compacted {omitted} chars]...\n{text[-tail_len:]}"
    return compacted


def _compress_text_value(text: str, mode: CompressionMode, is_tool: bool, is_old: bool) -> str:
    result = _try_minify_json_string(text) if is_tool else text
    result = _clean_whitespace(result, aggressive=(mode == CompressionMode.AGGRESSIVE))
    if mode == CompressionMode.AGGRESSIVE and is_old:
        limit = _AGGRESSIVE_TOOL_CHAR_LIMIT if is_tool else _AGGRESSIVE_MESSAGE_CHAR_LIMIT
        result = _truncate_text(result, limit)
    return result


def _compress_content_block(
    block: Any,
    mode: CompressionMode,
    is_tool_message: bool,
    is_old: bool,
) -> Any:
    if isinstance(block, str):
        return _compress_text_value(block, mode, is_tool=is_tool_message, is_old=is_old)
    if not isinstance(block, dict):
        return block

    updated = copy.deepcopy(block)
    block_type = str(updated.get("type", "")).lower()
    is_tool_block = is_tool_message or block_type in {"tool_result", "function_response"}

    if "text" in updated and isinstance(updated["text"], str):
        updated["text"] = _compress_text_value(
            updated["text"], mode, is_tool=is_tool_block, is_old=is_old
        )
    if "content" in updated:
        if isinstance(updated["content"], str):
            updated["content"] = _compress_text_value(
                updated["content"], mode, is_tool=is_tool_block, is_old=is_old
            )
        elif isinstance(updated["content"], list):
            updated["content"] = [
                _compress_content_block(item, mode, is_tool_block, is_old)
                for item in updated["content"]
            ]
    if "functionResponse" in updated and isinstance(updated["functionResponse"], dict):
        resp = updated["functionResponse"]
        if "response" in resp:
            if isinstance(resp["response"], str):
                resp["response"] = _compress_text_value(
                    resp["response"], mode, is_tool=True, is_old=is_old
                )
            elif isinstance(resp["response"], dict):
                resp["response"] = {
                    k: (
                        _compress_text_value(v, mode, is_tool=True, is_old=is_old)
                        if isinstance(v, str)
                        else v
                    )
                    for k, v in resp["response"].items()
                }
    return updated


def _compress_openai_payload(payload: dict[str, Any], mode: CompressionMode) -> dict[str, Any]:
    updated = copy.deepcopy(payload)
    messages = updated.get("messages")
    if isinstance(messages, list):
        cutoff = max(0, len(messages) - _PRESERVED_RECENT_TURNS)
        new_messages: list[Any] = []
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                new_messages.append(msg)
                continue
            role = str(msg.get("role", "")).lower()
            if role in {"system", "developer"}:
                msg_copy = copy.deepcopy(msg)
                if isinstance(msg_copy.get("content"), str):
                    msg_copy["content"] = _clean_whitespace(msg_copy["content"], aggressive=False)
                new_messages.append(msg_copy)
                continue
            is_tool = role in {"tool", "function"}
            is_old = idx < cutoff
            msg_copy = copy.deepcopy(msg)
            if "content" in msg_copy:
                msg_copy["content"] = _compress_content_block(
                    msg_copy["content"], mode, is_tool_message=is_tool, is_old=is_old
                )
            new_messages.append(msg_copy)
        updated["messages"] = new_messages

    if "input" in updated and isinstance(updated["input"], list):
        items = updated["input"]
        cutoff = max(0, len(items) - _PRESERVED_RECENT_TURNS)
        new_items: list[Any] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                new_items.append(item)
                continue
            item_copy = copy.deepcopy(item)
            item_type = str(item_copy.get("type", "")).lower()
            is_tool = item_type == "function_call_output"
            is_old = idx < cutoff
            if "output" in item_copy and isinstance(item_copy["output"], str):
                item_copy["output"] = _compress_text_value(
                    item_copy["output"], mode, is_tool=True, is_old=is_old
                )
            if "content" in item_copy:
                item_copy["content"] = _compress_content_block(
                    item_copy["content"], mode, is_tool_message=is_tool, is_old=is_old
                )
            new_items.append(item_copy)
        updated["input"] = new_items

    return updated


def _compress_anthropic_payload(payload: dict[str, Any], mode: CompressionMode) -> dict[str, Any]:
    updated = copy.deepcopy(payload)
    messages = updated.get("messages")
    if isinstance(messages, list):
        cutoff = max(0, len(messages) - _PRESERVED_RECENT_TURNS)
        new_messages: list[Any] = []
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                new_messages.append(msg)
                continue
            msg_copy = copy.deepcopy(msg)
            is_old = idx < cutoff
            if "content" in msg_copy:
                msg_copy["content"] = _compress_content_block(
                    msg_copy["content"], mode, is_tool_message=False, is_old=is_old
                )
            new_messages.append(msg_copy)
        updated["messages"] = new_messages
    return updated


def _compress_gemini_payload(payload: dict[str, Any], mode: CompressionMode) -> dict[str, Any]:
    updated = copy.deepcopy(payload)
    contents = updated.get("contents")
    if isinstance(contents, list):
        cutoff = max(0, len(contents) - _PRESERVED_RECENT_TURNS)
        new_contents: list[Any] = []
        for idx, entry in enumerate(contents):
            if not isinstance(entry, dict):
                new_contents.append(entry)
                continue
            entry_copy = copy.deepcopy(entry)
            is_old = idx < cutoff
            parts = entry_copy.get("parts")
            if isinstance(parts, list):
                entry_copy["parts"] = [
                    _compress_content_block(part, mode, is_tool_message=False, is_old=is_old)
                    for part in parts
                ]
            new_contents.append(entry_copy)
        updated["contents"] = new_contents
    return updated


def compress_payload(
    payload: dict[str, Any],
    provider: ProviderName,
    mode: CompressionMode,
    model_pricing: ModelPricing,
    pricing_catalog: PricingCatalog,
) -> CompressionResult:
    original_breakdown = count_payload_components(
        payload, provider, model_pricing.tokenizer_strategy
    )
    original_tokens = original_breakdown.total_tokens

    if mode == CompressionMode.OFF:
        return CompressionResult(
            mode=mode,
            original_input_tokens=original_tokens,
            compressed_input_tokens=original_tokens,
            saved_tokens=0,
            saved_usd=0.0,
            compressed_payload=copy.deepcopy(payload),
        )

    if provider == ProviderName.ANTHROPIC:
        candidate = _compress_anthropic_payload(payload, mode)
    elif provider == ProviderName.GEMINI:
        candidate = _compress_gemini_payload(payload, mode)
    else:
        candidate = _compress_openai_payload(payload, mode)

    compressed_breakdown = count_payload_components(
        candidate, provider, model_pricing.tokenizer_strategy
    )
    compressed_tokens = compressed_breakdown.total_tokens

    if compressed_tokens >= original_tokens:
        return CompressionResult(
            mode=mode,
            original_input_tokens=original_tokens,
            compressed_input_tokens=original_tokens,
            saved_tokens=0,
            saved_usd=0.0,
            compressed_payload=copy.deepcopy(payload),
        )

    saved_tokens = original_tokens - compressed_tokens
    saved_usd = pricing_catalog.calculate_cost_usd(
        model=model_pricing,
        input_tokens=saved_tokens,
        reasoning_tokens=0,
        output_tokens=0,
    )
    return CompressionResult(
        mode=mode,
        original_input_tokens=original_tokens,
        compressed_input_tokens=compressed_tokens,
        saved_tokens=saved_tokens,
        saved_usd=saved_usd,
        compressed_payload=candidate,
    )
