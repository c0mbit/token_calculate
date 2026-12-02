from __future__ import annotations

import pytest

from token_calculate.circuit_breaker import canonicalize_tool_signature
from token_calculate.models import TokenizerStrategy
from token_calculate.providers.anthropic_adapter import AnthropicAdapter
from token_calculate.providers.base import StreamAccumulator
from token_calculate.providers.gemini_adapter import GeminiAdapter
from token_calculate.providers.openai_adapter import OpenAIAdapter


@pytest.mark.unit
def test_openai_adapter_parses_chat_and_stream_usage() -> None:
    adapter = OpenAIAdapter()
    response_json = {
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 90,
            "prompt_tokens_details": {"cached_tokens": 20},
            "completion_tokens_details": {"reasoning_tokens": 60},
        },
        "choices": [
            {
                "message": {
                    "content": "Final answer",
                    "tool_calls": [
                        {"function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}
                    ],
                }
            }
        ],
    }

    parsed = adapter.parse_response(response_json, TokenizerStrategy.TIKTOKEN_O200K)
    assert parsed.input_tokens == 120
    assert parsed.reasoning_tokens == 60
    assert parsed.output_tokens == 30
    assert parsed.cached_input_tokens == 20
    assert len(parsed.tool_signatures) == 1

    state = StreamAccumulator()
    adapter.parse_stream_event(
        None,
        {"choices": [{"delta": {"reasoning_content": "step1", "content": "ok"}}]},
        state,
    )
    adapter.parse_stream_event(
        None,
        {
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 15,
                "completion_tokens_details": {"reasoning_tokens": 10},
            }
        },
        state,
    )
    stream_usage = state.to_usage(50, TokenizerStrategy.TIKTOKEN_O200K, canonicalize_tool_signature)
    assert stream_usage.input_tokens == 50
    assert stream_usage.reasoning_tokens == 10
    assert stream_usage.output_tokens == 5


@pytest.mark.unit
def test_anthropic_adapter_separates_thinking_and_tool_use() -> None:
    adapter = AnthropicAdapter()
    response_json = {
        "usage": {"input_tokens": 200, "output_tokens": 120, "cache_read_input_tokens": 50},
        "content": [
            {"type": "thinking", "thinking": "Let me evaluate every case carefully."},
            {"type": "text", "text": "Done."},
            {"type": "tool_use", "name": "read_file", "input": {"path": "a.py"}},
        ],
    }

    parsed = adapter.parse_response(response_json, TokenizerStrategy.ANTHROPIC_CALIBRATED)
    assert parsed.input_tokens == 200
    assert parsed.cached_input_tokens == 50
    assert parsed.reasoning_tokens is not None and parsed.reasoning_tokens > 0
    assert parsed.output_tokens is not None
    assert parsed.reasoning_tokens + parsed.output_tokens == 120
    assert len(parsed.tool_signatures) == 1

    state = StreamAccumulator()
    adapter.parse_stream_event("message_start", {"message": {"usage": {"input_tokens": 80}}}, state)
    adapter.parse_stream_event(
        "content_block_start",
        {"index": 0, "content_block": {"type": "thinking"}},
        state,
    )
    adapter.parse_stream_event(
        "content_block_delta",
        {"index": 0, "delta": {"type": "thinking_delta", "thinking": "Thinking..."}},
        state,
    )
    adapter.parse_stream_event(
        "content_block_start",
        {"index": 1, "content_block": {"type": "tool_use", "name": "ping"}},
        state,
    )
    adapter.parse_stream_event(
        "content_block_delta",
        {"index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"x":1}'}},
        state,
    )
    adapter.parse_stream_event("content_block_stop", {"index": 1}, state)
    adapter.parse_stream_event("message_delta", {"usage": {"output_tokens": 25}}, state)
    stream_usage = state.to_usage(
        80, TokenizerStrategy.ANTHROPIC_CALIBRATED, canonicalize_tool_signature
    )
    assert stream_usage.input_tokens == 80
    assert len(stream_usage.tool_signatures) == 1


@pytest.mark.unit
def test_gemini_adapter_parses_thoughts_and_function_calls() -> None:
    adapter = GeminiAdapter()
    model_id = adapter.extract_model_id("/v1beta/models/gemini-2.5-pro:streamGenerateContent", {})
    assert model_id == "gemini-2.5-pro"
    assert adapter.is_stream_request("/v1beta/models/gemini-2.5-pro:streamGenerateContent", {})

    response_json = {
        "usageMetadata": {
            "promptTokenCount": 300,
            "thoughtsTokenCount": 110,
            "candidatesTokenCount": 40,
            "cachedContentTokenCount": 30,
        },
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"thought": True, "text": "Internal reasoning"},
                        {"text": "Visible answer"},
                        {"functionCall": {"name": "run_sql", "args": {"q": "SELECT 1"}}},
                    ]
                }
            }
        ],
    }

    parsed = adapter.parse_response(response_json, TokenizerStrategy.GEMINI_CALIBRATED)
    assert parsed.input_tokens == 300
    assert parsed.reasoning_tokens == 110
    assert parsed.output_tokens == 40
    assert parsed.cached_input_tokens == 30
    assert len(parsed.tool_signatures) == 1
