from __future__ import annotations

import pytest

from token_calculate.models import ProviderName, TokenizerStrategy
from token_calculate.tokenizer import count_payload_components, count_text_tokens


@pytest.mark.unit
def test_count_text_tokens_handles_empty_and_unicode() -> None:
    empty_count = count_text_tokens("", TokenizerStrategy.TIKTOKEN_O200K)
    unicode_count = count_text_tokens(
        "Привет мир 🚀 token_calculate",
        TokenizerStrategy.TIKTOKEN_O200K,
    )

    assert empty_count == 0
    assert unicode_count > 0


@pytest.mark.unit
def test_count_payload_components_openai_breaks_down_all_categories() -> None:
    payload = {
        "model": "o3-mini",
        "messages": [
            {"role": "system", "content": "Follow strict coding standards."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Analyze this screenshot."},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                ],
            },
        ],
        "tools": [
            {
                "type": "function",
                "function": {"name": "search", "parameters": {"type": "object"}},
            }
        ],
        "temperature": 0.2,
    }

    breakdown = count_payload_components(
        payload, ProviderName.OPENAI, TokenizerStrategy.TIKTOKEN_O200K
    )

    assert breakdown.system_prompt > 0
    assert breakdown.conversation_history > 0
    assert breakdown.tool_schemas > 0
    assert breakdown.attached_files == 256
    assert breakdown.other > 0
    assert breakdown.total_tokens == (
        breakdown.system_prompt
        + breakdown.conversation_history
        + breakdown.tool_schemas
        + breakdown.attached_files
        + breakdown.other
    )
    pct_sum = (
        breakdown.system_prompt_pct
        + breakdown.conversation_history_pct
        + breakdown.tool_schemas_pct
        + breakdown.attached_files_pct
        + breakdown.other_pct
    )
    assert 99.9 <= pct_sum <= 100.1


@pytest.mark.unit
def test_count_payload_components_anthropic_and_gemini() -> None:
    anthropic_payload = {
        "system": "System instructions",
        "messages": [{"role": "user", "content": "Hello Claude"}],
        "tools": [{"name": "bash", "input_schema": {"type": "object"}}],
    }
    gemini_payload = {
        "systemInstruction": {"parts": [{"text": "System instructions"}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": "Hello Gemini"},
                    {"inlineData": {"mimeType": "image/png", "data": "abc"}},
                ],
            }
        ],
        "tools": [{"functionDeclarations": [{"name": "lookup"}]}],
    }

    anth = count_payload_components(
        anthropic_payload, ProviderName.ANTHROPIC, TokenizerStrategy.ANTHROPIC_CALIBRATED
    )
    gem = count_payload_components(
        gemini_payload, ProviderName.GEMINI, TokenizerStrategy.GEMINI_CALIBRATED
    )

    assert anth.system_prompt > 0
    assert anth.conversation_history > 0
    assert anth.tool_schemas > 0
    assert gem.system_prompt > 0
    assert gem.conversation_history > 0
    assert gem.attached_files == 256
    assert gem.tool_schemas > 0


@pytest.mark.unit
def test_calibrated_gemini_and_anthropic_counters_within_tolerance() -> None:
    gemini_calibration_cases = [
        ({"contents": [{"role": "user", "parts": [{"text": "ping"}]}]}, 2),
        (
            {
                "contents": [
                    {
                        "role": "user",
                        "parts": [{"text": "Explain HTTP 429 retry-after in one sentence."}],
                    }
                ]
            },
            14,
        ),
        (
            {
                "systemInstruction": {
                    "parts": [
                        {
                            "text": (
                                "Ты строгий агент финконтроля LLM-запросов. "
                                "Всегда проверяй бюджет."
                            )
                        }
                    ]
                },
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": (
                                    "Посчитай стоимость сессии и предупреди при "
                                    "заполнении окна на 80%."
                                )
                            }
                        ],
                    }
                ],
            },
            42,
        ),
        (
            {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {
                                "text": (
                                    "Analyze latency p95=142ms, error_rate=0.02%, "
                                    "tokens=18420, cost=$0.0421 across shard_01..shard_16. "
                                    * 25
                                )
                            }
                        ],
                    }
                ]
            },
            1177,
        ),
    ]

    for payload, expected_api_tokens in gemini_calibration_cases:
        estimated = count_payload_components(
            payload, ProviderName.GEMINI, TokenizerStrategy.GEMINI_CALIBRATED
        ).total_tokens
        rel_error = abs(estimated - expected_api_tokens) / expected_api_tokens
        assert rel_error <= 0.12

    anth_text = count_text_tokens(
        "def calc(x: int) -> int: return x * 2", TokenizerStrategy.ANTHROPIC_CALIBRATED
    )
    cl100k_text = count_text_tokens(
        "def calc(x: int) -> int: return x * 2", TokenizerStrategy.TIKTOKEN_CL100K
    )
    assert anth_text >= cl100k_text
