from __future__ import annotations

import copy
import json

import pytest

from token_calculate.compressor import compress_payload
from token_calculate.models import CompressionMode, ProviderName
from token_calculate.pricing import DEFAULT_MODEL_PRICING, PricingCatalog


@pytest.mark.unit
def test_compress_payload_off_preserves_original_and_saves_zero() -> None:
    catalog = PricingCatalog(DEFAULT_MODEL_PRICING)
    model = catalog.get_model("o3-mini", ProviderName.OPENAI)
    payload = {
        "model": "o3-mini",
        "messages": [{"role": "tool", "content": '{\n  "a": 1,\n  "b": 2\n}'}],
    }
    snapshot = copy.deepcopy(payload)

    result = compress_payload(payload, ProviderName.OPENAI, CompressionMode.OFF, model, catalog)

    assert payload == snapshot
    assert result.saved_tokens == 0
    assert result.saved_usd == 0.0
    assert result.compressed_payload == payload


@pytest.mark.unit
def test_compress_payload_safe_minify_compacts_tool_json_and_whitespace() -> None:
    catalog = PricingCatalog(DEFAULT_MODEL_PRICING)
    model = catalog.get_model("o3-mini", ProviderName.OPENAI)
    pretty_json = json.dumps(
        {"items": [{"id": i, "name": f"item_{i}"} for i in range(15)]},
        indent=4,
    )
    payload = {
        "model": "o3-mini",
        "messages": [
            {"role": "system", "content": "Be concise.\n\n\n\nAlways verify."},
            {"role": "tool", "content": pretty_json},
        ],
    }
    snapshot = copy.deepcopy(payload)

    result = compress_payload(
        payload, ProviderName.OPENAI, CompressionMode.SAFE_MINIFY, model, catalog
    )

    assert payload == snapshot
    assert result.saved_tokens > 0
    assert result.saved_usd > 0.0
    assert "\n" not in result.compressed_payload["messages"][1]["content"]
    assert "\n\n\n" not in result.compressed_payload["messages"][0]["content"]


@pytest.mark.unit
def test_compress_payload_aggressive_compacts_old_turns_and_preserves_recent() -> None:
    catalog = PricingCatalog(DEFAULT_MODEL_PRICING)
    model = catalog.get_model("o3-mini", ProviderName.OPENAI)
    long_old_tool = "x" * 2400
    messages = [{"role": "system", "content": "System prompt stays intact."}]
    messages.append({"role": "tool", "content": long_old_tool})
    for idx in range(5):
        messages.append({"role": "user", "content": f"Recent user turn {idx}"})
    payload = {"model": "o3-mini", "messages": messages}

    result = compress_payload(
        payload, ProviderName.OPENAI, CompressionMode.AGGRESSIVE, model, catalog
    )

    assert result.saved_tokens > 100
    compacted_old = result.compressed_payload["messages"][1]["content"]
    assert "[compacted " in compacted_old
    assert result.compressed_payload["messages"][-1]["content"] == "Recent user turn 4"


@pytest.mark.unit
def test_compress_payload_aggressive_preserves_paths_errors_exit_codes_and_decisions() -> None:
    catalog = PricingCatalog(DEFAULT_MODEL_PRICING)
    model = catalog.get_model("o3-mini", ProviderName.OPENAI)
    filler = "\n".join(f"verbose log noise line {i} " + ("z" * 40) for i in range(30))
    old_output = (
        "Starting diagnostic run...\n"
        + filler
        + "\nError: AssertionError in src/token_calculate/proxy_service.py:142\n"
        + "Command exited with code 1\n"
        + "Decision: Keep Circuit Breaker in block mode for tool loops.\n"
        + filler
        + "\nDiagnostic finished."
    )
    payload = {
        "model": "o3-mini",
        "messages": [
            {"role": "system", "content": "Always preserve diagnostics."},
            {"role": "tool", "content": old_output},
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "content": "Turn 2"},
            {"role": "user", "content": "Turn 3"},
            {"role": "assistant", "content": "Turn 4"},
        ],
    }
    snapshot = copy.deepcopy(payload)

    result = compress_payload(
        payload, ProviderName.OPENAI, CompressionMode.AGGRESSIVE, model, catalog
    )

    assert payload == snapshot
    compacted = result.compressed_payload["messages"][1]["content"]
    assert "src/token_calculate/proxy_service.py:142" in compacted
    assert "Command exited with code 1" in compacted
    assert "Decision: Keep Circuit Breaker in block mode" in compacted
    assert result.saved_tokens > 0
    assert result.saved_usd > 0.0


@pytest.mark.unit
def test_compress_payload_minifies_gemini_function_response_dict() -> None:
    catalog = PricingCatalog(DEFAULT_MODEL_PRICING)
    model = catalog.get_model("gemini-3.1-flash-lite", ProviderName.GEMINI)
    pretty_json = json.dumps({"rows": [{"id": i, "ok": True} for i in range(12)]}, indent=4)
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "name": "query_db",
                            "response": {"result": pretty_json},
                        }
                    }
                ],
            }
        ]
    }

    result = compress_payload(
        payload, ProviderName.GEMINI, CompressionMode.SAFE_MINIFY, model, catalog
    )

    assert result.saved_tokens > 0
    compressed_str = result.compressed_payload["contents"][0]["parts"][0]["functionResponse"][
        "response"
    ]["result"]
    assert "\n" not in compressed_str
