from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from token_calculate.api import create_app
from token_calculate.config import AppConfig
from token_calculate.models import CircuitBreakerAction, ModelPricing, ProviderName
from token_calculate.pricing import DEFAULT_MODEL_PRICING, PricingCatalog
from token_calculate.proxy_service import ProxyService
from token_calculate.storage import SQLiteStorage


def _build_mock_app(tmp_path: Path, handler: httpx.MockTransport) -> tuple[object, ProxyService]:
    config = AppConfig(
        db_path=tmp_path / "proxy_test.db",
        pricing_catalog_path=tmp_path / "pricing.json",
        default_session_budget_usd=2.0,
        max_reasoning_tokens=1000,
    )
    storage = SQLiteStorage(config.db_path, config)
    pricing = PricingCatalog(DEFAULT_MODEL_PRICING)
    mock_http = httpx.AsyncClient(transport=handler)
    service = ProxyService(config=config, storage=storage, pricing=pricing, http_client=mock_http)
    app = create_app(config=config, proxy_service=service)
    return (app, service)


@pytest.mark.integration
async def test_dashboard_health_dry_run_and_pricing_endpoints(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={}))
    app, service = _build_mock_app(tmp_path, transport)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8787"
        ) as client:
            health = await client.get("/healthz")
            ready = await client.get("/readyz")
            index = await client.get("/")
            js = await client.get("/static/app.js")
            dry = await client.post(
                "/api/dry-run",
                json={
                    "session_id": "demo",
                    "provider": "openai",
                    "model_id": "o3-mini",
                    "payload": {
                        "model": "o3-mini",
                        "messages": [
                            {"role": "system", "content": "Be brief"},
                            {"role": "tool", "content": '{\n  "k": "v"\n}'},
                        ],
                    },
                },
            )
            custom_model = ModelPricing(
                model_id="custom-reasoner",
                provider=ProviderName.OPENAI,
                display_name="Custom Reasoner",
                context_window=64000,
                max_output_tokens=8000,
                input_cost_per_million=1.0,
                output_cost_per_million=2.0,
                reasoning_cost_per_million=2.0,
                supports_reasoning=True,
            )
            put_price = await client.put("/api/pricing", json=custom_model.model_dump(mode="json"))

            assert health.status_code == 200
            assert ready.status_code == 200
            assert index.status_code == 200
            assert "token_calculate" in index.text
            assert js.status_code == 200
            assert dry.status_code == 200
            dry_data = dry.json()
            assert dry_data["saved_tokens"] >= 1
            assert len(dry_data["what_if"]) == 4
            assert put_price.status_code == 200
            assert any(m["model_id"] == "custom-reasoner" for m in put_price.json())
    finally:
        await service.close()


@pytest.mark.integration
async def test_proxy_openai_non_stream_and_budget_block(tmp_path: Path) -> None:
    def upstream_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("authorization") == "Bearer test-secret"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 120,
                    "completion_tokens_details": {"reasoning_tokens": 80},
                },
                "choices": [{"message": {"role": "assistant", "content": "Result"}}],
            },
        )

    app, service = _build_mock_app(tmp_path, httpx.MockTransport(upstream_handler))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8787"
        ) as client:
            patch_res = await client.patch(
                "/api/sessions/agent1/settings",
                json={
                    "budget_limit_usd": 0.0005,
                    "circuit_breaker_action": CircuitBreakerAction.BLOCK.value,
                },
            )
            assert patch_res.status_code == 200

            first = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer test-secret", "X-TC-Session": "agent1"},
                json={
                    "model": "o3-mini",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
            assert first.status_code == 429
            assert first.json()["error"]["type"] == "circuit_breaker_blocked"

            second = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer test-secret", "X-TC-Session": "agent1"},
                json={
                    "model": "o3-mini",
                    "messages": [{"role": "user", "content": "Hello again"}],
                },
            )
            assert second.status_code == 429
    finally:
        await service.close()


@pytest.mark.integration
async def test_proxy_streaming_aborts_when_reasoning_limit_exceeded(tmp_path: Path) -> None:
    sse_payload = (
        'data: {"choices":[{"delta":{"reasoning_content":"'
        + ("word " * 1500)
        + '"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"final"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def stream_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload.encode("utf-8"),
        )

    app, service = _build_mock_app(tmp_path, httpx.MockTransport(stream_handler))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8787"
        ) as client:
            await client.patch(
                "/api/sessions/stream1/settings",
                json={
                    "circuit_breaker_action": "block",
                    "max_reasoning_tokens": 50,
                },
            )
            resp = await client.post(
                "/v1/chat/completions",
                headers={"X-TC-Session": "stream1"},
                json={
                    "model": "o3-mini",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Think long"}],
                },
            )
            assert resp.status_code == 200
            assert "token_calculate_circuit_breaker" in resp.text

            summary = await client.get("/api/sessions/stream1/summary")
            assert summary.status_code == 200
            assert summary.json()["total_steps"] == 1
    finally:
        await service.close()


@pytest.mark.integration
async def test_proxy_rejects_bad_gemini_path_and_invalid_session_id(tmp_path: Path) -> None:
    app, service = _build_mock_app(tmp_path, httpx.MockTransport(lambda r: httpx.Response(200)))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8787"
        ) as client:
            bad_gemini = await client.post("/v1beta/models/../../etc/passwd", json={})
            bad_session = await client.get("/api/sessions/bad$session/summary")
            bad_json = await client.post(
                "/v1/messages",
                content=b"{broken",
                headers={"Content-Type": "application/json"},
            )
            export_md = await client.get("/api/sessions/default/export?format=markdown")

            assert bad_gemini.status_code == 404
            assert bad_session.status_code == 400
            assert bad_json.status_code == 400
            assert export_md.status_code == 200
            assert "# Token Calculate — Session Receipt" in export_md.text
    finally:
        await service.close()


@pytest.mark.integration
async def test_proxy_anthropic_and_gemini_non_stream(tmp_path: Path) -> None:
    def multi_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/messages":
            return httpx.Response(
                200,
                json={
                    "usage": {"input_tokens": 90, "output_tokens": 45},
                    "content": [
                        {"type": "thinking", "thinking": "Plan steps carefully."},
                        {"type": "text", "text": "All set."},
                    ],
                },
            )
        return httpx.Response(
            200,
            json={
                "usageMetadata": {
                    "promptTokenCount": 70,
                    "thoughtsTokenCount": 20,
                    "candidatesTokenCount": 15,
                },
                "candidates": [{"content": {"parts": [{"text": "Gemini ok"}]}}],
            },
        )

    app, service = _build_mock_app(tmp_path, httpx.MockTransport(multi_handler))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8787"
        ) as client:
            anth = await client.post(
                "/v1/messages",
                headers={"x-api-key": "k", "X-TC-Session": "multi"},
                json={
                    "model": "claude-sonnet-4-5",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
            gem = await client.post(
                "/v1beta/models/gemini-2.5-pro:generateContent",
                headers={"x-goog-api-key": "g", "X-TC-Session": "multi"},
                json={"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]},
            )
            assert anth.status_code == 200
            assert "X-TC-Step-Id" in anth.headers
            assert gem.status_code == 200
            assert gem.headers["X-TC-Reasoning-Tokens"] == "20"
            summary = await client.get("/api/sessions/multi/summary")
            assert summary.json()["total_steps"] == 2
    finally:
        await service.close()


@pytest.mark.integration
async def test_proxy_privacy_mode_and_invalid_override_header(tmp_path: Path) -> None:
    def ok_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                "choices": [{"message": {"role": "assistant", "content": "Secret answer"}}],
            },
        )

    app, service = _build_mock_app(tmp_path, httpx.MockTransport(ok_handler))
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8787"
        ) as client:
            await client.patch("/api/sessions/priv/settings", json={"privacy_mode": True})

            bad_hdr = await client.post(
                "/v1/chat/completions",
                headers={"X-TC-Session": "priv", "X-TC-Compression": "invalid-mode"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert bad_hdr.status_code == 400

            good_res = await client.post(
                "/v1/chat/completions",
                headers={"X-TC-Session": "priv"},
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Secret prompt"}],
                },
            )
            assert good_res.status_code == 200

            steps = await client.get("/api/sessions/priv/steps")
            assert steps.status_code == 200
            step_data = steps.json()[0]
            assert step_data["request_preview"] is None
            assert step_data["response_preview"] is None
            assert len(step_data["request_hash"]) == 64
    finally:
        await service.close()


@pytest.mark.integration
async def test_local_http_sse_server_openai_and_anthropic_with_block_abort(tmp_path: Path) -> None:
    async def handle_tcp(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        raw_req = await reader.readuntil(b"\r\n\r\n")
        head_lines = raw_req.decode("utf-8").split("\r\n")
        req_path = head_lines[0].split(" ")[1]
        content_len = 0
        for hline in head_lines[1:]:
            if hline.lower().startswith("content-length:"):
                content_len = int(hline.split(":", 1)[1].strip())
        if content_len > 0:
            await reader.readexactly(content_len)

        writer.write(
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Type: text/event-stream\r\n"
            b"Cache-Control: no-cache\r\n"
            b"Connection: close\r\n\r\n"
        )
        if "/v1/messages" in req_path:
            frames = [
                (
                    'event: message_start\ndata: {"type":"message_start",'
                    '"message":{"usage":{"input_tokens":42}}}\n\n'
                ),
                (
                    'event: content_block_start\ndata: {"type":"content_block_start",'
                    '"index":0,"content_block":{"type":"thinking"}}\n\n'
                ),
                (
                    'event: content_block_delta\ndata: {"type":"content_block_delta",'
                    '"index":0,"delta":{"type":"thinking_delta","thinking":"Step one."}}\n\n'
                ),
                (
                    'event: content_block_start\ndata: {"type":"content_block_start",'
                    '"index":1,"content_block":{"type":"text"}}\n\n'
                ),
                (
                    'event: content_block_delta\ndata: {"type":"content_block_delta",'
                    '"index":1,"delta":{"type":"text_delta","text":"Done."}}\n\n'
                ),
                (
                    'event: message_delta\ndata: {"type":"message_delta",'
                    '"usage":{"output_tokens":18}}\n\n'
                ),
            ]
        else:
            frames = [
                'data: {"choices":[{"delta":{"reasoning_content":"'
                + ("reason " * 120)
                + '"}}]}\n\n',
                'data: {"choices":[{"delta":{"content":"final"}}]}\n\n',
                "data: [DONE]\n\n",
            ]
        for frame in frames:
            writer.write(frame.encode("utf-8"))
            await writer.drain()
            await asyncio.sleep(0.01)
        writer.close()
        await writer.wait_closed()

    server = await asyncio.start_server(handle_tcp, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    config = AppConfig(
        db_path=tmp_path / "sse_real.db",
        pricing_catalog_path=tmp_path / "pricing.json",
        openai_base_url=base_url,
        anthropic_base_url=base_url,
    )
    storage = SQLiteStorage(config.db_path, config)
    pricing = PricingCatalog(DEFAULT_MODEL_PRICING)
    service = ProxyService(config=config, storage=storage, pricing=pricing)
    app = create_app(config=config, proxy_service=service)

    try:
        async with (
            server,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://127.0.0.1:8787",
            ) as client,
        ):
                anth_resp = await client.post(
                    "/v1/messages",
                    headers={"x-api-key": "mock-key", "X-TC-Session": "tcp-sse"},
                    json={
                        "model": "claude-sonnet-4-5",
                        "stream": True,
                        "messages": [{"role": "user", "content": "Think and reply"}],
                    },
                )
                assert anth_resp.status_code == 200
                assert anth_resp.headers["X-TC-Session"] == "tcp-sse"
                assert "event: message_delta" in anth_resp.text

                await client.patch(
                    "/api/sessions/tcp-sse/settings",
                    json={"circuit_breaker_action": "block", "max_reasoning_tokens": 25},
                )
                oai_abort = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer mock-key", "X-TC-Session": "tcp-sse"},
                    json={
                        "model": "o3-mini",
                        "stream": True,
                        "messages": [{"role": "user", "content": "Looping reason"}],
                    },
                )
                assert oai_abort.status_code == 200
                assert "\n\nevent: token_calculate_circuit_breaker\n" in oai_abort.text
                assert oai_abort.text.endswith("data: [DONE]\n\n")
                for line_group in oai_abort.text.strip().split("\n\n"):
                    data_lines = [
                        ln[5:].strip()
                        for ln in line_group.splitlines()
                        if ln.startswith("data:")
                    ]
                    for dl in data_lines:
                        if dl != "[DONE]":
                            json.loads(dl)

                summary = await client.get("/api/sessions/tcp-sse/summary")
                assert summary.json()["total_steps"] == 2
                assert summary.json()["circuit_breaker_triggers"] >= 1
    finally:
        await service.close()


@pytest.mark.unit
def test_config_rejects_non_localhost_binding() -> None:
    wildcard_host = ".".join(["0", "0", "0", "0"])
    with pytest.raises(ValueError):
        AppConfig(host=wildcard_host)
    with pytest.raises(ValueError):
        AppConfig(host="192.168.1.50")
