from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, cast

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from token_calculate.config import AppConfig
from token_calculate.models import (
    DryRunRequest,
    DryRunResult,
    ModelPricing,
    ProviderName,
    SessionSettings,
    SessionSettingsUpdate,
    SessionSummary,
    StepRecord,
)
from token_calculate.pricing import PricingCatalog
from token_calculate.proxy_service import (
    ProxyBlockedError,
    ProxyService,
    UpstreamRequestError,
    validate_session_id,
)
from token_calculate.storage import SQLiteStorage

_GEMINI_ALLOWED_PATH = re.compile(
    r"^/v1beta/models/[A-Za-z0-9._-]+:(generateContent|streamGenerateContent)$"
)
_STATIC_DIR = Path(__file__).resolve().parent / "static"


def _get_service(request: Request) -> ProxyService:
    return cast(ProxyService, request.app.state.proxy_service)


ServiceDep = Annotated[ProxyService, Depends(_get_service)]


async def _parse_bounded_json(request: Request, max_bytes: int) -> dict[str, Any]:
    raw_body = await request.body()
    if len(raw_body) > max_bytes:
        raise HTTPException(status_code=413, detail="Request payload exceeds size limit")
    try:
        parsed = json.loads(raw_body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Malformed JSON request body") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=400, detail="JSON request body must be an object")
    return parsed


def create_app(
    config: AppConfig | None = None,
    proxy_service: ProxyService | None = None,
) -> FastAPI:
    active_config = config or AppConfig.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> Any:
        if proxy_service is not None:
            app.state.proxy_service = proxy_service
            yield
            return

        storage = SQLiteStorage(active_config.db_path, active_config)
        pricing = PricingCatalog.from_file(active_config.pricing_catalog_path)
        service = ProxyService(config=active_config, storage=storage, pricing=pricing)
        app.state.proxy_service = service
        try:
            yield
        finally:
            await service.close()

    app = FastAPI(
        title="Token Calculate Flight Computer",
        version="0.1.0",
        lifespan=lifespan,
    )
    if proxy_service is not None:
        app.state.proxy_service = proxy_service

    allowed_origins = [
        f"http://127.0.0.1:{active_config.port}",
        f"http://localhost:{active_config.port}",
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "PUT", "DELETE"],
        allow_headers=["Content-Type", "X-TC-Session", "X-TC-Compression", "X-TC-CB-Action"],
    )

    if _STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def dashboard_index() -> Response:
        index_path = _STATIC_DIR / "index.html"
        if index_path.exists():
            return FileResponse(index_path)
        return JSONResponse({"service": "token_calculate", "status": "ok"})

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(service: ServiceDep) -> dict[str, Any]:
        sessions = await service.get_sessions()
        return {"status": "ready", "sessions_count": len(sessions)}

    @app.post("/api/dry-run", response_model=DryRunResult)
    async def api_dry_run(body: DryRunRequest, service: ServiceDep) -> DryRunResult:
        try:
            return await service.dry_run(body)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sessions")
    async def api_list_sessions(service: ServiceDep) -> dict[str, tuple[str, ...]]:
        return {"sessions": await service.get_sessions()}

    @app.get("/api/sessions/{session_id}/summary", response_model=SessionSummary)
    async def api_session_summary(session_id: str, service: ServiceDep) -> SessionSummary:
        try:
            return await service.get_session_summary(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/steps", response_model=tuple[StepRecord, ...])
    async def api_session_steps(
        session_id: str,
        service: ServiceDep,
    ) -> tuple[StepRecord, ...]:
        try:
            return await service.get_session_steps(session_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.patch("/api/sessions/{session_id}/settings", response_model=SessionSettings)
    async def api_update_settings(
        session_id: str,
        patch: SessionSettingsUpdate,
        service: ServiceDep,
    ) -> SessionSettings:
        try:
            return await service.update_session_settings(session_id, patch)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/sessions/{session_id}")
    async def api_clear_session(session_id: str, service: ServiceDep) -> dict[str, str]:
        try:
            await service.clear_session(session_id)
            return {"status": "cleared", "session_id": validate_session_id(session_id)}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/sessions/{session_id}/export")
    async def api_export_receipt(
        session_id: str,
        service: ServiceDep,
        format: str = "json",
    ) -> Response:
        if format.lower() not in {"json", "markdown", "md"}:
            raise HTTPException(status_code=400, detail="Format must be json or markdown")
        try:
            content, media_type = await service.export_receipt(session_id, format)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        ext = "md" if format.lower() in {"markdown", "md"} else "json"
        safe_id = validate_session_id(session_id)
        return Response(
            content=content,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="receipt_{safe_id}.{ext}"'
            },
        )

    @app.get("/api/pricing", response_model=tuple[ModelPricing, ...])
    async def api_list_pricing(service: ServiceDep) -> tuple[ModelPricing, ...]:
        return service.pricing.list_models()

    @app.put("/api/pricing", response_model=tuple[ModelPricing, ...])
    async def api_upsert_pricing(
        model: ModelPricing,
        service: ServiceDep,
    ) -> tuple[ModelPricing, ...]:
        return await service.upsert_model_pricing(model)

    @app.get("/api/events")
    async def api_events(service: ServiceDep) -> StreamingResponse:
        queue = service.subscribe_events()

        async def event_stream() -> Any:
            try:
                yield b"event: connected\ndata: {}\n\n"
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                        payload = json.dumps(event["payload"], ensure_ascii=False)
                        yield f"event: {event['type']}\ndata: {payload}\n\n".encode()
                    except TimeoutError:
                        yield b": keepalive\n\n"
            finally:
                service.unsubscribe_events(queue)

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    async def _handle_proxy(
        provider: ProviderName,
        path: str,
        request: Request,
        service: ProxyService,
    ) -> Response:
        payload = await _parse_bounded_json(request, service.config.max_request_body_bytes)
        headers = dict(request.headers)
        query = request.url.query

        try:
            if service.is_stream_request(provider, path, payload):
                stream_gen, stream_headers = await service.stream_proxy(
                    provider, path, query, payload, headers
                )
                return StreamingResponse(
                    stream_gen,
                    media_type="text/event-stream",
                    headers=stream_headers,
                )

            status_code, body, resp_headers, _report = await service.execute_non_stream(
                provider, path, query, payload, headers
            )
            return JSONResponse(status_code=status_code, content=body, headers=resp_headers)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ProxyBlockedError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "error": {
                        "type": "circuit_breaker_blocked",
                        "message": exc.message,
                        "details": exc.details,
                    }
                },
            )
        except UpstreamRequestError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"error": {"type": "upstream_error", "message": exc.message}},
            )

    @app.post("/v1/chat/completions")
    async def proxy_openai_chat(request: Request, service: ServiceDep) -> Response:
        return await _handle_proxy(ProviderName.OPENAI, "/v1/chat/completions", request, service)

    @app.post("/v1/responses")
    async def proxy_openai_responses(request: Request, service: ServiceDep) -> Response:
        return await _handle_proxy(ProviderName.OPENAI, "/v1/responses", request, service)

    @app.post("/v1/messages")
    async def proxy_anthropic_messages(request: Request, service: ServiceDep) -> Response:
        return await _handle_proxy(ProviderName.ANTHROPIC, "/v1/messages", request, service)

    @app.post("/v1beta/{subpath:path}")
    async def proxy_gemini(
        subpath: str,
        request: Request,
        service: ServiceDep,
    ) -> Response:
        full_path = f"/v1beta/{subpath}"
        if not _GEMINI_ALLOWED_PATH.match(full_path):
            raise HTTPException(status_code=404, detail="Unsupported Gemini proxy endpoint")
        return await _handle_proxy(ProviderName.GEMINI, full_path, request, service)

    return app
