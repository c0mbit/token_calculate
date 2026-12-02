from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator

from token_calculate.models import CircuitBreakerAction, CompressionMode


def _validate_http_url(value: str) -> str:
    parsed = urlparse(value.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Invalid upstream URL: {value}")
    return value.strip().rstrip("/")


class AppConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8787, ge=1, le=65535)
    db_path: Path = Field(default=Path("token_calculate.db"))
    pricing_catalog_path: Path = Field(default=Path("pricing_catalog.json"))
    default_session_budget_usd: float = Field(default=5.0, ge=0.0)
    default_compression_mode: CompressionMode = Field(default=CompressionMode.SAFE_MINIFY)
    default_circuit_breaker_action: CircuitBreakerAction = Field(
        default=CircuitBreakerAction.WARN
    )
    max_reasoning_tokens: int = Field(default=16000, ge=1)
    max_identical_tool_calls: int = Field(default=3, ge=2, le=50)
    max_thinking_to_output_ratio: float = Field(default=6.0, ge=0.5, le=100.0)
    context_warning_threshold_pct: float = Field(default=70.0, ge=1.0, le=99.0)
    context_critical_threshold_pct: float = Field(default=80.0, ge=1.0, le=100.0)
    privacy_mode: bool = Field(default=False)
    max_request_body_bytes: int = Field(default=10_485_760, ge=1024, le=104_857_600)
    upstream_timeout_seconds: float = Field(default=120.0, ge=1.0, le=600.0)
    openai_base_url: str = Field(default="https://api.openai.com")
    anthropic_base_url: str = Field(default="https://api.anthropic.com")
    gemini_base_url: str = Field(default="https://generativelanguage.googleapis.com")

    @field_validator("host")
    @classmethod
    def validate_localhost_binding(cls, value: str) -> str:
        normalized = value.strip()
        if normalized not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Host must remain bound to localhost (127.0.0.1, localhost, or ::1)")
        return normalized

    @field_validator("openai_base_url", "anthropic_base_url", "gemini_base_url")
    @classmethod
    def validate_upstream_urls(cls, value: str) -> str:
        return _validate_http_url(value)

    @field_validator("context_critical_threshold_pct")
    @classmethod
    def validate_critical_above_warning(cls, value: float, info: object) -> float:
        data = getattr(info, "data", {})
        warning = data.get("context_warning_threshold_pct", 70.0)
        if value < warning:
            raise ValueError("Critical context threshold must be >= warning threshold")
        return value

    @classmethod
    def from_env(cls, base_dir: Path | None = None) -> AppConfig:
        root = base_dir if base_dir is not None else Path.cwd()
        return cls(
            host=os.environ.get("TC_HOST", "127.0.0.1"),
            port=int(os.environ.get("TC_PORT", "8787")),
            db_path=Path(os.environ.get("TC_DB_PATH", str(root / "token_calculate.db"))),
            pricing_catalog_path=Path(
                os.environ.get("TC_PRICING_PATH", str(root / "pricing_catalog.json"))
            ),
            default_session_budget_usd=float(os.environ.get("TC_BUDGET_USD", "5.0")),
            default_compression_mode=CompressionMode(
                os.environ.get("TC_COMPRESSION_MODE", CompressionMode.SAFE_MINIFY.value)
            ),
            default_circuit_breaker_action=CircuitBreakerAction(
                os.environ.get("TC_CB_ACTION", CircuitBreakerAction.WARN.value)
            ),
            max_reasoning_tokens=int(os.environ.get("TC_MAX_REASONING_TOKENS", "16000")),
            max_identical_tool_calls=int(os.environ.get("TC_MAX_IDENTICAL_TOOLS", "3")),
            max_thinking_to_output_ratio=float(os.environ.get("TC_MAX_WATER_RATIO", "6.0")),
            privacy_mode=os.environ.get("TC_PRIVACY_MODE", "false").lower() in {"1", "true", "yes"},
            openai_base_url=os.environ.get("TC_OPENAI_BASE_URL", "https://api.openai.com"),
            anthropic_base_url=os.environ.get(
                "TC_ANTHROPIC_BASE_URL", "https://api.anthropic.com"
            ),
            gemini_base_url=os.environ.get(
                "TC_GEMINI_BASE_URL", "https://generativelanguage.googleapis.com"
            ),
        )
