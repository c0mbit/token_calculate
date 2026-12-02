from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict

from token_calculate.models import ProviderName, TokenizerStrategy, ToolCallSignature
from token_calculate.tokenizer import count_text_tokens


class ParsedUpstreamUsage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input_tokens: int | None = None
    reasoning_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int = 0
    output_text: str = ""
    reasoning_text: str = ""
    tool_signatures: tuple[ToolCallSignature, ...] = ()


@dataclass
class StreamAccumulator:
    input_tokens: int | None = None
    reasoning_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int = 0
    output_chunks: list[str] = field(default_factory=list)
    reasoning_chunks: list[str] = field(default_factory=list)
    tool_buffers: dict[str, tuple[str, list[str]]] = field(default_factory=dict)
    completed_signatures: list[ToolCallSignature] = field(default_factory=list)
    active_block_types: dict[int, str] = field(default_factory=dict)

    def to_usage(
        self,
        fallback_input_tokens: int,
        strategy: TokenizerStrategy,
        canonicalize_fn: Any,
    ) -> ParsedUpstreamUsage:
        reasoning_text = "".join(self.reasoning_chunks)
        output_text = "".join(self.output_chunks)

        resolved_input = (
            self.input_tokens if self.input_tokens is not None else fallback_input_tokens
        )
        resolved_reasoning = (
            self.reasoning_tokens
            if self.reasoning_tokens is not None
            else count_text_tokens(reasoning_text, strategy)
        )
        resolved_output = (
            self.output_tokens
            if self.output_tokens is not None
            else count_text_tokens(output_text, strategy)
        )

        signatures = list(self.completed_signatures)
        for _key, (name, arg_parts) in self.tool_buffers.items():
            if name:
                signatures.append(canonicalize_fn(name, "".join(arg_parts)))

        return ParsedUpstreamUsage(
            input_tokens=resolved_input,
            reasoning_tokens=resolved_reasoning,
            output_tokens=resolved_output,
            cached_input_tokens=self.cached_input_tokens,
            output_text=output_text,
            reasoning_text=reasoning_text,
            tool_signatures=tuple(signatures),
        )


class ProviderAdapter(ABC):
    provider: ProviderName

    @abstractmethod
    def extract_model_id(self, path: str, payload: dict[str, Any]) -> str:
        raise NotImplementedError

    @abstractmethod
    def is_stream_request(self, path: str, payload: dict[str, Any]) -> bool:
        raise NotImplementedError

    @abstractmethod
    def prepare_upstream_payload(
        self,
        payload: dict[str, Any],
        is_stream: bool,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def build_upstream_url(self, base_url: str, path: str, query: str) -> str:
        raise NotImplementedError

    @abstractmethod
    def parse_response(
        self,
        response_json: dict[str, Any],
        strategy: TokenizerStrategy,
    ) -> ParsedUpstreamUsage:
        raise NotImplementedError

    @abstractmethod
    def parse_stream_event(
        self,
        event_name: str | None,
        data_json: dict[str, Any],
        state: StreamAccumulator,
    ) -> None:
        raise NotImplementedError
