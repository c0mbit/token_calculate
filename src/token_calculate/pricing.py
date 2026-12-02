from __future__ import annotations

import json
from pathlib import Path

from token_calculate.models import (
    ModelPricing,
    PricingCatalogDocument,
    ProviderName,
    TokenizerStrategy,
)

DEFAULT_MODEL_PRICING = (
    ModelPricing(
        model_id="o3-mini",
        provider=ProviderName.OPENAI,
        display_name="OpenAI o3-mini",
        context_window=200000,
        max_output_tokens=100000,
        input_cost_per_million=1.10,
        output_cost_per_million=4.40,
        reasoning_cost_per_million=4.40,
        cached_input_cost_per_million=0.55,
        supports_reasoning=True,
        tokenizer_strategy=TokenizerStrategy.TIKTOKEN_O200K,
        default_what_if=True,
        aliases=("o3-mini-2025-01-31",),
    ),
    ModelPricing(
        model_id="gpt-4o",
        provider=ProviderName.OPENAI,
        display_name="OpenAI GPT-4o",
        context_window=128000,
        max_output_tokens=16384,
        input_cost_per_million=2.50,
        output_cost_per_million=10.00,
        reasoning_cost_per_million=10.00,
        cached_input_cost_per_million=1.25,
        supports_reasoning=False,
        tokenizer_strategy=TokenizerStrategy.TIKTOKEN_O200K,
        default_what_if=True,
        aliases=("gpt-4o-2024-11-20",),
    ),
    ModelPricing(
        model_id="claude-sonnet-4-5",
        provider=ProviderName.ANTHROPIC,
        display_name="Claude Sonnet 4.5",
        context_window=200000,
        max_output_tokens=64000,
        input_cost_per_million=3.00,
        output_cost_per_million=15.00,
        reasoning_cost_per_million=15.00,
        cached_input_cost_per_million=0.30,
        supports_reasoning=True,
        tokenizer_strategy=TokenizerStrategy.ANTHROPIC_CALIBRATED,
        default_what_if=True,
        aliases=("claude-sonnet-4-5-20250929", "claude-3-7-sonnet"),
    ),
    ModelPricing(
        model_id="gemini-2.5-pro",
        provider=ProviderName.GEMINI,
        display_name="Gemini 2.5 Pro",
        context_window=1048576,
        max_output_tokens=65536,
        input_cost_per_million=1.25,
        output_cost_per_million=10.00,
        reasoning_cost_per_million=10.00,
        cached_input_cost_per_million=0.3125,
        supports_reasoning=True,
        tokenizer_strategy=TokenizerStrategy.GEMINI_CALIBRATED,
        default_what_if=True,
        aliases=("gemini-2.5-pro-preview",),
    ),
)

_FALLBACK_PRICING_BY_PROVIDER: dict[ProviderName, ModelPricing] = {
    ProviderName.OPENAI: DEFAULT_MODEL_PRICING[0],
    ProviderName.ANTHROPIC: DEFAULT_MODEL_PRICING[2],
    ProviderName.GEMINI: DEFAULT_MODEL_PRICING[3],
}


class PricingCatalog:
    def __init__(self, models: tuple[ModelPricing, ...]) -> None:
        if not models:
            raise ValueError("Pricing catalog must contain at least one model")
        self._models = models
        self._by_id: dict[str, ModelPricing] = {}
        for model in models:
            self._by_id[model.model_id.lower()] = model
            for alias in model.aliases:
                self._by_id[alias.lower()] = model

    @classmethod
    def from_file(cls, path: Path) -> PricingCatalog:
        if not path.exists():
            return cls(DEFAULT_MODEL_PRICING)
        raw_text = path.read_text(encoding="utf-8")
        document = PricingCatalogDocument.model_validate(json.loads(raw_text))
        return cls(document.models)

    def to_file(self, path: Path) -> None:
        document = PricingCatalogDocument(models=self._models)
        serialized = json.dumps(document.model_dump(mode="json"), indent=2)
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(serialized + "\n", encoding="utf-8")
        tmp_path.replace(path)

    def list_models(self) -> tuple[ModelPricing, ...]:
        return self._models

    def get_model(
        self,
        model_id: str,
        provider: ProviderName | None = None,
    ) -> ModelPricing:
        normalized = model_id.strip().lower()
        if normalized in self._by_id:
            return self._by_id[normalized]

        for known_key, pricing in self._by_id.items():
            if normalized.startswith(known_key) or known_key.startswith(normalized):
                return pricing

        if provider is not None and provider in _FALLBACK_PRICING_BY_PROVIDER:
            base = _FALLBACK_PRICING_BY_PROVIDER[provider]
            return base.model_copy(update={"model_id": model_id, "display_name": model_id})

        if "claude" in normalized:
            base = _FALLBACK_PRICING_BY_PROVIDER[ProviderName.ANTHROPIC]
            return base.model_copy(update={"model_id": model_id, "display_name": model_id})
        if "gemini" in normalized:
            base = _FALLBACK_PRICING_BY_PROVIDER[ProviderName.GEMINI]
            return base.model_copy(update={"model_id": model_id, "display_name": model_id})

        base = _FALLBACK_PRICING_BY_PROVIDER[ProviderName.OPENAI]
        return base.model_copy(update={"model_id": model_id, "display_name": model_id})

    def get_what_if_models(
        self, requested_ids: tuple[str, ...] | None = None
    ) -> tuple[ModelPricing, ...]:
        if requested_ids:
            resolved: list[ModelPricing] = []
            seen: set[str] = set()
            for model_id in requested_ids:
                model = self.get_model(model_id)
                if model.model_id not in seen:
                    resolved.append(model)
                    seen.add(model.model_id)
            if resolved:
                return tuple(resolved)

        defaults = tuple(m for m in self._models if m.default_what_if)
        if defaults:
            return defaults[:4]
        return self._models[:4]

    def upsert_model(self, model: ModelPricing) -> PricingCatalog:
        remaining = tuple(m for m in self._models if m.model_id.lower() != model.model_id.lower())
        return PricingCatalog(models=(*remaining, model))

    def calculate_cost_usd(
        self,
        model: ModelPricing,
        input_tokens: int,
        reasoning_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
    ) -> float:
        safe_cached = min(max(cached_input_tokens, 0), max(input_tokens, 0))
        uncached_input = max(input_tokens - safe_cached, 0)
        input_cost = (uncached_input / 1_000_000.0) * model.input_cost_per_million
        cached_cost = (safe_cached / 1_000_000.0) * model.cached_input_cost_per_million
        reasoning_cost = (max(reasoning_tokens, 0) / 1_000_000.0) * model.reasoning_cost_per_million
        output_cost = (max(output_tokens, 0) / 1_000_000.0) * model.output_cost_per_million
        return round(input_cost + cached_cost + reasoning_cost + output_cost, 8)
