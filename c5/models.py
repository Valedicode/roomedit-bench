"""The models of the experiment: OpenRouter slug, provider pin and request settings.

Every model runs at its provider defaults: no temperature and no reasoning setting is sent.
A seed is sent only to models that accept one; for the others, seeds are repeated draws. Slugs
and providers are confirmed in docs/prereg.md before the freeze.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    provider: str | None  # OpenRouter provider tag every call is pinned to, no fallback
    send_seed: bool
    tier: str  # budget, everyday, balanced, frontier or reference


def _spec(slug: str, provider: str, tier: str, send_seed: bool = True) -> ModelSpec:
    return ModelSpec(slug, provider, send_seed, tier)


MODELS: dict[str, ModelSpec] = {
    "haiku": _spec("anthropic/claude-haiku-5.5", "anthropic", "budget", send_seed=False),
    "luna": _spec("openai/gpt-6-luna", "openai", "budget"),
    "flash-lite": _spec("google/gemini-3.5-flash-lite", "google-ai-studio", "budget"),
    "sonnet": _spec("anthropic/claude-sonnet-5.5", "anthropic", "everyday", send_seed=False),
    "terra": _spec("openai/gpt-6.1-terra", "openai", "everyday"),
    "hydrogen": _spec("google/gemini-4-hydrogen", "google-ai-studio", "everyday"),
    "opus": _spec("anthropic/claude-opus-5.5", "anthropic", "balanced", send_seed=False),
    "sol": _spec("openai/gpt-6.2-sol", "openai", "balanced"),
    "neon": _spec("google/gemini-4-neon", "google-ai-studio", "balanced"),
    "fable": _spec("anthropic/claude-fable-5.2", "anthropic", "frontier", send_seed=False),
    "astra": _spec("openai/gpt-6.2-astra", "openai", "frontier"),
    "carbon": _spec("google/gemini-4-carbon", "google-ai-studio", "frontier"),
    "flash": _spec("deepseek/deepseek-v4-flash-0731", "deepinfra/fp8", "reference"),
}

BY_SLUG: dict[str, ModelSpec] = {m.slug: m for m in MODELS.values()}


def resolve(name: str) -> str:
    """The slug for a short name; any other string is taken as a slug."""
    return MODELS[name].slug if name in MODELS else name
