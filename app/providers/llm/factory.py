"""LLM provider factory.

Selects the provider configured in :data:`app.core.config.settings` so the rest
of the application never imports Gemini or Ollama directly.  Switching
providers is a configuration change (``LLM_PROVIDER`` / ``LLM_MODEL`` in
``.env``), not a code change.
"""

from __future__ import annotations

from app.core.config import settings
from app.providers.llm.base import LLMProvider, LLMProviderError
from app.providers.llm.gemini import GeminiProvider
from app.providers.llm.ollama import OllamaProvider

_PROVIDERS: dict[str, type[LLMProvider]] = {
    "gemini": GeminiProvider,
    "ollama": OllamaProvider,
}

_cached: LLMProvider | None = None


def get_llm_provider() -> LLMProvider:
    """Return the configured LLM provider (cached per process)."""
    global _cached
    if _cached is not None:
        return _cached
    provider_name = settings.llm_provider
    provider_cls = _PROVIDERS.get(provider_name)
    if provider_cls is None:
        raise LLMProviderError(
            f"Unknown LLM provider '{provider_name}'. "
            f"Configured providers: {', '.join(sorted(_PROVIDERS))}"
        )
    if provider_name == "gemini":
        _cached = GeminiProvider(model=settings.llm_model)
    elif provider_name == "ollama":
        _cached = OllamaProvider(model=settings.llm_model)
    else:  # pragma: no cover - guarded by the lookup above
        _cached = provider_cls(model=settings.llm_model)
    return _cached


def reset_llm_provider() -> None:
    """Clear the cached provider (mainly for tests)."""
    global _cached
    if _cached is not None:
        try:
            _cached.close()
        except Exception:
            pass
    _cached = None
