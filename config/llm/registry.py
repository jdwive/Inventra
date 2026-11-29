"""Provider registry + factory entry point."""

from langchain_core.language_models import BaseChatModel
from config.llm.base import LLMProvider

_PROVIDERS: dict[str, LLMProvider] = {}


def register_provider(name: str):
    """Class decorator: instantiate provider and register it under `name`."""
    def deco(cls):
        cls.name = name
        _PROVIDERS[name] = cls()
        return cls
    return deco


def create_llm(name: str, settings, temperature: float) -> BaseChatModel:
    import config.llm.providers  # noqa: F401 — import fires provider decorators
    if name not in _PROVIDERS:
        raise ValueError(
            f"Unknown LLM provider '{name}'. Registered: {sorted(_PROVIDERS)}"
        )
    return _PROVIDERS[name].build(settings, temperature)