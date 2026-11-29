"""Contract every LLM backend implements."""

from abc import ABC, abstractmethod
from langchain_core.language_models import BaseChatModel


class LLMProvider(ABC):
    name: str  # registry key, set by @register_provider

    @abstractmethod
    def build(self, settings, temperature: float) -> BaseChatModel:
        """Return a configured, tool-calling-capable chat model."""