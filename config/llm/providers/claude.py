from langchain_core.language_models import BaseChatModel
from config.llm import LLMProvider, register_provider


@register_provider("claude")
class ClaudeProvider(LLMProvider):
    """Claude Sonnet via OpenAI-compatible LiteLLM proxy."""

    def build(self, settings, temperature: float) -> BaseChatModel:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.anthropic_default_sonnet_model,
            base_url=(settings.anthropic_base_url or "").rstrip("/"),
            api_key=settings.anthropic_auth_token,
            temperature=temperature,
        )
