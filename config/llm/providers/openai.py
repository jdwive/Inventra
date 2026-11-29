from langchain_core.language_models import BaseChatModel
from config.llm import LLMProvider, register_provider


@register_provider("openai")
class OpenAIProvider(LLMProvider):
    """OpenAI GPT (e.g. gpt-4o) via the native OpenAI API."""

    def build(self, settings, temperature: float) -> BaseChatModel:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            temperature=temperature,
        )
