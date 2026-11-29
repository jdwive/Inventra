from langchain_core.language_models import BaseChatModel
from config.llm import LLMProvider, register_provider


@register_provider("mistral")
class MistralProvider(LLMProvider):
    def build(self, settings, temperature: float) -> BaseChatModel:
        from langchain_mistralai import ChatMistralAI
        return ChatMistralAI(
            model=settings.mistral_model,
            api_key=settings.mistral_api_key,
            temperature=temperature,
        )
