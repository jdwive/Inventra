from langchain_core.language_models import BaseChatModel
from config.llm import LLMProvider, register_provider


@register_provider("gemini")
class GeminiProvider(LLMProvider):
    def build(self, settings, temperature: float) -> BaseChatModel:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            api_key=settings.gemini_api_key,
            temperature=temperature,
        )
