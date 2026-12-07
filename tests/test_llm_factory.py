from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
import pytest

from config.llm import LLMProvider, register_provider, create_llm


class _StubModel(BaseChatModel):
    """Minimal BaseChatModel so we don't hit a real SDK."""
    @property
    def _llm_type(self) -> str:
        return "stub"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        from langchain_core.outputs import ChatGeneration, ChatResult
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])


@register_provider("dummy")
class _DummyProvider(LLMProvider):
    def build(self, settings, temperature):
        return _StubModel()


def test_extension_path_reachable_without_touching_factory():
    llm = create_llm("dummy", settings=None, temperature=0.0)
    assert isinstance(llm, BaseChatModel)


def test_decorator_sets_name():
    assert _DummyProvider.name == "dummy"


def test_unknown_provider_raises_valueerror_listing_names():
    with pytest.raises(ValueError) as exc:
        create_llm("nope", settings=None, temperature=0.0)
    assert "nope" in str(exc.value)
    assert "dummy" in str(exc.value)


def test_all_real_providers_registered():
    import config.llm.providers  # noqa: F401 — fires decorators
    from config.llm.registry import _PROVIDERS
    assert {"claude", "gemini", "mistral", "openai"} <= set(_PROVIDERS)
