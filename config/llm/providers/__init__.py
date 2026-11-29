# Import each provider module so its @register_provider decorator runs.
from config.llm.providers import claude, gemini, mistral, openai  # noqa: F401
