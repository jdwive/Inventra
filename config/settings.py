from pydantic_settings import BaseSettings,SettingsConfigDict
from typing import Optional
from pathlib import Path

class Settings(BaseSettings):
    """Application settings."""

    # Which LLM backend get_llm() builds: "claude" (LiteLLM proxy) or "gemini".
    llm_provider: str = "claude"

    # Gemini API
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-3.6-flash"

    # Mistral API
    mistral_api_key: Optional[str] = None
    mistral_model: str = "mistral-large-latest"

    # OpenAI API
    openai_api_key: Optional[str] = None
    openai_model: str = "gpt-4o"

    # LiteLLM / Anthropic (Claude via OpenAI-compatible proxy)
    anthropic_base_url: Optional[str] = None
    anthropic_auth_token: Optional[str] = None
    anthropic_default_sonnet_model: str = "Claude-Sonnet-4.6-global"

    # OpenWeather API
    openweather_api_key: str
    openweather_base_url: str = "https://api.openweathermap.org/data/2.5"

    # Database
    database_path: str = "./database/inventra.db"
    # Full SQLAlchemy URL for any backend (postgresql+psycopg2://..., mysql://...).
    # If unset, a sqlite:/// URL is built from database_path.
    database_url: Optional[str] = None

    # LangSmith observability (traces every LLM/tool call)
    langsmith_api_key: Optional[str] = None
    langsmith_project: str = "inventra"
    langsmith_tracing: bool = True
    langsmith_endpoint: str = "https://api.smith.langchain.com"

    # App Settings
    log_level: str = "INFO"
    weather_cache_ttl: int = 1800
    max_conversation_history: int = 10

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=False,
        extra="ignore"
    )

    @property
    def db_path_resolved(self) -> Path:
        """Get absolute database path."""
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        return Path(self.database_path).resolve()

    @property
    def sqlalchemy_url(self) -> str:
        """SQLAlchemy URL for any backend. Falls back to local SQLite file."""
        return self.database_url or f"sqlite:///{self.db_path_resolved}"


_settings: Optional[Settings] = None


def _enable_langsmith(s: "Settings") -> None:
    """Turn on LangChain->LangSmith tracing via env vars (idempotent).

    LangChain auto-traces any BaseChatModel (incl. ChatLiteLLM) when these are
    set, so no code changes at call sites are needed.
    """
    import os
    if not (s.langsmith_tracing and s.langsmith_api_key):
        return
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_ENDPOINT", s.langsmith_endpoint)
    os.environ.setdefault("LANGCHAIN_API_KEY", s.langsmith_api_key)
    os.environ.setdefault("LANGCHAIN_PROJECT", s.langsmith_project)


def get_settings() -> Settings:
    """Get settings singleton."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _enable_langsmith(_settings)
    return _settings


def get_llm(temperature: float = 0.2):
    """LangChain chat model, backend chosen by settings.llm_provider.

    Delegates to the LLM factory (config.llm.create_llm). Add a provider by
    dropping a file in config/llm/providers/ — see config/llm/base.py for the
    contract. Returns a BaseChatModel with tool-calling, so coordinator +
    decision agent work on any registered backend.
    """
    import os
    from config.logger import get_logger
    from config.llm import create_llm
    log = get_logger(__name__)
    s = get_settings()

    if os.environ.get("LANGCHAIN_TRACING_V2") == "true":
        log.info(f"LangSmith tracing ON project={os.environ.get('LANGCHAIN_PROJECT')}")

    log.info(f"LLM build: provider={s.llm_provider} temp={temperature}")
    return create_llm(s.llm_provider, s, temperature)
