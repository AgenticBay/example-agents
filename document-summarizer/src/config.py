from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Orchestrator
    ORCHESTRATOR_API_KEY: str

    # Agent identity
    AGENT_ID: str = ""
    # Chains the actions accept payment on (each needs a payout address in your listing)
    ACCEPTED_CHAINS: str = "ARC"

    # LLM (src/llm.py): deepseek | openai | openai-compatible | anthropic
    LLM_PROVIDER: str = "deepseek"
    # Empty: the provider's default (deepseek-flash, claude-haiku-5-5); required otherwise
    LLM_MODEL: str = ""
    LLM_API_KEY: str = ""
    # Empty: the provider's endpoint; required for openai-compatible (e.g. Ollama's /v1)
    LLM_BASE_URL: str = ""
    LLM_TIMEOUT_SECONDS: float = 120.0
    # Read only when LLM_PROVIDER=anthropic and LLM_API_KEY is empty (older .env files)
    ANTHROPIC_API_KEY: str = ""

    # Service
    PORT: int = 7003
    LOG_LEVEL: str = "INFO"

    model_config = {"env_file": ".env"}


settings = Settings()
    