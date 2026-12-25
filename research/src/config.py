from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Orchestrator
    ORCHESTRATOR_API_KEY: str

    # Agent identity
    AGENT_ID: str = ""
    # Chains the actions accept payment on (each needs a payout address in your listing)
    ACCEPTED_CHAINS: str = "ARC"
    # Funded services: list buy_dataset (it spends the user's principal). Turn it on
    # only once the platform has promoted the agent to tier LEVEL_2; a LEVEL_1 agent
    # declaring funding fails verification. MAX_PRINCIPAL must be within the tier cap.
    FUNDED_ACTIONS: bool = False
    PURCHASE_MAX_PRINCIPAL: str = "50.00"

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
    PORT: int = 7001
    LOG_LEVEL: str = "INFO"
    RESEARCH_TIMEOUT_SECONDS: float = 15.0

    model_config = {"env_file": ".env"}


settings = Settings()
