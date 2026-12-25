import os

# Provide required settings before any app module is imported
os.environ.setdefault("ORCHESTRATOR_API_KEY", "test-orchestrator-key")
# The LLM settings are pinned (not defaulted): they'd otherwise come from your .env
os.environ.update(
    LLM_PROVIDER="deepseek",
    LLM_MODEL="",
    LLM_API_KEY="test-llm-key",
    LLM_BASE_URL="",
    ANTHROPIC_API_KEY="",
)
