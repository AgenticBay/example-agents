"""The provider-neutral LLM call (src/llm.py; the same file and tests in every example)."""

import json
from types import SimpleNamespace

import httpx
import pytest

from src import llm

_RealClient = httpx.AsyncClient


@pytest.fixture
def use(monkeypatch):
    """Configure the LLM settings for one test."""

    def configure(**values):
        defaults = {
            "LLM_PROVIDER": "deepseek",
            "LLM_MODEL": "",
            "LLM_API_KEY": "sk-test",
            "LLM_BASE_URL": "",
            "ANTHROPIC_API_KEY": "",
        }
        for name, value in {**defaults, **values}.items():
            monkeypatch.setattr(llm.settings, name, value)

    configure()
    return configure


@pytest.fixture
def server(monkeypatch):
    """A fake chat-completions server: queue replies, read the requests."""
    state = {"replies": [], "requests": []}

    def handler(request: httpx.Request) -> httpx.Response:
        state["requests"].append(request)
        return state["replies"].pop(0)

    def client(**kwargs):
        return _RealClient(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(llm.httpx, "AsyncClient", client)
    monkeypatch.setattr(llm, "_RETRY_DELAYS", (0.0, 0.0))
    return state


def answer(text, finish="stop"):
    return httpx.Response(
        200, json={"choices": [{"message": {"content": text}, "finish_reason": finish}]}
    )


@pytest.mark.asyncio
async def test_deepseek_is_the_default_with_thinking_off(use, server):
    server["replies"].append(answer("  Done.  "))

    text = await llm.complete(system="Be brief.", prompt="Hi", max_tokens=500)

    assert text == "Done."
    request = server["requests"][0]
    assert str(request.url) == "https://api.deepseek.com/chat/completions"
    assert request.headers["Authorization"] == "Bearer sk-test"
    body = json.loads(request.content)
    assert body["model"] == "deepseek-flash"
    assert body["max_tokens"] == 500
    assert body["thinking"] == {"type": "disabled"}
    assert body["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
    ]


@pytest.mark.asyncio
async def test_openai_uses_max_completion_tokens_and_needs_a_model(use, server):
    use(LLM_PROVIDER="openai")
    assert "LLM_MODEL is required" in llm.config_problem()

    use(LLM_PROVIDER="openai", LLM_MODEL="gpt-5-mini")
    server["replies"].append(answer("ok"))
    await llm.complete(system="s", prompt="p", max_tokens=100)

    request = server["requests"][0]
    body = json.loads(request.content)
    assert str(request.url) == "https://api.openai.com/v1/chat/completions"
    assert body["max_completion_tokens"] == 100 and "max_tokens" not in body
    assert "thinking" not in body


@pytest.mark.asyncio
async def test_a_local_openai_compatible_server_needs_no_key(use, server):
    use(LLM_PROVIDER="openai-compatible", LLM_MODEL="llama3.1", LLM_API_KEY="")
    assert "LLM_BASE_URL is required" in llm.config_problem()

    use(
        LLM_PROVIDER="openai-compatible",
        LLM_MODEL="llama3.1",
        LLM_API_KEY="",
        LLM_BASE_URL="http://localhost:11434/v1/",
    )
    server["replies"].append(answer("local"))

    assert await llm.complete(system="s", prompt="p", max_tokens=100) == "local"
    request = server["requests"][0]
    assert str(request.url) == "http://localhost:11434/v1/chat/completions"
    assert "Authorization" not in request.headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "match"),
    [
        (answer("Half an ans", "length"), "no complete answer"),
        (answer("", "content_filter"), "declined"),
        (answer(""), "no complete answer"),
        (httpx.Response(401, text="bad key"), "HTTP 401"),
        (httpx.Response(200, json={"nope": True}), "Unexpected response"),
    ],
)
async def test_no_usable_answer_is_an_error(use, server, reply, match):
    server["replies"].append(reply)
    with pytest.raises(llm.LLMError, match=match):
        await llm.complete(system="s", prompt="p", max_tokens=100)


@pytest.mark.asyncio
async def test_rate_limits_and_server_errors_are_retried(use, server):
    server["replies"] += [httpx.Response(429), httpx.Response(503), answer("third time")]

    assert await llm.complete(system="s", prompt="p", max_tokens=100) == "third time"
    assert len(server["requests"]) == 3


@pytest.mark.asyncio
async def test_a_missing_key_fails_before_calling(use, server):
    use(LLM_API_KEY="")
    assert llm.config_problem() == "LLM_API_KEY is not configured (LLM_PROVIDER=deepseek)"
    with pytest.raises(llm.LLMError, match="LLM_API_KEY"):
        await llm.complete(system="s", prompt="p", max_tokens=100)
    assert server["requests"] == []


@pytest.mark.asyncio
async def test_anthropic_reads_only_text_blocks_and_takes_the_old_key(use, monkeypatch):
    use(LLM_PROVIDER="anthropic", LLM_API_KEY="", ANTHROPIC_API_KEY="sk-ant-old")
    assert llm.config_problem() is None  # ANTHROPIC_API_KEY still works
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[
                SimpleNamespace(type="thinking", thinking="..."),
                SimpleNamespace(type="text", text="Answer."),
            ],
        )

    client = SimpleNamespace(messages=SimpleNamespace(create=create))
    monkeypatch.setattr(llm, "_anthropic_client", client)

    assert await llm.complete(system="s", prompt="p", max_tokens=900) == "Answer."
    assert calls[0]["model"] == "claude-haiku-5-5"
    assert calls[0]["max_tokens"] == 900
    assert calls[0]["output_config"] == {"effort": "low"}
    assert calls[0]["messages"] == [{"role": "user", "content": "p"}]


def test_an_unknown_provider_is_reported(use):
    use(LLM_PROVIDER="gemini")
    assert "isn't one of" in llm.config_problem()
