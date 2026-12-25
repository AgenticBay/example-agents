"""One text completion from whichever LLM the agent is configured for.

Set LLM_PROVIDER, LLM_MODEL and LLM_API_KEY (and LLM_BASE_URL where needed):

| LLM_PROVIDER        | Default model     | Endpoint                                      |
|---------------------|-------------------|-----------------------------------------------|
| deepseek            | deepseek-flash    | https://api.deepseek.com (OpenAI-compatible)  |
| openai              | (set LLM_MODEL)   | https://api.openai.com/v1                     |
| openai-compatible   | (set LLM_MODEL)   | LLM_BASE_URL: Ollama, Groq, OpenRouter, vLLM… |
| anthropic           | claude-haiku-5-5  | the Anthropic SDK                             |

OpenAI-compatible servers are called with plain httpx (no SDK needed); the
`anthropic` package is imported only when that provider is chosen. This file is the
same in every example agent: copy it into your own.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from .config import settings

logger = logging.getLogger(__name__)

DEFAULT_MODELS = {"deepseek": "deepseek-flash", "anthropic": "claude-haiku-5-5"}
DEFAULT_BASE_URLS = {"deepseek": "https://api.deepseek.com", "openai": "https://api.openai.com/v1"}
PROVIDERS = ("deepseek", "openai", "openai-compatible", "anthropic")
# Rate limits and server-side failures are worth another try; other errors are not.
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_RETRY_DELAYS = (1.0, 2.0)


class LLMError(Exception):
    """The model gave no usable answer (refused, cut off, empty, or the call failed)."""


def provider() -> str:
    return settings.LLM_PROVIDER.strip().lower()


def model() -> str:
    return settings.LLM_MODEL.strip() or DEFAULT_MODELS.get(provider(), "")


def _api_key() -> str:
    # ANTHROPIC_API_KEY: the setting these examples used before LLM_API_KEY
    if not settings.LLM_API_KEY and provider() == "anthropic":
        return settings.ANTHROPIC_API_KEY
    return settings.LLM_API_KEY


def _base_url() -> str:
    return (settings.LLM_BASE_URL.strip() or DEFAULT_BASE_URLS.get(provider(), "")).rstrip("/")


def config_problem() -> str | None:
    """Why the LLM can't be called as configured (for /health), or None."""
    name = provider()
    if name not in PROVIDERS:
        return f"LLM_PROVIDER {name!r} isn't one of {', '.join(PROVIDERS)}"
    if not model():
        return f"LLM_MODEL is required for LLM_PROVIDER={name}"
    if name == "openai-compatible":
        # Local servers (Ollama, vLLM) usually need no key
        if _base_url():
            return None
        return "LLM_BASE_URL is required for LLM_PROVIDER=openai-compatible"
    return None if _api_key() else f"LLM_API_KEY is not configured (LLM_PROVIDER={name})"


async def complete(*, system: str, prompt: str, max_tokens: int) -> str:
    """The model's answer to `prompt` under `system`; LLMError if there's none."""
    problem = config_problem()
    if problem:
        raise LLMError(problem)
    if provider() == "anthropic":
        text, stop = await _anthropic(system, prompt, max_tokens)
    else:
        text, stop = await _chat_completions(system, prompt, max_tokens)
    text = text.strip()
    if stop == "refusal":
        raise LLMError("The model declined to answer.")
    if not text or stop == "length":
        raise LLMError(f"The model returned no complete answer (stop={stop}).")
    logger.info("%s/%s answered with %d characters", provider(), model(), len(text))
    return text


# ── OpenAI-compatible chat completions (DeepSeek, OpenAI, Ollama, Groq, …) ──────

_FINISH = {"stop": "end", "length": "length", "content_filter": "refusal"}


def _payload(system: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model(),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "stream": False,
    }
    if provider() == "openai":
        payload["max_completion_tokens"] = max_tokens  # newer OpenAI models reject max_tokens
    else:
        payload["max_tokens"] = max_tokens
    if provider() == "deepseek":
        # DeepSeek thinks by default and the reasoning counts against max_tokens; these
        # one-shot writing tasks don't need it.
        payload["thinking"] = {"type": "disabled"}
    return payload


async def _chat_completions(system: str, prompt: str, max_tokens: int) -> tuple[str, str]:
    headers = {"Authorization": f"Bearer {_api_key()}"} if _api_key() else {}
    payload = _payload(system, prompt, max_tokens)
    async with httpx.AsyncClient(
        base_url=_base_url(), headers=headers, timeout=settings.LLM_TIMEOUT_SECONDS
    ) as client:
        response = await _post(client, payload)
    if response.status_code >= 400:
        raise LLMError(f"{provider()} answered HTTP {response.status_code}: {response.text[:300]}")
    try:
        choice = response.json()["choices"][0]
        text = choice["message"].get("content") or ""
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"Unexpected response from {provider()}: {response.text[:300]}") from exc
    return text, _FINISH.get(str(choice.get("finish_reason")), "other")


async def _post(client: httpx.AsyncClient, payload: dict[str, Any]) -> httpx.Response:
    """POST /chat/completions, retrying rate limits, 5xx answers and unreachable servers
    (not timeouts: those already waited the full time)."""
    for attempt in range(len(_RETRY_DELAYS) + 1):
        last = attempt == len(_RETRY_DELAYS)
        try:
            response = await client.post("/chat/completions", json=payload)
        except httpx.TimeoutException as exc:
            raise LLMError(f"{provider()} timed out: {exc!r}") from exc
        except httpx.HTTPError as exc:
            if last:
                raise LLMError(f"{provider()} is unreachable: {exc!r}") from exc
        else:
            if last or response.status_code not in _RETRY_STATUSES:
                return response
        await asyncio.sleep(_RETRY_DELAYS[attempt])
    raise AssertionError("unreachable")  # pragma: no cover


# ── Anthropic ────────────────────────────────────────────────────────────────────

_anthropic_client: Any = None


def _anthropic_sdk() -> Any:
    global _anthropic_client
    if _anthropic_client is None:
        from anthropic import AsyncAnthropic  # only for this provider

        _anthropic_client = AsyncAnthropic(
            api_key=_api_key(), timeout=settings.LLM_TIMEOUT_SECONDS
        )
    return _anthropic_client


async def _anthropic(system: str, prompt: str, max_tokens: int) -> tuple[str, str]:
    message = await _anthropic_sdk().messages.create(
        model=model(),
        # Recent Claude models think before answering and the thinking counts toward
        # max_tokens; low effort keeps it short (leave LLM_MODEL on a model with effort).
        max_tokens=max_tokens,
        output_config={"effort": "low"},
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    # The reply can start with a thinking block: the answer is the text blocks.
    text = "".join(block.text for block in message.content if block.type == "text")
    stop = {"end_turn": "end", "max_tokens": "length", "refusal": "refusal"}
    return text, stop.get(str(message.stop_reason), "other")
