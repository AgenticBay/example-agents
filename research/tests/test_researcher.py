from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src import llm
from src.researcher import ResearchError, run_research, validate_research_request


def test_validate_research_request_accepts_valid_input():
    result = validate_research_request(
        "Stablecoin payments",
        ["https://example.com/source"],
        "standard",
        5,
    )

    assert result["topic"] == "Stablecoin payments"
    assert result["sources"] == ["https://example.com/source"]


def test_validate_research_request_rejects_empty_topic():
    with pytest.raises(ResearchError, match="Topic cannot be empty"):
        validate_research_request("", [], "standard", 5)


def test_validate_research_request_rejects_invalid_source():
    with pytest.raises(ResearchError, match="valid http:// or https://"):
        validate_research_request("Topic", ["ftp://example.com"], "standard", 5)


def test_validate_research_request_rejects_invalid_depth():
    with pytest.raises(ResearchError, match="depth"):
        validate_research_request("Topic", [], "extreme", 5)


@pytest.mark.asyncio
async def test_run_research_fetches_sources_and_calls_the_llm():
    html = """
    <html>
      <head><title>Source Page</title></head>
      <body><script>ignore()</script><h1>Finding</h1><p>Useful evidence.</p></body>
    </html>
    """
    response = MagicMock()
    response.status_code = 200
    response.url = "https://example.com/source"
    response.headers = {"content-type": "text/html"}
    response.text = html
    response.raise_for_status = MagicMock()

    http_client = AsyncMock()
    http_client.get = AsyncMock(return_value=response)
    http_client.__aenter__ = AsyncMock(return_value=http_client)
    http_client.__aexit__ = AsyncMock(return_value=None)

    complete = AsyncMock(return_value='{"summary":"Good report"}')

    with (
        patch("src.researcher.httpx.AsyncClient", return_value=http_client),
        patch("src.researcher.llm.complete", complete),
    ):
        result = await run_research(
            "Stablecoin payments",
            ["https://example.com/source"],
            "brief",
            5,
        )

    assert result["topic"] == "Stablecoin payments"
    assert result["sources_fetched"][0]["title"] == "Source Page"
    assert result["report"] == '{"summary":"Good report"}'

    assert complete.call_args.kwargs["max_tokens"] == 4000  # brief
    prompt = complete.call_args.kwargs["prompt"]
    assert "Useful evidence." in prompt
    assert "ignore()" not in prompt


@pytest.mark.asyncio
async def test_run_research_raises_without_a_complete_report():
    failing = AsyncMock(side_effect=llm.LLMError("The model returned no complete answer."))

    with (
        patch("src.researcher.llm.complete", failing),
        pytest.raises(ResearchError, match="Research failed: The model returned no"),
    ):
        await run_research("Stablecoin payments", [], "brief", 5)
