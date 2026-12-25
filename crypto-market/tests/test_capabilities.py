
import pytest
from fastapi.testclient import TestClient

import src.analyst as analyst
from src.analyst import AnalysisError, write_analysis
from src.cmc import cmc
from src.main import app

VALID_KEY = "test-orchestrator-key"


@pytest.fixture()
def client():
    return TestClient(app)


def test_capabilities_declare_both_actions_and_the_data_source(client):
    response = client.get("/capabilities", headers={"x-orchestrator-key": VALID_KEY})

    assert response.status_code == 200
    body = response.json()
    assert body["schema_version"] == 2
    assert "CoinMarketCap" in body["message"] and "PAYMENT" in body["message"]
    prices = {a["command"]: a["pricing"] for a in body["actions"]}
    assert prices == {
        "market_report": {"model": "FIXED", "amount": "0.5", "token": "USDC"},
        "coin_brief": {"model": "FIXED", "amount": "0.3", "token": "USDC"},
    }
    for item in body["actions"]:
        assert item["accepted_payment"] == [{"chain": "ARC", "token": "USDC"}]
        assert item["funding"] is None


def test_capabilities_need_the_orchestrator_key(client):
    assert client.get("/capabilities").status_code == 422
    assert client.get("/capabilities", headers={"x-orchestrator-key": "wrong"}).status_code == 401


def test_health_is_ok_with_both_keys(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["ready"] is True
    assert body["dependencies"]["coinmarketcap"] == "ok"


def test_health_is_degraded_without_a_coinmarketcap_key(client, monkeypatch):
    monkeypatch.setattr(cmc, "api_key", "")
    monkeypatch.setattr(cmc, "keyless", False)

    body = client.get("/health").json()

    assert body["status"] == "degraded" and body["ready"] is False
    assert "CMC_API_KEY" in body["reason"]


class FakeComplete:
    """`llm.complete`, recorded; raises `error` when given one."""

    def __init__(self, text="", error=None):
        self.text, self.error, self.kwargs = text, error, {}

    async def __call__(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        return self.text


@pytest.mark.asyncio
async def test_the_analysis_is_written_by_the_configured_llm(monkeypatch):
    complete = FakeComplete("## Trend\nUp.")
    monkeypatch.setattr(analyst.llm, "complete", complete)

    text = await write_analysis("Write a brief.", {"price_usd": 1}, focus="fees")

    assert text == "## Trend\nUp."
    assert complete.kwargs["system"] == analyst.SYSTEM_PROMPT
    assert complete.kwargs["max_tokens"] == 6000
    assert "fees" in complete.kwargs["prompt"] and '"price_usd": 1' in complete.kwargs["prompt"]


@pytest.mark.asyncio
async def test_a_refusal_or_a_cut_off_analysis_is_an_error(monkeypatch):
    error = analyst.llm.LLMError("The model declined to answer.")
    monkeypatch.setattr(analyst.llm, "complete", FakeComplete(error=error))
    with pytest.raises(AnalysisError, match="declined"):
        await write_analysis("Write a brief.", {})
