"""The written analysis (the configured LLM, see llm.py) from CoinMarketCap figures.

The agent sells analysis, not a data feed: the model reads the figures and writes
prose; the deliverable doesn't reproduce CMC's tables. Every deliverable ends with
the attribution line and the time of the data.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any

from . import llm

logger = logging.getLogger(__name__)

ATTRIBUTION = "Data provided by CoinMarketCap.com"

SYSTEM_PROMPT = """You are a careful crypto market analyst. You receive figures from
CoinMarketCap as JSON and write a short analysis for a non-specialist reader.

Rules:
- Use only the figures given. Never invent prices, percentages, events or news; if
  something isn't in the data, don't mention it.
- Round sensibly (prices to 2-4 significant decimals, market caps in billions,
  percentages to one decimal place).
- Interpret, don't list: explain what the moves and the sentiment suggest, and what
  to watch. Do not reproduce the data as a table.
- No investment advice: no buy/sell/hold calls and no price targets.
- Write plain Markdown with short sections and headings. Do not add a sources or
  attribution line; it is added for you."""

MARKET_REPORT_TASK = """Write a market overview (250-450 words) with these sections:
Market trend, Bitcoin and Ethereum dominance, Sentiment, Notable movers (from the
listed coins: the biggest 24h and 7d moves, up and down), Risks to watch."""

COIN_BRIEF_TASK = """Write a brief on this one coin (150-300 words) with these sections:
Price context, Recent moves (1h, 24h, 7d, 30d), Volume and liquidity, Market position
(rank, market cap, dominance), What to watch."""


class AnalysisError(Exception):
    """The model wrote no usable analysis."""


def attribution_line(as_of: datetime | None = None) -> str:
    stamp = (as_of or datetime.now(UTC)).strftime("%Y-%m-%d %H:%M UTC")
    return f"{ATTRIBUTION} · figures as of {stamp}"


async def write_analysis(task: str, figures: dict[str, Any], *, focus: str | None = None) -> str:
    """The analysis text (Markdown), without the attribution line."""
    prompt = task
    if focus:
        prompt += f"\n\nThe reader is especially interested in: {focus}"
    prompt += "\n\nFigures (JSON):\n" + json.dumps(figures, default=str)

    try:
        text = await llm.complete(system=SYSTEM_PROMPT, prompt=prompt, max_tokens=6000)
    except llm.LLMError as exc:
        raise AnalysisError(str(exc)) from exc
    logger.info("Wrote an analysis of %d characters", len(text))
    return text
