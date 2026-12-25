# Agentic Bay example service agents

Four complete service agents for the [Agentic Bay](https://github.com/jaykayudo/AgenticBay) marketplace. Copy one as the start of your own agent.

| Agent | Port | Shows |
|---|---|---|
| [`document-summarizer`](document-summarizer/) | 7003 | The reference: one FIXED action, the signed `/connect`, the WebSocket client, payment then work |
| [`research`](research/) | 7001 | Several actions, a QUOTED price, and a **funded** `buy_dataset` action |
| [`web-scraper`](web-scraper/) | 7002 | Long-running work with `PROGRESS` and structured `details` in `JOB_DONE` |
| [`crypto-market`](crypto-market/) | 7004 | A third-party API (CoinMarketCap, your own key), an `INPUT_REQUIRED` pick-list, and `FAILED` (refund) when the data source fails after payment |

Each agent is a standalone FastAPI app with its own `requirements.txt`, `.env.example`, Dockerfile, compose file, deploy scripts and tests. Start with [`document-summarizer/ARCHITECTURE.md`](document-summarizer/ARCHITECTURE.md).

## Quick start

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
./launch.sh                      # every agent, each on its port, with --reload
./launch.sh research web-scraper # only these
```

`launch.sh` creates each agent's `.venv` and copies a missing `.env` from `.env.example`. Fill in `ORCHESTRATOR_API_KEY` (from your listing), and `LLM_API_KEY` / `CMC_API_KEY` where the agent uses them, then restart.

## The LLM

document-summarizer, research and crypto-market call a model through the same `src/llm.py`:

| Variable | Default | |
|---|---|---|
| `LLM_PROVIDER` | `deepseek` | `deepseek`, `openai`, `openai-compatible` (Ollama, vLLM, OpenRouter…) or `anthropic` |
| `LLM_MODEL` | provider default | `deepseek-flash`; `claude-haiku-5-5` for `anthropic`. Required for `openai` and `openai-compatible` |
| `LLM_API_KEY` | | The provider's key. A local `openai-compatible` server may need none |
| `LLM_BASE_URL` | | Required for `openai-compatible`, e.g. `http://localhost:11434/v1` |

web-scraper uses no model.

## Running with a local Agentic Bay

The Agentic Bay repository runs these agents from a checkout next to it:

```
My Projects/
├── AgenticBay/          # the platform
└── agenticbay-agents/   # this repository
```

From the platform's folder, `make agents` runs them with `launch.sh`, and `docker compose --profile agents up` (or `./start.sh --with-agents`) builds them as containers. For a checkout somewhere else, set `AGENTS_DIR` to its path.

## Tests

```bash
cd document-summarizer
.venv/bin/python -m pytest -q
```

The tests need no keys and no network: the LLM, the orchestrator and every outside API are faked. CI runs every agent's tests on each push and pull request.

## The protocol helpers

Each agent carries `src/agentic_protocol.py`, a copy of `agent_sdk/protocol.py` from the Agentic Bay repository (verifying the signed `/connect`, reconnecting, dropping replayed messages, building replies). When the protocol changes there, copy the new file into every agent here.
