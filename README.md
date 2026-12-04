# data-agent-w-evals

An agent that answers business questions over a data warehouse, with an evaluation harness that measures how reliable it is.

The domain is a **fully synthetic commodity trading desk**: trades, positions, prices, shipments, counterparties and freight. No real customer data, schemas or naming are used.

> **Status:** 🚧 Work in progress. Phase 0 (repo setup) is done.

## Why this exists

Most agent demos show that an agent *can* answer a question. This project focuses on what comes up when you deploy one at a customer:

- **Does it give the right answer, and how often?** Execution accuracy on a golden set, compared by result set rather than SQL string.
- **Can the automated judge be trusted?** LLM-as-judge scores calibrated against human labels (Cohen's kappa).
- **Which model should we use?** Accuracy, cost and latency compared across models.
- **Will a change break it?** Regression evals run in CI and fail the build if accuracy drops.
- **Is it safe on a production warehouse?** Read-only SQL validation, row and time limits, refusal handling.

## Planned architecture

```
TypeScript chat UI ──► FastAPI ──► LangGraph agent ──► Warehouse (DuckDB; Snowflake/Postgres swappable)
                                        │
                                        └──► Tracing (Langfuse)

Eval harness ──► golden set ──► agent ──► metrics + LLM judge ──► report
                                             ▲
                                   human labels (calibration)
```

## Roadmap

- [x] **Phase 0:** Repo setup
- [ ] **Phase 1:** Synthetic commodity-desk dataset + data dictionary
- [ ] **Phase 2:** LangGraph agent with SQL guardrails
- [ ] **Phase 3:** Eval harness: golden set, metrics, judge calibration, model comparison
- [ ] **Phase 4:** CI regression gates
- [ ] **Phase 5:** FastAPI service, TypeScript UI, tracing, scheduled morning brief
- [ ] **Phase 6:** Deployment-style write-up

## Repo layout

```
src/data_agent/   agent, warehouse access, guardrails
evals/            golden set, metrics, judge, reports
data/             synthetic data generator (generated data is gitignored)
frontend/         TypeScript chat UI
tests/            unit tests (LLM mocked)
docs/             architecture and design notes
```

## Getting started

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env    # add your API key(s)
uv sync
uv run pytest
```

## License

MIT
