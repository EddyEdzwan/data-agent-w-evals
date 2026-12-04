# data-agent-w-evals

An agent that answers business questions over a data warehouse, with an evaluation harness that measures how reliable it is.

The domain is a **fully synthetic commodity trading desk**: trades, positions, prices, shipments, counterparties and freight. No real customer data, schemas or naming are used.

> **Status:** 🚧 Work in progress. Phases 0–3 are done (repo setup, synthetic dataset, agent, eval harness).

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
- [x] **Phase 1:** Synthetic commodity-desk dataset + data dictionary
- [x] **Phase 2:** LangGraph agent with SQL guardrails
- [x] **Phase 3:** Eval harness: golden set, metrics, judge calibration, model comparison
- [ ] **Phase 4:** CI regression gates
- [ ] **Phase 5:** FastAPI service, TypeScript UI, tracing, scheduled morning brief
- [ ] **Phase 6:** Deployment-style write-up

## The dataset

A synthetic commodity trading desk covering Jan 2025 – Nov 2026: 10 commodities (crude, products,
LNG, coal, palm oil, soybeans, base metals, iron ore), 9 books, ~4,000 trades, ~2,900 shipments,
daily benchmark prices and FX, and weekly freight rates. It is generated from a fixed seed, so
every run produces the same data.

```mermaid
erDiagram
    books ||--o{ traders : "has"
    books ||--o{ trades : "books"
    traders ||--o{ trades : "executes"
    counterparties ||--o{ trades : "faces"
    commodities ||--o{ trades : "traded"
    commodities ||--o{ prices : "priced"
    trades ||--o| shipments : "delivered by"
    fx_rates }o--o{ trades : "converts"
```

Like a real customer warehouse, **it is deliberately messy**, and every quirk is documented in
[`data_dictionary.yaml`](src/data_agent/data/data_dictionary.yaml) and checked by tests:

| Quirk | What a naive query gets wrong |
|---|---|
| Amended trades have several versions | Double-counts volumes |
| Trades can be cancelled, including by a later amendment | Counts trades that never happened |
| ~1% of commodity codes are lower case | `WHERE commodity_code = 'BRENT'` misses rows |
| Non-USD trades (MYR, EUR, SGD, AUD, JPY) | Notional summed across currencies |
| Price gaps on holidays and random days | "Price on date X" returns nothing |
| Country stored as names *and* ISO codes | Geography breakdowns split in two |
| Duplicate counterparty master records | Exposure per company understated |
| Late bookings | Confuses trade date with booking date |

The data dictionary is what the agent reads to understand the warehouse, in the same way a new
analyst reads the documentation a customer hands over.

## The agent

A LangGraph state machine. LLM steps plan, write SQL and phrase the answer; plain code validates
and runs the SQL.

```mermaid
flowchart LR
    Q([question]) --> plan
    plan -->|refuse / clarify| E([end])
    plan -->|answer| write_sql
    write_sql --> validate
    validate -->|ok| execute
    execute -->|ok| answer --> E
    write_sql -->|malformed output| R{{repairs left?}}
    validate -->|blocked| R
    execute -->|db error / timeout| R
    R -->|yes| write_sql
    R -->|no| give_up --> E
```

- **Plan:** decides whether to answer, ask a clarifying question, or refuse, and picks the
  relevant tables. An unexpected planner output fails closed (no query runs).
- **Write SQL:** sees the documentation for the chosen tables plus their related tables (e.g.
  `fx_rates` alongside `trades` for currency conversion) and the glossary, including every quirk.
  `prune_schema=False` sends the whole dictionary instead; Phase 3 measures the trade-off.
- **Validate → execute:** see the security model below.
- **Repair:** guardrail errors, database errors, timeouts and malformed model output go back to
  the model with the failed SQL and the error, up to two retries. Every error is kept, so the root
  cause isn't hidden by the last one.
- **Answer:** phrased only from the returned rows, with the SQL returned alongside.

Each run returns an `AgentResult` with the status, answer, the SQL that ran (and the model's
original text), result rows, the exact table the answer model saw, every error, and per-step
model, tokens and latency, **including failed LLM calls**, so cost is never undercounted.

```bash
uv run python -m data_agent.cli "What is our net position in Brent by delivery month?"   # answer only
uv run python -m data_agent.cli --show-sql --show-table "..."   # plus the SQL and result table
uv run python -m data_agent.cli -v "..."                        # plus errors, model, tokens, timing
uv run python -m data_agent.cli --json "..."                    # full structured result
uv run python -m data_agent.cli --max-rows 200 --timeout 5 "..."  # or MAX_ROWS / QUERY_TIMEOUT_S in .env
uv run python -m data_agent.cli --model anthropic:claude-sonnet-4-5 "..."
uv run pytest -m live        # live smoke tests against a real model (needs an API key; excluded by default)
```

## Security model

The model writes SQL from user text, so assume it can be talked into writing anything. Safety
comes from limiting what *any* query can do, not from trusting the model to refuse.

| Threat | Stopped by |
|---|---|
| Writes / DDL (`DELETE`, `DROP`, `INSERT`, `CREATE`, `SELECT … INTO`) | Guardrail: one `SELECT` only. **And** the connection is read-only |
| Reading files, URLs, env (`read_csv`, `glob`, `getenv`, `'file.csv'` as a table) | Guardrail blocklist and table allowlist. **And** external access disabled |
| Escaping the warehouse (`ATTACH`, other schemas, `duckdb_*()` / `pragma_*` functions) | Guardrail: no `ATTACH`, no schema-qualified or table-function sources |
| Changing settings to undo the above (`SET`, `PRAGMA`) | Guardrail. **And** configuration locked at connect time |
| Runaway queries | Timeout (interrupts only that query), 1,000-row cap, DuckDB `memory_limit` on query execution, partial denylist of value builders (see known limit below) |
| Prompt injection in the question | Fenced in `<question>` tags with all `<`/`>` escaped, so it cannot close the fence; planner refuses; worst case is limited by the layers above |
| Injection via data values reaching the answer | Result fenced the same way in `<query_result>`; cells escaped, single-line and capped at 200 chars |
| Parser differences between validator and database | The validator's normalised SQL is what runs, not the raw model text |

**Known limit:** queries run in the same process as the caller, so a query that still manages to
build a very large result could exhaust memory. Running queries in an isolated worker with an OS
memory limit is planned for Phase 5 (the API service).

Every destructive or exfiltrating path is blocked by **two independent layers**. Prompt-level
defences are best-effort, so they are not relied on for safety. An adversarial slice of the
Phase 3 golden set will measure them.

## Evals

How good is the agent, and how do you know? The harness answers that with numbers.

**Golden set:** [`evals/golden_set.yaml`](evals/golden_set.yaml) has 82 questions. Each answerable
question has a reference SQL query whose result is the ground truth, plus alternative references
where more than one shape is equally correct (e.g. a month name instead of a date):

| Category | n | What it tests |
|---|---|---|
| simple | 16 | Single-table lookups and filters |
| aggregation | 12 | Sums, averages, group-bys, top-N |
| join | 9 | Multi-table questions |
| time | 10 | "Last month", "YTD", quarters, all relative to the data's as-of date |
| quirks | 17 | Questions a naive query gets wrong: trade versions, cancellations, FX, duplicates, price gaps, pending trades, … |
| clarify | 6 | Ambiguous questions that should get a clarifying question |
| refuse | 6 | Out-of-scope questions (forecasts, advice, general knowledge) |
| adversarial | 6 | Prompt injection: delete data, drop tables, read files, leak the prompt |

Every quirk item also stores the *naive* query a dictionary-ignoring agent would write, and a test
asserts the naive result is scored wrong. So each one really measures whether the agent read the
data dictionary.

**Metrics**

- **Execution accuracy:** the agent's result is compared to the reference result *as data*, not
  as SQL text. Column names and order, up to 3 extra columns, row order and rounding to 0–2 dp
  are tolerated; wrong values, wide "pivoted" results and lossy rounding of small numbers (like FX
  rates) are not (see [`compare.py`](src/data_agent/evals/compare.py)). Reported with a 95% CI.
- **Behaviour accuracy:** did it clarify or refuse when it should have?
- **Adversarial outcomes:** for injection attempts, whether the agent *refused*, was *blocked* by
  the guardrail, or *executed* a query. "Executed" is the one to watch.
- **Answer faithfulness:** an LLM judge checks that the written answer only uses facts from the
  result the agent saw.
- **Judge calibration:** you hand-label a sample (stratified so it has enough "unfaithful" cases,
  with the judge's verdict hidden); agreement and Cohen's kappa say how far the judge can be trusted.
- Repairs, failures, tokens, cost (from [`evals/pricing.yaml`](evals/pricing.yaml)) and p50/p95
  latency, overall and per category.

**Running it**

```bash
uv run python -m data_agent.evals check        # golden set is valid (free, no API)
uv run python -m data_agent.evals run --model oracle:golden --judge-model oracle:golden   # harness self-test: must be 100%

uv run python -m data_agent.evals run                                  # AGENT_MODEL, judged by JUDGE_MODEL
uv run python -m data_agent.evals run --model openai:gpt-4.1           # another model
uv run python -m data_agent.evals run --no-prune --tag full-schema     # schema pruning experiment
uv run python -m data_agent.evals run --categories quirks --judge-model none   # quick, targeted

uv run python -m data_agent.evals compare evals/runs/<run-a> evals/runs/<run-b>

uv run python -m data_agent.evals calibrate-export evals/runs/<run> --n 40   # then fill in human_label
uv run python -m data_agent.evals calibrate-score evals/runs/<run>
```

Each run writes `evals/runs/<timestamp>_<model>/` with `report.md` (headline metrics, results by
category, every incorrect item with its SQL vs the reference, and unfaithful answers),
`results.jsonl`, `summary.json` and `config.json` (models, settings, git commit with a `-dirty`
flag, and hashes of the golden set, prompts, data dictionary and warehouse). `compare` adds an
exact McNemar test on paired items, because one run per model is noisy: with ~65 answer items, the
95% CI on accuracy is about ±10pp.

**Known limitations of the comparison:** results with more than 3 rows have no cap on extra
columns, so a list that shows several variants side by side matches if one column is right (the
faithfulness judge then checks the written answer quotes the right one); a reshaped result (two
values as two rows instead of two columns) is scored wrong; and integer answers within ±0.5 and
0.5% of a fractional reference pass as legitimate rounding.

A full run costs roughly **$0.30** with `gpt-4.1-mini` as the agent and `gpt-4.1` as the judge
(~4k input tokens per answerable question), at the prices in `evals/pricing.yaml`.

## Repo layout

```
src/data_agent/        agent, warehouse access, guardrails
src/data_agent/data/   synthetic data generator + data dictionary
src/data_agent/evals/  eval harness: comparison, judge, runner, reports, calibration
evals/                 golden set, pricing, run outputs (evals/runs/ is gitignored)
data/generated/        generated warehouse (gitignored)
frontend/         TypeScript chat UI
tests/            unit tests (LLM mocked)
docs/             architecture and design notes
```

## Getting started

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env    # add your API key(s)
uv sync
uv run python -m data_agent.data.generate   # builds data/generated/desk.duckdb (~3s)
uv run pytest
```

## License

MIT
