# Architecture

Design notes and decision log. Filled in as the phases land.

## Decisions

| # | Decision | Why |
|---|---|---|
| 1 | DuckDB as the default warehouse, behind an interface | Free, runs anywhere; Snowflake/Postgres can be swapped in for a customer deployment |
| 2 | Compare results by result set, not SQL string | Many different SQL queries are correct; what matters is the answer |
| 3 | Calibrate the LLM judge against human labels | An uncalibrated judge is just another unverified model |
| 4 | Provider-agnostic LLM layer | Enables model comparison and avoids lock-in |
| 5 | Synthetic data with documented, tested quirks | Real customer data is messy; an agent evaluated only on clean data overstates its accuracy |
| 6 | One row per trade *version* in `trades` | Mirrors how trading systems store amendments; tests whether the agent reads the dictionary |
| 7 | Seeded stdlib `random`, no NumPy/Pandas | Deterministic, fast (~3s), and a minimal dependency footprint |
| 8 | Data dictionary as YAML, rendered per-table into prompts | Keeps prompts small once relevant tables are chosen; the same file documents the data for humans |
| 9 | LangGraph state machine instead of a free-form tool-calling loop | Deterministic, inspectable control flow; every path (refuse, clarify, repair, give up) is explicit and testable |
| 10 | Validate SQL with sqlglot **and** lock down the connection | Defence in depth: either layer alone stops writes and file/network access |
| 11 | Run the validator's normalised SQL, keep the original for display | What runs is exactly what was checked; no parser differential |
| 12 | Planner picks tables; related tables and glossary always added | Smaller prompts without losing dependencies like `fx_rates`; `prune_schema` flag lets evals measure the trade-off |
| 13 | Fail closed on unexpected planner output | An unparseable decision is not a licence to run a query |
| 14 | Record tokens/latency on failed LLM calls too | Weaker models fail more; dropping failed calls would bias cost comparisons in their favour |
| 15 | One connection, one cursor per query | Concurrent callers don't block each other; a timeout interrupts only its own query |
| 16 | Scripted `FakeLLM` for tests; live tests behind a `live` marker | CI needs no API key and is deterministic; real-model behaviour is checked separately |

## Open items

| Item | Phase | Notes |
|---|---|---|
| Run queries in an isolated worker with an OS memory limit | 5 | DuckDB's `memory_limit` does not bound values materialised into Python. These queries pass the guardrail and exhaust process memory today; use them as regression tests: `SELECT len(range(400000000))`, `array_to_string(list_transform(range(200000000), x -> 'x'), '')`, `format('{:>1000000000}', 'x')`, `printf('%1000000000d', 1)` |
| Structured outputs (OpenAI `json_schema`, Anthropic tool use) with Pydantic models | 3 | Replace tolerant JSON parsing |
| Multi-turn clarification | 5 | `clarify` currently ends the run |
| Live Anthropic smoke test | 3 | Adapter is signature-tested against the SDK but not yet run against the real API |

