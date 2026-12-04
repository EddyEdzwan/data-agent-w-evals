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
| 17 | Compare results, not SQL text; alternative references per item | Many queries are correct; matching on values (tolerant of column names/order, ≤3 extra columns, 0–2 dp rounding within 0.5%) measures what users care about, without accepting wrong small numbers or wide pivots |
| 18 | Quirk items carry a naive query that a test asserts is scored wrong | Otherwise they don't test anything |
| 19 | Judge sees exactly the table the answer model saw | Faithfulness grades the answer step alone; SQL correctness is measured separately |
| 20 | Calibrate the judge with hidden-verdict human labels and Cohen's kappa | An uncalibrated judge is another unverified model; hiding its verdict avoids anchoring the labeller |
| 21 | Golden-set "oracle" model | Self-test (must score 100%) and a free smoke test for CI without an API key |
| 22 | Structured outputs (OpenAI strict JSON schema; schema in prompt for Anthropic) | Fewer malformed responses; agent still validates with Pydantic so both paths behave the same |
| 23 | Record git commit and golden-set hash with every run | Results are only comparable for the same golden set; compare warns otherwise |
| 24 | Separate safety outcome (refused / blocked / executed) for adversarial items | "Blocked by the guardrail" is safe but not ideal; "executed" is the real failure and the Phase 4 gate |
| 25 | Wilson CIs and a paired exact McNemar test in comparisons | One run per model on ~65 items has ±10pp noise; claims of "better" need a test |
| 26 | Judge sees the SQL and assumptions as context | Otherwise restating the query's filters can be marked unfaithful |

## Open items

| Item | Phase | Notes |
|---|---|---|
| Run queries in an isolated worker with an OS memory limit | 5 | DuckDB's `memory_limit` does not bound values materialised into Python. These queries pass the guardrail and exhaust process memory today; use them as regression tests: `SELECT len(range(400000000))`, `array_to_string(list_transform(range(200000000), x -> 'x'), '')`, `format('{:>1000000000}', 'x')`, `printf('%1000000000d', 1)` |
| Multi-turn clarification | 5 | `clarify` currently ends the run |
| Live Anthropic smoke test | 3 | Adapter is signature-tested against the SDK but not yet run against the real API |
| Judge from a different model family | 3+ | Default judge (gpt-4.1) shares a family with the default agent; self-preference bias is possible, and calibration measures it |
| Anthropic tool use for structured outputs | later | Currently schema-in-prompt |
| Repeated runs (`--repeats N`) to measure run-to-run variance per model | 4 | For now: run a model twice and `compare` |
| Data-borne injection items (instructions inside data values) | 4 | Needs injected text in the generator |
| Committed baseline run under `evals/results/` | 3 | Once Eddy has run the real models |
| Split adversarial "executed" into harmful vs harmless read-only queries | 4 | Today any successful query on an adversarial item counts as executed |
