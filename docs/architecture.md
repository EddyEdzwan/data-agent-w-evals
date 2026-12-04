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

