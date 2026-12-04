# Architecture

Design notes and decision log. Filled in as the phases land.

## Decisions

| # | Decision | Why |
|---|---|---|
| 1 | DuckDB as the default warehouse, behind an interface | Free, runs anywhere; Snowflake/Postgres can be swapped in for a customer deployment |
| 2 | Compare results by result set, not SQL string | Many different SQL queries are correct; what matters is the answer |
| 3 | Calibrate the LLM judge against human labels | An uncalibrated judge is just another unverified model |
| 4 | Provider-agnostic LLM layer | Enables model comparison and avoids lock-in |
