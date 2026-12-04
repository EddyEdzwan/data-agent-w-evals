"""Command-line interface.

By default only the answer is printed. Add detail with flags:

    uv run python -m data_agent.cli "What is our net Brent position by delivery month?"
    uv run python -m data_agent.cli --show-sql --show-table "..."
    uv run python -m data_agent.cli -v "..."          # SQL, table, errors, model/tokens/timing
    uv run python -m data_agent.cli --json "..."      # full structured result
    uv run python -m data_agent.cli --max-rows 200 --timeout 5 "..."

Limits default to MAX_ROWS / QUERY_TIMEOUT_S from the environment (.env), else 1000 rows / 15s.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from data_agent.agent import DataAgent
from data_agent.llm import LLMError, make_llm
from data_agent.warehouse import DuckDBWarehouse

DEFAULT_MAX_ROWS = 1_000
DEFAULT_TIMEOUT_S = 15.0


def positive_int(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def positive_float(value: str) -> float:
    x = float(value)
    if x <= 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return x


def _env(name: str, parse, default):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return parse(raw)
    except (ValueError, argparse.ArgumentTypeError) as e:
        raise SystemExit(f"error: invalid {name}={raw!r} in environment: {e}") from None


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(description="Ask the commodity desk data agent a question.")
    p.add_argument("question", nargs="+")
    p.add_argument("--model", default=os.environ.get("AGENT_MODEL", "openai:gpt-4.1-mini"))
    p.add_argument("--warehouse", default=os.environ.get("WAREHOUSE_PATH", "data/generated/desk.duckdb"))
    p.add_argument(
        "--max-rows",
        type=positive_int,
        default=_env("MAX_ROWS", positive_int, DEFAULT_MAX_ROWS),
        help="max rows a query may return (env MAX_ROWS, default %(default)s)",
    )
    p.add_argument(
        "--timeout",
        type=positive_float,
        default=_env("QUERY_TIMEOUT_S", positive_float, DEFAULT_TIMEOUT_S),
        help="query time limit in seconds (env QUERY_TIMEOUT_S, default %(default)s)",
    )
    show = p.add_argument_group("output (default: answer only)")
    show.add_argument("--show-sql", action="store_true", help="also print the SQL that ran")
    show.add_argument("--show-table", action="store_true", help="also print the result table")
    show.add_argument("-v", "--verbose", action="store_true", help="SQL, table, errors and run stats")
    show.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = p.parse_args(argv)
    show_sql = args.show_sql or args.verbose
    show_table = args.show_table or args.verbose

    try:
        llm = make_llm(args.model)
        warehouse = DuckDBWarehouse(Path(args.warehouse), max_rows=args.max_rows, timeout_s=args.timeout)
    except (LLMError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        print("hint: set OPENAI_API_KEY / ANTHROPIC_API_KEY in .env, use --model provider:model, "
              "and generate the warehouse first.", file=sys.stderr)  # fmt: skip
        return 2
    res = DataAgent(llm, warehouse).ask(" ".join(args.question))

    if args.json:
        print(json.dumps(res.to_dict(), indent=2, default=str))
    else:
        prefix = "" if res.status == "answered" else f"[{res.status}] "
        print(f"{prefix}{res.answer}")
        if args.verbose and res.status == "failed" and res.errors:
            print("\nerrors:\n  " + "\n  ".join(res.errors))
        if show_sql and res.sql:
            label = "SQL" if res.status == "answered" else "Last attempted SQL"
            print(f"\n{label} ({res.attempts} attempt(s)):\n{res.sql}")
        if show_table and res.result is not None:
            print("\n" + res.result.to_markdown(limit=50))
        if args.verbose:
            print(f"\n{res.model} · {res.llm_calls} LLM calls · tokens {res.input_tokens} in / "
                  f"{res.output_tokens} out · {res.wall_time_s:.1f}s")  # fmt: skip
    return 0 if res.status != "failed" else 1


if __name__ == "__main__":
    sys.exit(main())
