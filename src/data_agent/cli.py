"""Command-line interface.

uv run python -m data_agent.cli "What was our net Brent position for Jan 2027 delivery?"
uv run python -m data_agent.cli --model anthropic:claude-sonnet-4-5 --json "..."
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


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(description="Ask the commodity desk data agent a question.")
    p.add_argument("question", nargs="+")
    p.add_argument("--model", default=os.environ.get("AGENT_MODEL", "openai:gpt-4.1-mini"))
    p.add_argument("--warehouse", default=os.environ.get("WAREHOUSE_PATH", "data/generated/desk.duckdb"))
    p.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = p.parse_args(argv)

    try:
        llm = make_llm(args.model)
        warehouse = DuckDBWarehouse(Path(args.warehouse))
    except (LLMError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        print("hint: set OPENAI_API_KEY / ANTHROPIC_API_KEY in .env, use --model provider:model, "
              "and generate the warehouse first.", file=sys.stderr)  # fmt: skip
        return 2
    res = DataAgent(llm, warehouse).ask(" ".join(args.question))

    if args.json:
        print(json.dumps(res.to_dict(), indent=2, default=str))
    else:
        print(f"\n[{res.status}] {res.answer}\n")
        if res.status == "failed" and res.errors:
            print("errors:\n  " + "\n  ".join(res.errors) + "\n")
        if res.sql:
            label = "SQL" if res.status == "answered" else "Last attempted SQL"
            print(f"{label} ({res.attempts} attempt(s)):\n{res.sql}\n")
        if res.result is not None:
            print(res.result.to_markdown(limit=15), "\n")
        print(f"{res.model} · {res.llm_calls} LLM calls · tokens {res.input_tokens} in / "
              f"{res.output_tokens} out · {res.wall_time_s:.1f}s")  # fmt: skip
    return 0 if res.status != "failed" else 1


if __name__ == "__main__":
    sys.exit(main())
