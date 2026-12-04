"""Eval harness CLI.

uv run python -m data_agent.evals check                       # validate the golden set
uv run python -m data_agent.evals run                         # full run, AGENT_MODEL + JUDGE_MODEL
uv run python -m data_agent.evals run --model openai:gpt-4.1 --categories quirks time
uv run python -m data_agent.evals run --no-prune --tag full-schema
uv run python -m data_agent.evals compare evals/runs/A evals/runs/B
uv run python -m data_agent.evals calibrate-export evals/runs/A --n 40
uv run python -m data_agent.evals calibrate-score evals/runs/A
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from data_agent import prompts as prompts_module
from data_agent.agent import DataAgent
from data_agent.data.dictionary import DICTIONARY_PATH, all_objects
from data_agent.evals import calibration, report, runner
from data_agent.evals.golden import DEFAULT_GOLDEN_PATH, load_golden
from data_agent.llm import LLMError, make_llm
from data_agent.warehouse import DuckDBWarehouse

DEFAULT_WAREHOUSE = "data/generated/desk.duckdb"


def _warehouse(path: str, **kw) -> DuckDBWarehouse:
    return DuckDBWarehouse(Path(path), **kw)


def cmd_check(args: argparse.Namespace) -> int:
    items = load_golden(Path(args.golden))
    wh = _warehouse(args.warehouse, max_rows=100_000)
    ref = runner.reference_results(items, wh, set(all_objects()))
    empty = [i for i, rows in ref.items() if not rows]
    cats: dict[str, int] = {}
    for i in items:
        cats[i.category] = cats.get(i.category, 0) + 1
    print(
        f"{len(items)} items, {len(ref)} reference queries OK · "
        + ", ".join(f"{c}: {n}" for c, n in cats.items())
    )
    if empty:
        print(f"error: reference queries returned no rows: {', '.join(empty)}", file=sys.stderr)
        return 1
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    items = load_golden(Path(args.golden), args.categories, args.ids, args.limit)
    if not items:
        print("error: no golden items selected", file=sys.stderr)
        return 2
    try:
        llm = make_llm(args.model)
        judge = None if args.judge_model.lower() == "none" else make_llm(args.judge_model)
    except LLMError as e:
        print(
            f"error: {e}\nhint: set API keys in .env; use --judge-model none to skip judging", file=sys.stderr
        )
        return 2

    ref_wh = _warehouse(args.warehouse, max_rows=100_000)
    ref = runner.reference_results(items, ref_wh, set(all_objects()))
    agent_wh = _warehouse(args.warehouse, max_rows=args.max_rows, timeout_s=args.timeout)
    agent = DataAgent(llm, agent_wh, max_repairs=args.max_repairs, prune_schema=args.prune)

    out = Path(args.out) / runner.run_dir_name(llm.model, args.tag)
    done = 0

    def progress(r: runner.ItemResult) -> None:  # called under the runner's lock
        nonlocal done
        done += 1
        runner.append_partial(out, r)
        mark = "✓" if r.correct else "✗"
        print(
            f"[{done:>3}/{len(items)}] {mark} {r.id:<4} {r.behaviour:<8} "
            f"{r.wall_time_s:5.1f}s  {r.match_reason}",
            flush=True,
        )

    results, elapsed = runner.timed(
        lambda: runner.run_items(agent, items, ref, judge, args.workers, progress)
    )
    summary = runner.summarise(results)
    config = {
        "model": llm.model,
        "judge_model": judge.model if judge else None,
        "golden_path": str(args.golden),
        "golden_hash": runner.file_hash(Path(args.golden)),
        "prompts_hash": runner.file_hash(Path(prompts_module.__file__)),
        "dictionary_hash": runner.file_hash(DICTIONARY_PATH),
        "warehouse_hash": runner.file_hash(Path(args.warehouse)),
        "temperature": getattr(llm, "temperature", None),
        "structured_outputs": getattr(llm, "supports_schema", None),
        "item_ids": [i.id for i in items],
        "prune_schema": args.prune,
        "max_repairs": args.max_repairs,
        "max_rows": args.max_rows,
        "timeout_s": args.timeout,
        "workers": args.workers,
        "tag": args.tag,
        "elapsed_s": round(elapsed, 1),
    }
    runner.save_run(out, config, results, summary)
    path = report.write_report(out)

    o = summary["overall"]
    print(
        f"\naccuracy {report._p(o['accuracy'])} · execution {report._p(o['execution_accuracy'])} · "
        f"behaviour {report._p(o['behaviour_accuracy'])} · faithfulness {report._p(o['faithfulness'])} · "
        f"cost {report._usd(o['cost_usd'])} · {elapsed:.0f}s"
    )
    print(f"report: {path}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    print(report.write_report(Path(args.run)))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    text = report.compare_runs([Path(r) for r in args.runs])
    if args.out:
        Path(args.out).write_text(text)
        print(args.out)
    else:
        print(text)
    return 0


def cmd_calibrate_export(args: argparse.Namespace) -> int:
    try:
        path = calibration.export_sample(Path(args.run), n=args.n, seed=args.seed, force=args.force)
    except FileExistsError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote {path}\nfill in human_label (faithful/unfaithful) for each row, then run calibrate-score")
    return 0


def cmd_calibrate_score(args: argparse.Namespace) -> int:
    r = calibration.score_labels(Path(args.run), Path(args.labels) if args.labels else None)
    k = "undefined" if r.kappa is None else f"{r.kappa:.3f}"
    print(f"{r.n} labelled · agreement {r.agreement:.1%} · Cohen's kappa {k} ({r.interpretation()})")
    print("note: the sample is stratified by judge verdict, so these figures describe that sample")
    print("confusion (rows = human, cols = judge):")
    for h, row in r.confusion.items():
        print(f"  {h:<11} " + "  ".join(f"{m}={c}" for m, c in row.items()))
    for d in r.disagreements:
        print(f"  disagree {d['id']}: human={d['human']} judge={d['judge']} {d['notes']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m data_agent.evals", description="Eval harness for the data agent."
    )
    p.add_argument("--golden", default=str(DEFAULT_GOLDEN_PATH))
    p.add_argument("--warehouse", default=os.environ.get("WAREHOUSE_PATH", DEFAULT_WAREHOUSE))
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="validate the golden set against the warehouse").set_defaults(fn=cmd_check)

    r = sub.add_parser("run", help="run the agent over the golden set and score it")
    r.add_argument("--model", default=os.environ.get("AGENT_MODEL", "openai:gpt-4.1-mini"))
    r.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "openai:gpt-4.1"),
                   help="faithfulness judge, or 'none' to skip")  # fmt: skip
    r.add_argument("--categories", nargs="+")
    r.add_argument("--ids", nargs="+")
    r.add_argument("--limit", type=int)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--max-repairs", type=int, default=2)
    r.add_argument("--max-rows", type=int, default=1_000)
    r.add_argument("--timeout", type=float, default=15.0)
    r.add_argument(
        "--no-prune", dest="prune", action="store_false", help="send the full schema to the SQL step"
    )
    r.add_argument("--tag", help="label for the run directory and comparison tables")
    r.add_argument("--out", default=str(runner.DEFAULT_RUNS_DIR))
    r.set_defaults(fn=cmd_run)

    rep = sub.add_parser("report", help="re-render report.md for a run")
    rep.add_argument("run")
    rep.set_defaults(fn=cmd_report)

    c = sub.add_parser("compare", help="compare several runs side by side")
    c.add_argument("runs", nargs="+")
    c.add_argument("--out")
    c.set_defaults(fn=cmd_compare)

    ce = sub.add_parser("calibrate-export", help="export judged answers for human labelling")
    ce.add_argument("run")
    ce.add_argument("--n", type=int, default=40)
    ce.add_argument("--seed", type=int, default=0)
    ce.add_argument("--force", action="store_true", help="overwrite an existing labels file")
    ce.set_defaults(fn=cmd_calibrate_export)

    cs = sub.add_parser("calibrate-score", help="score human labels against the judge (Cohen's kappa)")
    cs.add_argument("run")
    cs.add_argument("--labels")
    cs.set_defaults(fn=cmd_calibrate_score)
    return p


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
