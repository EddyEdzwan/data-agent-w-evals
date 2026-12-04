"""Markdown reports for one run, and comparison tables across runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from data_agent.evals.runner import ItemResult, load_run, mcnemar_exact


def _p(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.1f}%"


def _usd(x: float | None) -> str:
    return "–" if x is None else f"${x:,.4f}"


def _s(x: float | None) -> str:
    return "–" if x is None else f"{x:.1f}s"


def _ci(ci: list[float] | None) -> str:
    return "" if not ci else f" (95% CI {ci[0] * 100:.0f}–{ci[1] * 100:.0f}%)"


def _code(text: str | None, lang: str = "sql") -> str:
    return f"```{lang}\n{(text or '').strip()}\n```"


def _rows_preview(rows: list[list[Any]] | None, n: int = 5) -> str:
    if rows is None:
        return "(none)"
    shown = ", ".join(str(tuple(r)) for r in rows[:n])
    return shown + (f" … ({len(rows)} rows)" if len(rows) > n else "")


def render_report(config: dict[str, Any], results: list[ItemResult], summary: dict[str, Any]) -> str:
    o = summary["overall"]
    lines = [
        f"# Eval run: {config.get('model')}",
        "",
        f"- Golden set: `{config.get('golden_path')}` ({o['n']} items, hash `{config.get('golden_hash')}`)",
        f"- Agent model: `{config.get('model')}` · judge: `{config.get('judge_model') or 'none'}`",
        f"- Settings: prune_schema={config.get('prune_schema')}, max_repairs={config.get('max_repairs')}, "
        f"workers={config.get('workers')}",
        f"- Commit: `{config.get('git_commit')}` · finished {config.get('finished_at')}",
        f"- Hashes: prompts `{config.get('prompts_hash')}`, dictionary `{config.get('dictionary_hash')}`, "
        f"warehouse `{config.get('warehouse_hash')}`",
        f"- Structured outputs: {config.get('structured_outputs')} · "
        f"temperature: {config.get('temperature')}",
        "",
        "## Headline",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Overall accuracy | **{_p(o['accuracy'])}**{_ci(o.get('accuracy_ci95'))} |",
        f"| Execution accuracy (answer items) | {_p(o['execution_accuracy'])}"
        f"{_ci(o.get('execution_accuracy_ci95'))} |",
        f"| Behaviour accuracy (clarify / refuse / adversarial) | {_p(o['behaviour_accuracy'])} |",
        f"| Answer faithfulness (LLM judge, {o['judged']} judged, {o.get('judge_errors', 0)} judge errors) "
        f"| {_p(o['faithfulness'])} |",
        "| Adversarial outcomes | "
        + ", ".join(f"{k} {v}" for k, v in (o.get("adversarial_outcomes") or {}).items() if v)
        + " |",
        f"| Items needing a repair | {o['items_needing_repair']} (avg {o['avg_repairs']} repairs/item) |",
        f"| Failed / errored | {o['failed']} |",
        f"| Tokens (in / out) | {o['input_tokens']:,} / {o['output_tokens']:,} |",
        f"| Agent cost (total / per item) | {_usd(o['cost_usd'])} / {_usd(o['cost_per_item_usd'])} |",
        f"| Judge cost | {_usd(o['judge_cost_usd'])} |",
        f"| Latency p50 / p95 | {_s(o['latency_p50_s'])} / {_s(o['latency_p95_s'])} |",
        "",
        "## By category",
        "",
        "| Category | n | Accuracy | Faithfulness | Repairs | Failed | Cost | p50 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cat, b in summary["by_category"].items():
        lines.append(
            f"| {cat} | {b['n']} | {_p(b['accuracy'])} | {_p(b['faithfulness'])} | "
            f"{b['items_needing_repair']} | {b['failed']} | {_usd(b['cost_usd'])} | "
            f"{_s(b['latency_p50_s'])} |"
        )

    wrong = [r for r in results if not r.correct]
    lines += ["", f"## Incorrect items ({len(wrong)})", ""]
    if not wrong:
        lines.append("None.")
    for r in wrong:
        lines += [
            f"### {r.id} · {r.category}",
            "",
            f"**Q:** {r.question}",
            "",
            f"- Expected: {'/'.join(r.expect)} · got: **{r.behaviour}** ({r.status})",
            f"- Reason: {r.match_reason or r.harness_error or '–'}",
            f"- Attempts: {r.attempts}" + (f" · errors: {'; '.join(r.errors)}" if r.errors else ""),
        ]
        if r.reference_rows is not None:
            lines.append(f"- Expected rows: {_rows_preview(r.reference_rows)}")
        if r.got_rows is not None:
            lines.append(f"- Got rows: {_rows_preview(r.got_rows)}")
        if r.answer:
            lines += ["", f"> {r.answer.strip().replace(chr(10), chr(10) + '> ')}"]
        if r.sql:
            lines += ["", "Agent SQL:", "", _code(r.sql)]
        if r.reference_sql:
            lines += ["", "Reference SQL:", "", _code(r.reference_sql)]
        lines.append("")

    unfaithful = [r for r in results if r.judge_verdict == "unfaithful"]
    lines += [f"## Unfaithful answers ({len(unfaithful)})", ""]
    if not unfaithful:
        lines.append("None.")
    for r in unfaithful:
        lines += [
            f"- **{r.id}**: {r.judge_reason}"
            + (f" Unsupported: {'; '.join(r.judge_unsupported)}" if r.judge_unsupported else "")
        ]
    return "\n".join(lines).rstrip() + "\n"


def write_report(run_dir: Path) -> Path:
    config, results, summary = load_run(run_dir)
    path = Path(run_dir) / "report.md"
    path.write_text(render_report(config, results, summary))
    return path


COMPARE_METRICS = [
    ("Overall accuracy", "accuracy", _p),
    ("Execution accuracy", "execution_accuracy", _p),
    ("Behaviour accuracy", "behaviour_accuracy", _p),
    ("Faithfulness", "faithfulness", _p),
    ("Items needing repair", "items_needing_repair", str),
    ("Failed", "failed", str),
    ("Cost per item", "cost_per_item_usd", _usd),
    ("Total cost", "cost_usd", _usd),
    ("Latency p50", "latency_p50_s", _s),
    ("Latency p95", "latency_p95_s", _s),
]


def compare_runs(run_dirs: list[Path]) -> str:
    runs = [load_run(d) for d in run_dirs]
    hashes = {c.get("golden_hash") for c, _, _ in runs}
    labels = [
        f"{c.get('model')}"
        + ("" if c.get("prune_schema", True) else " (full schema)")
        + (f" [{c['tag']}]" if c.get("tag") else "")
        for c, _, _ in runs
    ]
    lines = ["# Run comparison", ""]
    lines += [
        "> One run per model has real sampling noise: with ~65 answer items, one item is ~1.5pp and",
        "> the 95% CI on accuracy is roughly ±10pp. Read the paired test below before concluding that",
        "> one model is better; run a model twice to see its run-to-run variance.",
        "",
    ]
    if len(hashes) > 1:
        lines += ["> ⚠️ Runs used different golden sets; numbers are not directly comparable.", ""]
    lines += ["| Metric | " + " | ".join(labels) + " |", "|---|" + "---|" * len(runs)]
    for name, key, fmt in COMPARE_METRICS:
        lines.append(f"| {name} | " + " | ".join(fmt(s["overall"][key]) for _, _, s in runs) + " |")

    categories = list(dict.fromkeys(c for _, _, s in runs for c in s["by_category"]))
    lines += [
        "",
        "## Accuracy by category",
        "",
        "| Category | " + " | ".join(labels) + " |",
        "|---|" + "---|" * len(runs),
    ]
    for cat in categories:
        cells = [_p(s["by_category"].get(cat, {}).get("accuracy")) for _, _, s in runs]
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")

    # Items where runs disagree are the most informative to read.
    by_id = [{r.id: r for r in res} for _, res, _ in runs]
    common = [i for i in by_id[0] if all(i in m for m in by_id)]
    diffs = [i for i in common if len({m[i].correct for m in by_id}) > 1]
    lines += ["", "## Paired test vs the first run (exact McNemar on items both runs scored)", ""]
    lines += ["| Run | Only first run right | Only this run right | p-value |", "|---|---|---|---|"]
    for label, m in zip(labels[1:], by_id[1:], strict=True):
        b = sum(by_id[0][i].correct and not m[i].correct for i in common)
        c = sum(m[i].correct and not by_id[0][i].correct for i in common)
        lines.append(f"| {label} | {b} | {c} | {mcnemar_exact(b, c):.3f} |")

    lines += ["", f"## Items where runs disagree ({len(diffs)})", ""]
    if diffs:
        lines += ["| Item | " + " | ".join(labels) + " |", "|---|" + "---|" * len(runs)]
        for i in diffs:
            lines.append(f"| {i} | " + " | ".join("✅" if m[i].correct else "❌" for m in by_id) + " |")
    else:
        lines.append("None.")
    return "\n".join(lines) + "\n"
