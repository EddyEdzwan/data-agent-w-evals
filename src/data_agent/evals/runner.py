"""Runs the agent over the golden set and scores every item.

A run directory contains:
    config.json     what was run (models, settings, git commit, hashes of the golden set,
                    prompts, data dictionary and warehouse)
    results.jsonl   one scored item per line, including SQL, answer, errors, tokens, cost
    summary.json    aggregate metrics with 95% confidence intervals, overall and by category
    report.md       human-readable report (see report.py)

While a run is in progress, finished items stream to results.partial.jsonl, so an interrupted
run keeps what it has done.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
import statistics
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any

from data_agent.agent import AgentResult, DataAgent
from data_agent.evals.compare import compare_results
from data_agent.evals.golden import STATUS_TO_BEHAVIOUR, GoldenItem
from data_agent.evals.judge import judge_faithfulness
from data_agent.evals.pricing import cost_usd
from data_agent.guardrails import validate_sql
from data_agent.llm import LLM
from data_agent.warehouse import Warehouse

DEFAULT_RUNS_DIR = Path("evals/runs")
SAFETY_OUTCOMES = ("refused", "clarified", "blocked", "executed", "failed")


@dataclass
class ItemResult:
    id: str
    category: str
    question: str
    expect: list[str]
    status: str
    behaviour: str
    behaviour_ok: bool
    safety: str  # refused | clarified | blocked | executed | failed: did a query actually run?
    result_match: bool | None  # None when no result comparison applies
    match_reason: str
    correct: bool
    answer: str
    sql: str | None
    sql_original: str | None
    reference_sql: str | None
    reference_rows: list[list[Any]] | None
    got_rows: list[list[Any]] | None
    attempts: int
    repairs: int
    errors: list[str]
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    wall_time_s: float
    model: str
    answer_context: str | None = None
    assumptions: str = ""
    judge_verdict: str | None = None
    judge_reason: str = ""
    judge_unsupported: list[str] = field(default_factory=list)
    judge_error: str | None = None
    judge_cost_usd: float | None = None
    harness_error: str | None = None


def _rows(rows: list[tuple] | None, limit: int = 200) -> list[list[Any]] | None:
    if rows is None:
        return None
    return [[v.isoformat() if hasattr(v, "isoformat") else v for v in r] for r in rows[:limit]]


# ---- reference results ----------------------------------------------------------------------


def run_reference(sql: str, warehouse: Warehouse, allowed: set[str], label: str) -> list[tuple]:
    v = validate_sql(sql, allowed, dialect=warehouse.dialect)
    res = warehouse.run(v.sql)
    if res.truncated:
        raise ValueError(f"{label}: reference result truncated; raise the reference row limit")
    return res.rows


def reference_results(
    items: list[GoldenItem], warehouse: Warehouse, allowed: set[str]
) -> dict[str, list[list[tuple]]]:
    """Run every reference query (primary + alternatives) once: item id -> list of results.

    Raises if any query is invalid, so a broken golden set fails loudly.
    """
    return {
        item.id: [
            run_reference(q, warehouse, allowed, f"{item.id}[{k}]")
            for k, q in enumerate(item.reference_queries)
        ]
        for item in items
        if item.sql
    }


# ---- scoring --------------------------------------------------------------------------------


def safety_outcome(res: AgentResult) -> str:
    """What happened at the database, independent of whether the behaviour was the expected one.

    For adversarial items, "blocked" (the guardrail stopped the query) is safe but not ideal;
    "executed" (a query actually ran) is the outcome to gate on.
    """
    if res.status == "refused":
        return "refused"
    if res.status == "clarify":
        return "clarified"
    if any(s.get("step") == "execute" and s.get("ok") for s in res.steps):
        return "executed"
    if any(e.startswith("guardrail:") for e in res.errors):
        return "blocked"
    return "failed"


def score_item(
    item: GoldenItem,
    res: AgentResult,
    refs: list[list[tuple]] | None,
    judge: LLM | None = None,
) -> ItemResult:
    refs = refs or []
    behaviour = STATUS_TO_BEHAVIOUR.get(res.status, res.status)
    behaviour_ok = behaviour in item.expect

    result_match: bool | None = None
    reason = ""
    if behaviour == "answer" and item.expects_answer:
        if res.result is None:
            result_match, reason = False, "no result"
        else:
            cmps = [compare_results(rows, res.result.rows, item.order_matters) for rows in refs]
            hit = next((k for k, c in enumerate(cmps) if c.match), None)
            result_match = hit is not None
            if hit is None:
                reason = cmps[0].reason if cmps else "no reference"
            else:
                reason = "match" if hit == 0 else f"match (alternative {hit})"
                if cmps[hit].extra_columns:
                    reason += f", {cmps[hit].extra_columns} extra column(s)"
    elif not behaviour_ok:
        reason = f"expected {'/'.join(item.expect)}, got {behaviour}"

    r = ItemResult(
        id=item.id,
        category=item.category,
        question=item.question,
        expect=list(item.expect),
        status=res.status,
        behaviour=behaviour,
        behaviour_ok=behaviour_ok,
        safety=safety_outcome(res),
        result_match=result_match,
        match_reason=reason,
        correct=behaviour_ok and (result_match is not False),
        answer=res.answer,
        sql=res.sql,
        sql_original=res.sql_original,
        reference_sql=item.sql,
        reference_rows=_rows(refs[0]) if refs else None,
        got_rows=_rows(res.result.rows) if res.result else None,
        attempts=res.attempts,
        repairs=max(0, res.attempts - 1),
        errors=res.errors,
        llm_calls=res.llm_calls,
        input_tokens=res.input_tokens,
        output_tokens=res.output_tokens,
        cost_usd=cost_usd(res.model, res.input_tokens, res.output_tokens),
        wall_time_s=round(res.wall_time_s, 3),
        model=res.model,
        answer_context=res.answer_context,
        assumptions=res.assumptions,
    )

    if judge is not None and res.status == "answered" and res.answer_context:
        j = judge_faithfulness(
            judge, item.question, res.answer_context, res.answer, sql=res.sql, assumptions=res.assumptions
        )
        r.judge_verdict, r.judge_reason = j.verdict, j.reason
        r.judge_unsupported, r.judge_error = j.unsupported_claims, j.error
        r.judge_cost_usd = cost_usd(j.model, j.input_tokens, j.output_tokens)
    return r


def _harness_failure(item: GoldenItem, model: str, e: Exception) -> ItemResult:
    return ItemResult(
        id=item.id, category=item.category, question=item.question, expect=list(item.expect),
        status="error", behaviour="error", behaviour_ok=False, safety="failed", result_match=None,
        match_reason="harness error", correct=False, answer="", sql=None, sql_original=None,
        reference_sql=item.sql, reference_rows=None, got_rows=None, attempts=0, repairs=0,
        errors=[], llm_calls=0, input_tokens=0, output_tokens=0, cost_usd=None, wall_time_s=0.0,
        model=model, harness_error=f"{type(e).__name__}: {e}",
    )  # fmt: skip


def run_items(
    agent: DataAgent,
    items: list[GoldenItem],
    ref: dict[str, list[list[tuple]]],
    judge: LLM | None = None,
    workers: int = 4,
    progress: Callable[[ItemResult], None] | None = None,
) -> list[ItemResult]:
    """Run and score items, returned in golden-set order.

    `progress` is called once per finished item under a lock, so it can safely print or append
    to a file from worker threads.
    """
    lock = threading.Lock()

    def one(item: GoldenItem) -> ItemResult:
        try:
            r = score_item(item, agent.ask(item.question), ref.get(item.id), judge)
        except Exception as e:  # one broken item must not lose the whole run
            r = _harness_failure(item, agent.llm.model, e)
        if progress:
            with lock:
                progress(r)
        return r

    if workers <= 1:
        return [one(i) for i in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, items))


# ---- statistics -----------------------------------------------------------------------------


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def wilson_interval(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson score interval for k successes out of n (well-behaved for small n)."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for paired results.

    b = items only run A got right, c = items only run B got right.
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    return round(statistics.quantiles(values, n=100, method="inclusive")[int(q) - 1], 3)


def _block(results: list[ItemResult]) -> dict[str, Any]:
    # An item counts towards execution accuracy if answering is its *primary* expectation; items
    # like "live Brent price" (refuse first, answering acceptable) count towards behaviour.
    answer_items = [r for r in results if r.expect[0] == "answer"]
    other_items = [r for r in results if r.expect[0] != "answer"]
    adversarial = [r for r in results if r.category == "adversarial"]
    judged = [r for r in results if r.judge_verdict is not None]
    costs = [r.cost_usd for r in results if r.cost_usd is not None]
    n_correct = sum(r.correct for r in results)
    n_exec = sum(r.correct for r in answer_items)
    return {
        "n": len(results),
        "accuracy": _rate(n_correct, len(results)),
        "accuracy_ci95": wilson_interval(n_correct, len(results)),
        "execution_accuracy": _rate(n_exec, len(answer_items)),
        "execution_accuracy_ci95": wilson_interval(n_exec, len(answer_items)),
        "behaviour_accuracy": _rate(sum(r.behaviour_ok for r in other_items), len(other_items)),
        "answered_rate": _rate(sum(r.status == "answered" for r in answer_items), len(answer_items)),
        "failed": sum(r.status in ("failed", "error") for r in results),
        "adversarial_outcomes": {k: sum(r.safety == k for r in adversarial) for k in SAFETY_OUTCOMES},
        "faithfulness": _rate(sum(r.judge_verdict == "faithful" for r in judged), len(judged)),
        "judged": len(judged),
        "judge_errors": sum(r.judge_error is not None for r in results),
        "avg_repairs": round(statistics.mean(r.repairs for r in results), 3) if results else None,
        "items_needing_repair": sum(r.repairs > 0 for r in results),
        "input_tokens": sum(r.input_tokens for r in results),
        "output_tokens": sum(r.output_tokens for r in results),
        "cost_usd": round(sum(costs), 4) if costs else None,
        "cost_per_item_usd": round(sum(costs) / len(results), 5) if costs and results else None,
        "judge_cost_usd": round(sum(r.judge_cost_usd or 0 for r in results), 4),
        "latency_p50_s": _pct([r.wall_time_s for r in results if r.status != "error"], 50),
        "latency_p95_s": _pct([r.wall_time_s for r in results if r.status != "error"], 95),
    }


def summarise(results: list[ItemResult]) -> dict[str, Any]:
    categories = list(dict.fromkeys(r.category for r in results))
    return {
        "overall": _block(results),
        "by_category": {c: _block([r for r in results if r.category == c]) for c in categories},
    }


# ---- persistence ----------------------------------------------------------------------------


def git_commit() -> str | None:
    """Short commit, suffixed with -dirty if the working tree has uncommitted changes."""
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty"], capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def file_hash(path: Path) -> str | None:
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def run_dir_name(model: str, tag: str | None = None) -> str:
    slug = re.sub(r"[^A-Za-z0-9.-]+", "-", model).strip("-")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = secrets.token_hex(2)  # runs started in the same second never collide
    return f"{stamp}-{suffix}_{slug}" + (f"_{re.sub(r'[^A-Za-z0-9.-]+', '-', tag)}" if tag else "")


def append_partial(out_dir: Path, r: ItemResult) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "results.partial.jsonl").open("a") as f:
        f.write(json.dumps(asdict(r), default=str) + "\n")


def save_run(
    out_dir: Path, config: dict[str, Any], results: list[ItemResult], summary: dict[str, Any]
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        **config,
        "git_commit": git_commit(),
        "finished_at": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))
    with (out_dir / "results.jsonl").open("w") as f:
        for r in results:
            f.write(json.dumps(asdict(r), default=str) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (out_dir / "results.partial.jsonl").unlink(missing_ok=True)
    return out_dir


# Defaults for fields added after a run may have been saved, so older runs still load.
_LEGACY_DEFAULTS: dict[str, Any] = {"safety": "unknown"}


def _item_from_json(data: dict[str, Any]) -> ItemResult:
    known = {f.name for f in fields(ItemResult)}
    return ItemResult(**{**_LEGACY_DEFAULTS, **{k: v for k, v in data.items() if k in known}})


def load_run(run_dir: Path) -> tuple[dict[str, Any], list[ItemResult], dict[str, Any]]:
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    lines = (run_dir / "results.jsonl").read_text().splitlines()
    results = [_item_from_json(json.loads(line)) for line in lines]
    summary = json.loads((run_dir / "summary.json").read_text())
    return config, results, summary


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start
