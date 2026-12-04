"""Judge calibration: how far can the LLM faithfulness judge be trusted?

1. `export` writes a sample of judged answers to a CSV for a human to label. The judge's verdict
   is NOT in the file, so the labeller isn't anchored by it.
2. The human fills in `human_label` with "faithful" or "unfaithful".
3. `score` joins the labels with the judge verdicts and reports agreement and Cohen's kappa.

Sampling is stratified by judge verdict where possible, so the sample contains enough
"unfaithful" cases to measure agreement on them (they are usually rare). This means agreement and
kappa describe the *stratified sample*, not the run's natural mix; they answer "does the judge agree
with a human on both kinds of case?", which is what matters for trusting it.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

from data_agent.evals.runner import load_run

LABELS = ("faithful", "unfaithful")
# The labeller sees exactly what the judge sees (question, SQL, assumptions, result, answer),
# so disagreements reflect judgement rather than different information.
CSV_FIELDS = ["id", "question", "sql", "assumptions", "query_result", "answer", "human_label", "notes"]


def export_sample(
    run_dir: Path, n: int = 40, seed: int = 0, out: Path | None = None, force: bool = False
) -> Path:
    out = out or Path(run_dir) / "calibration_labels.csv"
    if out.exists() and not force:
        raise FileExistsError(f"{out} already exists (it may contain your labels); use --force to overwrite")
    _, results, _ = load_run(run_dir)
    judged = [r for r in results if r.judge_verdict in LABELS]
    if not judged:
        raise ValueError("no judged answers in this run (was it run with a judge model?)")
    rng = random.Random(seed)
    unfaithful = [r for r in judged if r.judge_verdict == "unfaithful"]
    faithful = [r for r in judged if r.judge_verdict == "faithful"]
    take_unf = min(len(unfaithful), n // 2)
    sample = rng.sample(unfaithful, take_unf) + rng.sample(faithful, min(len(faithful), n - take_unf))
    rng.shuffle(sample)

    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in sample:
            w.writerow(
                {
                    "id": r.id,
                    "question": r.question,
                    "sql": r.sql or "",
                    "assumptions": r.assumptions,
                    "query_result": r.answer_context or "",
                    "answer": r.answer,
                    "human_label": "",
                    "notes": "",
                }  # fmt: skip
            )
    return out


def cohens_kappa(a: list[str], b: list[str], labels: tuple[str, ...] = LABELS) -> float | None:
    """Cohen's kappa for two raters. None if undefined (e.g. both raters used one label only)."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    n = len(a)
    p_observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    p_expected = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    if p_expected == 1:
        return None
    return (p_observed - p_expected) / (1 - p_expected)


@dataclass
class CalibrationResult:
    n: int
    agreement: float
    kappa: float | None
    confusion: dict[str, dict[str, int]]  # human label -> judge label -> count
    disagreements: list[dict[str, str]]

    def interpretation(self) -> str:
        k = self.kappa
        if k is None:
            return "undefined (labels have no variation)"
        for threshold, text in [
            (0.8, "almost perfect"),
            (0.6, "substantial"),
            (0.4, "moderate"),
            (0.2, "fair"),
        ]:
            if k > threshold:
                return text
        return "slight or none"


def score_labels(run_dir: Path, labels_csv: Path | None = None) -> CalibrationResult:
    _, results, _ = load_run(run_dir)
    judge = {r.id: r.judge_verdict for r in results}
    labels_csv = labels_csv or Path(run_dir) / "calibration_labels.csv"
    human, machine, disagreements = [], [], []
    with Path(labels_csv).open() as f:
        for row in csv.DictReader(f):
            label = (row.get("human_label") or "").strip().lower()
            if not label:
                continue
            if label not in LABELS:
                raise ValueError(f"{row['id']}: human_label must be one of {LABELS}, got {label!r}")
            if judge.get(row["id"]) not in LABELS:
                continue
            human.append(label)
            machine.append(judge[row["id"]])
            if label != judge[row["id"]]:
                disagreements.append({"id": row["id"], "human": label, "judge": judge[row["id"]],
                                      "notes": row.get("notes", "")})  # fmt: skip
    if not human:
        raise ValueError("no labelled rows found; fill in the human_label column")
    confusion = {h: {m: 0 for m in LABELS} for h in LABELS}
    for h, m in zip(human, machine, strict=True):
        confusion[h][m] += 1
    result = CalibrationResult(
        n=len(human),
        agreement=sum(h == m for h, m in zip(human, machine, strict=True)) / len(human),
        kappa=cohens_kappa(human, machine),
        confusion=confusion,
        disagreements=disagreements,
    )
    (Path(run_dir) / "calibration.json").write_text(json.dumps(result.__dict__, indent=2))
    return result
