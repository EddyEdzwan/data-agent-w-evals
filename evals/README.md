# Evals

- `golden_set.yaml`: 80 questions with reference SQL and expected behaviour. Run
  `uv run python -m data_agent.evals check` after editing.
- `pricing.yaml`: USD per 1M tokens for cost estimates. **Check current provider prices.**
- `runs/`: one folder per eval run (gitignored). Copy a run's `report.md` into `results/` to
  publish it.

The harness code is in [`src/data_agent/evals/`](../src/data_agent/evals/). See the main README
for how to run it.
