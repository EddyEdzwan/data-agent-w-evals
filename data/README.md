# Data

The generator and data dictionary live in [`src/data_agent/data/`](../src/data_agent/data/):

- `generate.py`: seeded generator that writes a DuckDB warehouse
- `reference.py`: static reference data (commodities, books, ports, ...)
- `data_dictionary.yaml`: table/column docs and known quirks, read by the agent
- `dictionary.py`: loads the dictionary and renders it for prompts

```bash
uv run python -m data_agent.data.generate              # -> data/generated/desk.duckdb
uv run python -m data_agent.data.generate --seed 7     # different but equally valid dataset
```

Generated output goes to `data/generated/`, which is gitignored.
