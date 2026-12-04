"""Loads the data dictionary and renders it as compact context for an LLM."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

DICTIONARY_PATH = Path(__file__).with_name("data_dictionary.yaml")


@lru_cache(maxsize=1)
def load_dictionary(path: Path = DICTIONARY_PATH) -> dict[str, Any]:
    with path.open() as f:
        return yaml.safe_load(f)


def all_objects(d: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Tables and views in one mapping: name -> spec."""
    d = d or load_dictionary()
    return {**d.get("tables", {}), **d.get("views", {})}


def render_for_prompt(tables: list[str] | None = None) -> str:
    """Render (a subset of) the dictionary as plain text for a prompt.

    Passing a subset of tables keeps prompts small once the agent has picked the relevant ones.
    """
    d = load_dictionary()
    objects = all_objects(d)
    names = tables or list(objects)
    lines = [
        f"Warehouse: {d['warehouse']['name']} (data as of {d['warehouse']['as_of_date']}, "
        f"history from {d['warehouse']['history_start']}, base currency "
        f"{d['warehouse']['base_currency']})",
        "",
    ]
    for name in names:
        spec = objects[name]
        kind = "VIEW" if name in d.get("views", {}) else "TABLE"
        lines.append(f"{kind} {name} -- {' '.join(spec['description'].split())}")
        lines.append(f"  grain: {spec['grain']}")
        for col, desc in spec["columns"].items():
            lines.append(f"  - {col}: {desc}")
        for q in spec.get("quirks", []):
            lines.append(f"  ! {' '.join(q.split())}")
        lines.append("")
    if not tables:
        lines.append("Glossary:")
        for term, desc in d.get("glossary", {}).items():
            lines.append(f"  - {term}: {desc}")
    return "\n".join(lines).rstrip() + "\n"
