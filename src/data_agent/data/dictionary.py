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


def expand_tables(tables: list[str]) -> list[str]:
    """Add each table's `related` tables (one level), keeping dictionary order.

    One level is enough for this schema and avoids pulling in everything through chains.
    """
    objects = all_objects()
    wanted = {t for t in tables if t in objects}
    for t in list(wanted):
        wanted.update(r for r in objects[t].get("related", []) if r in objects)
    return [name for name in objects if name in wanted]


def render_for_prompt(tables: list[str] | None = None) -> str:
    """Render (a subset of) the dictionary as plain text for a prompt.

    A subset is expanded with related tables (see expand_tables). The glossary is always included.
    """
    d = load_dictionary()
    objects = all_objects(d)
    names = expand_tables(tables) if tables else list(objects)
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
        if spec.get("related"):
            lines.append(f"  related: {', '.join(spec['related'])}")
        for col, desc in spec["columns"].items():
            lines.append(f"  - {col}: {desc}")
        for q in spec.get("quirks", []):
            lines.append(f"  ! {' '.join(q.split())}")
        lines.append("")
    # The glossary is small and defines business terms (e.g. notional), so always include it.
    lines.append("Glossary:")
    for term, desc in d.get("glossary", {}).items():
        lines.append(f"  - {term}: {desc}")
    return "\n".join(lines).rstrip() + "\n"


def render_overview() -> str:
    """One line per table/view: name and description. Used for the planning step."""
    d = load_dictionary()
    lines = [f"Data as of {d['warehouse']['as_of_date']}, from {d['warehouse']['history_start']}."]
    for name, spec in all_objects(d).items():
        lines.append(f"- {name}: {' '.join(spec['description'].split())}")
    return "\n".join(lines) + "\n"
