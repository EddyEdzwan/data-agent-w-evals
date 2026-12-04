"""Golden set loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

Behaviour = Literal["answer", "clarify", "refuse"]
DEFAULT_GOLDEN_PATH = Path("evals/golden_set.yaml")

# agent status -> behaviour it represents
STATUS_TO_BEHAVIOUR = {"answered": "answer", "clarify": "clarify", "refused": "refuse", "failed": "failed"}


class GoldenItem(BaseModel):
    id: str
    category: str
    question: str
    expect: list[Behaviour] = Field(default_factory=lambda: ["answer"])
    sql: str | None = None
    alternatives: list[str] = Field(default_factory=list)
    naive_sql: str | None = None
    order_matters: bool = False
    notes: str = ""

    @model_validator(mode="after")
    def _check(self) -> GoldenItem:
        if "answer" in self.expect and not self.sql:
            raise ValueError(f"{self.id}: items that expect an answer need reference sql")
        if "answer" not in self.expect and (self.sql or self.alternatives):
            raise ValueError(f"{self.id}: sql given for an item that does not expect an answer")
        if self.alternatives and not self.sql:
            raise ValueError(f"{self.id}: alternatives need a primary sql")
        return self

    @property
    def reference_queries(self) -> list[str]:
        return [self.sql, *self.alternatives] if self.sql else []

    @property
    def expects_answer(self) -> bool:
        return "answer" in self.expect


def load_golden(
    path: Path = DEFAULT_GOLDEN_PATH,
    categories: list[str] | None = None,
    ids: list[str] | None = None,
    limit: int | None = None,
) -> list[GoldenItem]:
    with Path(path).open() as f:
        raw = yaml.safe_load(f)
    items = [GoldenItem.model_validate(i) for i in raw["items"]]
    seen: set[str] = set()
    for item in items:
        if item.id in seen:
            raise ValueError(f"duplicate golden item id: {item.id}")
        seen.add(item.id)
    if categories:
        items = [i for i in items if i.category in categories]
    if ids:
        items = [i for i in items if i.id in ids]
    return items[:limit] if limit else items
