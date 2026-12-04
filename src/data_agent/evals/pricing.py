"""Token pricing for cost estimates (see evals/pricing.yaml)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_PRICING_PATH = Path("evals/pricing.yaml")


@lru_cache(maxsize=4)
def load_pricing(path: Path = DEFAULT_PRICING_PATH) -> dict[str, dict[str, float]]:
    if not Path(path).exists():
        return {}
    with Path(path).open() as f:
        return (yaml.safe_load(f) or {}).get("models", {})


def cost_usd(
    model: str, input_tokens: int, output_tokens: int, path: Path = DEFAULT_PRICING_PATH
) -> float | None:
    """Estimated cost, or None if the model has no listed price."""
    price = load_pricing(path).get(model)
    if price is None:
        return None
    return (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000
