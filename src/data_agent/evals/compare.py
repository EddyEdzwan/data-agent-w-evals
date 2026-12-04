"""Result-set comparison: is the agent's result the same answer as the reference result?

Many different queries are correct, so we compare results, not SQL text. Rules:

- Same number of rows.
- Every reference column must be matched by a distinct agent column with the same values. The
  agent may return extra columns (e.g. a name next to an id) in any order; column names are
  ignored. For small results (up to SMALL_RESULT_ROWS rows), at most MAX_EXTRA_COLUMNS extra
  columns are allowed, so a wide pivot (e.g. twelve monthly values as columns) can't match just
  because one column happens to be right. Larger lists (e.g. SELECT * of matching rows) are not
  capped: a coincidental full-column match across many rows is implausible.
- Rows are compared as a multiset unless the item says order matters.
- Numbers match if they agree to a relative 1e-4, or if the agent's value is the reference rounded
  (half-up or half-even) to 0-6 decimal places and within 0.5% of it. So 62.26 matches 62.2586 and
  0.2127 matches 0.212658, but 0.21 does not (1.3% off), and tiny values are never matched by an
  absolute tolerance.
- Booleans only match booleans. Integers and floats compare equal.
- Dates and midnight timestamps compare equal; 'YYYY-MM', 'Sep 2026' and 'September 2026' match
  the first of the month; 'Sep' and 'September' normalise to the month name.
- Text compares case-insensitively after trimming.

Known limitation: a reshaped result (e.g. two values returned as two rows instead of two columns)
does not match. That is counted as a miss, and shows up in the failure report for review.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any

REL_TOL = 1e-4
ROUNDING_REL_TOL = 0.005  # a rounded value may be at most 0.5% away from the reference
MAX_EXTRA_COLUMNS = 3
SMALL_RESULT_ROWS = 3
MAX_COLUMN_PERMUTATIONS = 2_000
GREEDY_ROW_LIMIT = 300  # tolerant (order-insensitive) row matching is O(n^2); fine up to here

_YEAR_MONTH = re.compile(r"^\d{4}-\d{2}$")
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december"]  # fmt: skip
_MONTH_LOOKUP = {**{m: m for m in _MONTHS}, **{m[:3]: m for m in _MONTHS}, "sept": "september"}
_MONTH_YEAR = re.compile(r"^([a-z]+)\.?[\s\-/,]+(\d{4})$")


@dataclass
class Comparison:
    match: bool
    reason: str
    column_map: dict[int, int] | None = None  # reference column index -> agent column index
    extra_columns: int = 0


def normalise(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float, Decimal)):
        f = float(v)
        return f if not math.isnan(f) else None
    if isinstance(v, datetime):
        if v.hour == v.minute == v.second == v.microsecond == 0:
            return v.date().isoformat()
        return v.isoformat()
    if isinstance(v, date):
        return v.isoformat()
    s = str(v).strip()
    if _YEAR_MONTH.match(s):
        return f"{s}-01"
    if len(s) >= 10 and re.match(r"^\d{4}-\d{2}-\d{2}( 00:00:00)?$", s):
        return s[:10]
    low = s.casefold()
    if low.rstrip(".") in _MONTH_LOOKUP:
        return _MONTH_LOOKUP[low.rstrip(".")]
    m = _MONTH_YEAR.match(low)
    if m and m.group(1) in _MONTH_LOOKUP:
        return f"{m.group(2)}-{_MONTHS.index(_MONTH_LOOKUP[m.group(1)]) + 1:02d}-01"
    return low


def values_equal(ref: Any, got: Any) -> bool:
    """Is the agent's value `got` the same answer as the reference value `ref`?"""
    if isinstance(ref, bool) or isinstance(got, bool):
        return type(ref) is type(got) and ref == got
    if isinstance(ref, float) and isinstance(got, float):
        if math.isclose(ref, got, rel_tol=REL_TOL, abs_tol=1e-12):
            return True
        # accept the reference rounded to k dp (half-up or half-even), if that's a small relative change
        if ref == 0 or abs(got - ref) / abs(ref) > ROUNDING_REL_TOL:
            return False
        scale = max(1.0, abs(got))
        for k in range(7):
            if abs(got - round(got, k)) <= 1e-9 * scale and abs(got - ref) <= 0.5 * 10**-k + 1e-9 * scale:
                return True
        return False
    return ref == got


def _sort_key(v: Any) -> tuple:
    # Total order across types; floats rounded so near-equal values sort together.
    if v is None:
        return (0, "")
    if isinstance(v, bool):
        return (1, int(v))
    if isinstance(v, float):
        return (2, round(v, 2))
    return (3, str(v))


def _column(rows: list[tuple], j: int) -> list[Any]:
    return [r[j] for r in rows]


def _row_equal(r: tuple, g: tuple) -> bool:
    return all(values_equal(a, b) for a, b in zip(r, g, strict=True))


def _greedy_multiset(ref: list[tuple], got: list[tuple]) -> bool:
    """Order-insensitive tolerant match: each reference row claims one unused equal agent row."""
    used = [False] * len(got)
    for r in ref:
        for k, g in enumerate(got):
            if not used[k] and _row_equal(r, g):
                used[k] = True
                break
        else:
            return False
    return True


def _rows_match(ref: list[tuple], got: list[tuple], order_matters: bool) -> bool:
    if order_matters:
        return all(_row_equal(r, g) for r, g in zip(ref, got, strict=True))
    key = lambda r: tuple(_sort_key(v) for v in r)  # noqa: E731
    if all(_row_equal(r, g) for r, g in zip(sorted(ref, key=key), sorted(got, key=key), strict=True)):
        return True
    # Sorting can misalign values that straddle a rounding boundary; fall back to tolerant matching.
    return len(ref) <= GREEDY_ROW_LIMIT and _greedy_multiset(ref, got)


def _columns_compatible(ref: list[Any], got: list[Any], order_matters: bool) -> bool:
    return _rows_match([(v,) for v in ref], [(v,) for v in got], order_matters)


def compare_results(
    ref_rows: list[tuple],
    got_rows: list[tuple],
    order_matters: bool = False,
) -> Comparison:
    ref = [tuple(normalise(v) for v in r) for r in ref_rows]
    got = [tuple(normalise(v) for v in r) for r in got_rows]

    if len(ref) != len(got):
        return Comparison(False, f"row count differs: expected {len(ref)}, got {len(got)}")
    if not ref:
        return Comparison(True, "both empty")

    n_ref, n_got = len(ref[0]), len(got[0])
    if n_got < n_ref:
        return Comparison(False, f"too few columns: expected at least {n_ref}, got {n_got}")
    if len(ref) <= SMALL_RESULT_ROWS and n_got > n_ref + MAX_EXTRA_COLUMNS:
        return Comparison(
            False, f"too many columns: expected {n_ref} (+{MAX_EXTRA_COLUMNS} extra), got {n_got}"
        )

    # Candidate agent columns for each reference column, by value content alone.
    candidates = [
        [k for k in range(n_got) if _columns_compatible(_column(ref, j), _column(got, k), order_matters)]
        for j in range(n_ref)
    ]
    for j, c in enumerate(candidates):
        if not c:
            return Comparison(False, f"no agent column matches reference column {j + 1}")

    # Find an injective assignment whose projected rows match row-for-row.
    for n, assignment in enumerate(itertools.product(*candidates)):
        if n >= MAX_COLUMN_PERMUTATIONS:
            return Comparison(False, "too many column combinations to check")
        if len(set(assignment)) != n_ref:
            continue
        projected = [tuple(row[k] for k in assignment) for row in got]
        if _rows_match(ref, projected, order_matters):
            return Comparison(True, "match", dict(enumerate(assignment)), n_got - n_ref)
    return Comparison(False, "columns match individually but rows do not line up")
