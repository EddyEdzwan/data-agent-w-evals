"""Warehouse access behind a small interface, so DuckDB can be swapped for Snowflake/Postgres."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol

import duckdb


class QueryError(RuntimeError):
    """The database rejected or failed the query. Message is safe to show the LLM for repair."""


class QueryTimeout(QueryError):
    pass


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool  # True if more rows existed than max_rows
    elapsed_s: float
    sql: str = ""

    def to_records(self, limit: int | None = None) -> list[dict[str, Any]]:
        rows = self.rows if limit is None else self.rows[:limit]
        return [{c: _jsonable(v) for c, v in zip(self.columns, r, strict=True)} for r in rows]

    def to_markdown(self, limit: int = 50) -> str:
        if not self.columns:
            return "(no columns)"
        head = "| " + " | ".join(self.columns) + " |"
        sep = "| " + " | ".join("---" for _ in self.columns) + " |"
        body = ["| " + " | ".join(_fmt(v) for v in r) + " |" for r in self.rows[:limit]] or [
            "| " + " | ".join("" for _ in self.columns) + " |"
        ]
        more = []
        if len(self.rows) > limit or self.truncated:
            more = [f"... showing {min(limit, len(self.rows))} of {len(self.rows)}"
                    f"{'+' if self.truncated else ''} rows"]  # fmt: skip
        return "\n".join([head, sep, *body, *more])


def _jsonable(v: Any) -> Any:
    if isinstance(v, (date, datetime)):
        return v.isoformat()
    if isinstance(v, Decimal):
        return float(v)
    return v


MAX_CELL_CHARS = 200


def _fmt(v: Any) -> str:
    """Format a cell for a markdown table: escaped, single-line and length-capped.

    Escaping matters for safety as well as looks: a value containing '|' or a newline could
    otherwise forge extra rows in the table the answer model reads.
    """
    if v is None:
        return "NULL"
    if isinstance(v, float):
        return f"{v:,.4f}".rstrip("0").rstrip(".") if abs(v) < 1e15 else f"{v:.6g}"
    text = str(_jsonable(v)).replace("\\", "\\\\").replace("|", "\\|")
    text = " ".join(text.split())  # collapse newlines and runs of whitespace
    if len(text) > MAX_CELL_CHARS:
        text = text[:MAX_CELL_CHARS] + f"… [{len(text) - MAX_CELL_CHARS} more chars]"
    return text


class Warehouse(Protocol):
    dialect: str

    def table_names(self) -> set[str]: ...

    def run(self, sql: str) -> QueryResult: ...

    def close(self) -> None: ...


@dataclass
class DuckDBWarehouse:
    """Read-only DuckDB warehouse with row, time and memory limits.

    The connection is opened read-only with external access (files, HTTP, extensions) disabled,
    a memory cap, and configuration locked so queries cannot change any of it. This is the
    second line of defence behind the SQL guardrails.

    One connection is opened up front; each query runs on its own cursor, so concurrent callers
    (e.g. a web server) do not block each other and a timeout interrupts only its own query.
    """

    path: Path
    max_rows: int = 1_000
    timeout_s: float = 15.0
    memory_limit: str = "1GB"
    threads: int = 4
    dialect: str = "duckdb"
    _con: duckdb.DuckDBPyConnection = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        if not self.path.exists():
            raise FileNotFoundError(
                f"Warehouse not found at {self.path}. Run: uv run python -m data_agent.data.generate"
            )
        self._con = duckdb.connect(
            str(self.path),
            read_only=True,
            config={
                "enable_external_access": False,
                "autoinstall_known_extensions": False,
                "autoload_known_extensions": False,
                "memory_limit": self.memory_limit,
                "threads": self.threads,
                "lock_configuration": True,  # queries cannot change any of the above
            },
        )

    def table_names(self) -> set[str]:
        rows = (
            self._con.cursor()
            .execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'")
            .fetchall()
        )
        return {r[0] for r in rows}

    def run(self, sql: str) -> QueryResult:
        cur = self._con.cursor()
        timer = threading.Timer(self.timeout_s, cur.interrupt)
        start = time.perf_counter()
        timer.start()
        try:
            cur.execute(sql)
            columns = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(self.max_rows + 1)
        except duckdb.InterruptException as e:
            raise QueryTimeout(f"Query exceeded the {self.timeout_s:.0f}s time limit.") from e
        except duckdb.Error as e:
            raise QueryError(str(e).strip().splitlines()[0][:500]) from e
        finally:
            timer.cancel()
            cur.close()
        elapsed = time.perf_counter() - start
        truncated = len(rows) > self.max_rows
        return QueryResult(columns, rows[: self.max_rows], truncated, elapsed, sql)

    def close(self) -> None:
        self._con.close()
