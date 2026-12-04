"""SQL guardrails: the agent may only run a single read-only query over known tables.

This is the first of two layers of defence. The second is the warehouse connection itself,
which is opened read-only with external file/network access disabled (see warehouse.py).
Either layer alone should stop a destructive or exfiltrating query; both together mean a
prompt-injected or hallucinated query cannot change data or read outside the warehouse.
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp

# Table functions that read files, URLs or other databases. Blocked even though the
# connection also disables external access.
BLOCKED_FUNCTIONS = {
    "read_csv", "read_csv_auto", "read_parquet", "read_json", "read_json_auto", "read_text",
    "read_blob", "parquet_scan", "csv_scan", "json_scan", "glob", "sniff_csv", "query_table",
    "sqlite_scan", "postgres_scan", "mysql_scan", "iceberg_scan", "delta_scan", "read_xlsx",
    "getenv", "query", "current_setting",
    # String/list builders that can create huge values from a tiny query. DuckDB's memory_limit
    # does not bound result values once they are handed to Python, so block them outright.
    "repeat", "pad", "lpad", "rpad", "list_resize", "array_resize",
}  # fmt: skip

# Statement types that are never allowed, checked anywhere in the tree (e.g. inside a CTE).
BLOCKED_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter,
    exp.TruncateTable, exp.Command, exp.Copy, exp.Attach, exp.Detach, exp.Set, exp.Pragma,
    exp.Use, exp.Transaction, exp.Commit, exp.Rollback, exp.Grant, exp.Into,
)  # fmt: skip


class GuardrailError(ValueError):
    """Raised when a query is not allowed. The message is safe to show the LLM for repair."""


@dataclass(frozen=True)
class ValidatedQuery:
    sql: str  # normalised SQL that will actually run
    tables: frozenset[str]


def validate_sql(sql: str, allowed_tables: set[str], dialect: str = "duckdb") -> ValidatedQuery:
    """Validate that `sql` is one read-only SELECT over `allowed_tables`.

    Returns the normalised SQL. Raises GuardrailError with a short, LLM-readable reason.
    """
    if not sql or not sql.strip():
        raise GuardrailError("Empty query.")
    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except sqlglot.errors.ParseError as e:
        raise GuardrailError(f"Could not parse SQL: {str(e).splitlines()[0]}") from e

    if len(statements) != 1:
        raise GuardrailError("Exactly one SQL statement is allowed.")
    tree = statements[0]

    if not isinstance(tree, exp.Query):
        raise GuardrailError(f"Only SELECT queries are allowed, got {tree.key.upper()}.")

    for node in tree.walk():
        if isinstance(node, BLOCKED_NODES):
            raise GuardrailError(f"{node.key.upper()} is not allowed; only read-only SELECT queries.")
        if isinstance(node, exp.Func):
            name = (node.sql_name() if not isinstance(node, exp.Anonymous) else node.name).lower()
            if name in BLOCKED_FUNCTIONS:
                raise GuardrailError(f"Function {name}() is not allowed.")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    allowed = {t.lower() for t in allowed_tables}
    referenced: set[str] = set()
    for table in tree.find_all(exp.Table):
        if isinstance(table.this, exp.Func):  # table function, e.g. FROM range(10)
            fname = table.this.name.lower() if isinstance(table.this, exp.Anonymous) else ""
            if fname in BLOCKED_FUNCTIONS or not fname:
                raise GuardrailError("Table functions are not allowed in FROM.")
            raise GuardrailError(f"Table function {fname}() is not allowed in FROM.")
        name = table.name.lower()
        if not name:
            raise GuardrailError("Could not resolve a table name in the query.")
        if table.args.get("db") or table.args.get("catalog"):
            qualified = ".".join(p for p in (table.catalog, table.db) if p).lower()
            if qualified not in ("main", "memory.main", ""):
                raise GuardrailError(f"Schema-qualified table {qualified}.{name} is not allowed.")
        if name in cte_names:
            continue
        if name not in allowed:
            raise GuardrailError(f"Unknown table '{name}'. Available tables: {', '.join(sorted(allowed))}.")
        referenced.add(name)

    return ValidatedQuery(sql=tree.sql(dialect=dialect), tables=frozenset(referenced))
