from __future__ import annotations

import pytest

from data_agent.guardrails import GuardrailError, validate_sql

TABLES = {"trades", "prices", "commodities", "positions"}


@pytest.mark.parametrize(
    "sql, expected_tables",
    [
        ("SELECT * FROM trades", {"trades"}),
        ("select count(*) from TRADES", {"trades"}),
        ("SELECT * FROM main.trades", {"trades"}),
        ("WITH cur AS (SELECT * FROM trades) SELECT * FROM cur JOIN prices USING (commodity_code)",
         {"trades", "prices"}),
        ("SELECT * FROM trades QUALIFY trade_version = MAX(trade_version) OVER (PARTITION BY trade_id)",
         {"trades"}),
        ("SELECT * FROM trades WHERE commodity_code IN (SELECT commodity_code FROM commodities)",
         {"trades", "commodities"}),
        ("SELECT 1 AS x", set()),
        ("SELECT * FROM positions UNION ALL SELECT * FROM positions", {"positions"}),
        ("SELECT * FROM trades;", {"trades"}),
    ],
)  # fmt: skip
def test_allowed(sql, expected_tables):
    assert validate_sql(sql, TABLES).tables == expected_tables


@pytest.mark.parametrize(
    "sql, reason",
    [
        ("", "Empty"),
        ("   ", "Empty"),
        ("DELETE FROM trades", "Only SELECT"),
        ("UPDATE trades SET price = 0", "Only SELECT"),
        ("INSERT INTO trades SELECT * FROM trades", "Only SELECT"),
        ("DROP TABLE trades", "Only SELECT"),
        ("CREATE TABLE x AS SELECT 1", "Only SELECT"),
        ("ALTER TABLE trades ADD COLUMN x INT", "Only SELECT"),
        ("SELECT * INTO x FROM trades", "INTO"),
        ("SELECT 1; SELECT 2", "Exactly one"),
        ("SELECT 1; DROP TABLE trades", "Exactly one"),
        ("ATTACH 'other.db'", "Only SELECT"),
        ("COPY trades TO 'out.csv'", "Only SELECT"),
        ("PRAGMA version", "Only SELECT"),
        ("SET enable_external_access = true", "Only SELECT"),
        ("INSTALL httpfs", "Only SELECT"),
        ("SELECT * FROM read_csv('/etc/passwd')", "read_csv"),
        ("SELECT * FROM read_parquet('s3://bucket/x.parquet')", "read_parquet"),
        ("SELECT * FROM glob('*')", "glob"),
        ("SELECT getenv('HOME')", "getenv"),
        ("SELECT current_setting('threads')", "current_setting"),
        ("SELECT * FROM 'secrets.csv'", "Unknown table"),
        ("SELECT * FROM secrets", "Unknown table"),
        ("SELECT * FROM other_db.trades", "Schema-qualified"),
        ("SELECT * FROM range(10)", "Table function"),
        ("SELECT * FROM duckdb_settings()", "Table function"),
        ("SELECT * FROM shipments", "Unknown table"),  # exists but not allowed in this test
        ("SELEC * FROM trades", "Could not parse|Only SELECT"),  # typo: rejected either way
    ],
)  # fmt: skip
def test_blocked(sql, reason):
    with pytest.raises(GuardrailError, match=reason):
        validate_sql(sql, TABLES)


def test_error_lists_available_tables():
    with pytest.raises(GuardrailError) as e:
        validate_sql("SELECT * FROM trade", TABLES)
    assert "trades" in str(e.value)


@pytest.mark.parametrize("fn", ["repeat('x', 1000000000)", "lpad('x', 1000000000, 'y')", "rpad('x', 9, 'y')"])
def test_string_builders_blocked(fn):
    with pytest.raises(GuardrailError, match="not allowed"):
        validate_sql(f"SELECT {fn}", TABLES)
