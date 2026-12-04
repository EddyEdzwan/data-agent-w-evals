from __future__ import annotations

import pytest

from data_agent.warehouse import DuckDBWarehouse, QueryError, QueryTimeout


def test_lists_tables(warehouse):
    assert {"trades", "prices", "positions"} <= warehouse.table_names()


def test_run_returns_columns_and_rows(warehouse):
    r = warehouse.run("SELECT commodity_code, unit FROM commodities ORDER BY 1")
    assert r.columns == ["commodity_code", "unit"]
    assert len(r.rows) == 10 and not r.truncated


def test_row_limit_truncates(warehouse_path):
    wh = DuckDBWarehouse(warehouse_path, max_rows=5)
    r = wh.run("SELECT * FROM trades")
    assert len(r.rows) == 5 and r.truncated
    wh.close()


def test_connection_is_read_only(warehouse):
    with pytest.raises(QueryError):
        warehouse.run("DELETE FROM trades")
    assert warehouse.run("SELECT COUNT(*) FROM trades").rows[0][0] > 0


def test_external_access_disabled(warehouse, tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("a\n1\n")
    with pytest.raises(QueryError):
        warehouse.run(f"SELECT * FROM read_csv('{f}')")


def test_configuration_locked(warehouse):
    with pytest.raises(QueryError):
        warehouse.run("SET enable_external_access = true")


def test_database_errors_are_readable(warehouse):
    with pytest.raises(QueryError, match="no_such_column"):
        warehouse.run("SELECT no_such_column FROM trades")


def test_timeout(warehouse_path):
    wh = DuckDBWarehouse(warehouse_path, timeout_s=0.2)
    with pytest.raises(QueryTimeout):
        wh.run("SELECT COUNT(*) FROM range(100000000) a, range(1000) b")
    # connection is still usable after an interrupt
    assert wh.run("SELECT 1").rows == [(1,)]
    wh.close()


def test_missing_warehouse_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="data_agent.data.generate"):
        DuckDBWarehouse(tmp_path / "nope.duckdb")


def test_markdown_and_records(warehouse):
    r = warehouse.run("SELECT price_date, settle_price_usd FROM prices ORDER BY 1 LIMIT 3")
    md = r.to_markdown()
    assert md.startswith("| price_date | settle_price_usd |")
    recs = r.to_records()
    assert isinstance(recs[0]["price_date"], str)  # dates serialised to ISO strings


def test_huge_cells_are_capped_in_markdown(warehouse):
    r = warehouse.run("SELECT repeat('x', 5000) AS big")
    assert len(r.to_markdown()) < 400 and "more chars" in r.to_markdown()


def test_memory_limit_is_enforced(warehouse_path, tmp_path):
    # separate copy: DuckDB shares one instance (and its config) per open database file
    import shutil

    copy = tmp_path / "copy.duckdb"
    shutil.copy(warehouse_path, copy)
    wh = DuckDBWarehouse(copy, memory_limit="64MB")
    with pytest.raises(QueryError):
        wh.run("SELECT LIST(repeat('x', 1000)) FROM range(1000000)")
    wh.close()


def test_concurrent_queries_use_separate_cursors(warehouse):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as pool:
        counts = list(pool.map(lambda _: warehouse.run("SELECT COUNT(*) FROM trades").rows[0][0], range(8)))
    assert len(set(counts)) == 1
