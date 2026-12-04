import duckdb

import data_agent


def test_package_imports():
    assert data_agent.__version__


def test_duckdb_available():
    assert duckdb.execute("select 1 as x").fetchone() == (1,)
