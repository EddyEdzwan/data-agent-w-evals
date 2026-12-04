from __future__ import annotations

import pytest

from data_agent.data import generate as gen
from data_agent.warehouse import DuckDBWarehouse


@pytest.fixture(scope="session")
def warehouse_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("wh") / "desk.duckdb"
    gen.generate(seed=gen.DEFAULT_SEED, out=path)
    return path


@pytest.fixture
def warehouse(warehouse_path):
    wh = DuckDBWarehouse(warehouse_path)
    yield wh
    wh.close()
