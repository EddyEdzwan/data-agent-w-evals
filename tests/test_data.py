"""Tests for the synthetic dataset: determinism, integrity, documented quirks, dictionary."""

from __future__ import annotations

import hashlib

import duckdb
import pytest

from data_agent.data import generate as gen
from data_agent.data.dictionary import all_objects, render_for_prompt


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    path = tmp_path_factory.mktemp("wh") / "desk.duckdb"
    gen.generate(seed=gen.DEFAULT_SEED, out=path)
    c = duckdb.connect(str(path), read_only=True)
    yield c
    c.close()


def one(con, sql):
    return con.execute(sql).fetchone()[0]


def _digest(tables: gen.Tables) -> str:
    h = hashlib.sha256()
    for name in sorted(tables.rows):
        for row in tables.rows[name]:
            h.update(repr(row).encode())
    return h.hexdigest()


# ---- determinism ---------------------------------------------------------------------


def test_same_seed_same_data():
    assert _digest(gen.build_tables(1)) == _digest(gen.build_tables(1))


def test_different_seed_different_data():
    assert _digest(gen.build_tables(1)) != _digest(gen.build_tables(2))


# ---- shape and integrity ------------------------------------------------------------


def test_all_tables_populated(con):
    for table in gen.SCHEMAS:
        assert one(con, f"SELECT COUNT(*) FROM {table}") > 0, table


def test_trade_primary_key(con):
    assert (
        one(
            con,
            """
        SELECT COUNT(*) FROM (
            SELECT trade_id, trade_version FROM trades GROUP BY ALL HAVING COUNT(*) > 1
        )
    """,
        )
        == 0
    )


def test_trade_foreign_keys(con):
    assert (
        one(
            con,
            """
        SELECT COUNT(*) FROM trades t
        LEFT JOIN traders tr ON t.trader_id = tr.trader_id
        LEFT JOIN counterparties cp ON t.counterparty_id = cp.counterparty_id
        LEFT JOIN books b ON t.book = b.book
        LEFT JOIN commodities c ON UPPER(t.commodity_code) = c.commodity_code
        WHERE tr.trader_id IS NULL OR cp.counterparty_id IS NULL
           OR b.book IS NULL OR c.commodity_code IS NULL
    """,
        )
        == 0
    )


def test_traders_only_trade_while_employed(con):
    assert (
        one(
            con,
            """
        SELECT COUNT(*) FROM trades t JOIN traders tr USING (trader_id)
        WHERE t.trade_date < tr.start_date OR t.trade_date > tr.end_date
    """,
        )
        == 0
    )


def test_traders_trade_in_their_own_book(con):
    assert (
        one(con, "SELECT COUNT(*) FROM trades t JOIN traders tr USING (trader_id) WHERE t.book <> tr.book")
        == 0
    )


def test_shipments_only_for_physical_books(con):
    assert (
        one(
            con,
            """
        SELECT COUNT(*) FROM shipments s JOIN trades t USING (trade_id)
        WHERE t.book = 'CRUDE-SPEC'
    """,
        )
        == 0
    )


def test_shipment_status_consistent(con):
    assert one(con, "SELECT COUNT(*) FROM shipments WHERE status = 'SCHEDULED' AND bl_date IS NOT NULL") == 0
    assert one(con, "SELECT COUNT(*) FROM shipments WHERE status <> 'SCHEDULED' AND bl_date IS NULL") == 0


def test_prices_positive_and_plausible(con):
    assert one(con, "SELECT MIN(settle_price_usd) FROM prices") > 0
    # random walk should not drift absurdly far from the starting price
    assert (
        one(
            con,
            """
        SELECT MAX(p.settle_price_usd / s.first_price) FROM prices p
        JOIN (SELECT commodity_code, ARG_MIN(settle_price_usd, price_date) AS first_price
              FROM prices GROUP BY 1) s USING (commodity_code)
    """,
        )
        < 3
    )


def test_usd_rate_is_one(con):
    assert one(con, "SELECT COUNT(*) FROM fx_rates WHERE currency = 'USD' AND usd_per_unit <> 1") == 0


def test_no_trades_after_as_of(con):
    assert one(con, "SELECT MAX(trade_date) FROM trades") <= gen.AS_OF_DATE


# ---- documented quirks are actually present ------------------------------------------


def test_quirk_amended_trades(con):
    assert one(con, "SELECT COUNT(*) FROM trades WHERE trade_version > 1") > 50


def test_quirk_cancelled_via_amendment(con):
    assert (
        one(
            con,
            """
        SELECT COUNT(*) FROM trades a JOIN trades b USING (trade_id)
        WHERE a.trade_version = 1 AND a.status = 'CONFIRMED'
          AND b.trade_version > 1 AND b.status = 'CANCELLED'
    """,
        )
        > 0
    )


def test_quirk_lowercase_codes(con):
    assert one(con, "SELECT COUNT(*) FROM trades WHERE commodity_code <> UPPER(commodity_code)") > 0


def test_quirk_late_bookings(con):
    assert (
        one(con, "SELECT COUNT(*) FROM trades WHERE trade_version = 1 AND booked_at::DATE >= trade_date + 2")
        > 0
    )


def test_quirk_non_usd(con):
    assert one(con, "SELECT COUNT(DISTINCT currency) FROM trades") >= 4


def test_quirk_price_gaps(con):
    # fewer price rows than commodities x business days
    days = len(gen.business_days(gen.START_DATE, gen.AS_OF_DATE))
    assert one(con, "SELECT COUNT(*) FROM prices") < days * one(con, "SELECT COUNT(*) FROM commodities")


def test_quirk_country_formats(con):
    assert one(con, "SELECT COUNT(*) FROM counterparties WHERE LENGTH(country) = 2") > 0
    assert one(con, "SELECT COUNT(*) FROM counterparties WHERE LENGTH(country) > 2") > 0


def test_quirk_duplicate_counterparties(con):
    assert one(con, "SELECT COUNT(*) FROM counterparties WHERE parent_counterparty_id IS NOT NULL") > 0


def test_quirk_null_incoterms(con):
    assert one(con, "SELECT COUNT(*) FROM trades WHERE incoterm IS NULL") > 0


# ---- positions view ---------------------------------------------------------------------


def test_positions_view_matches_manual_calc(con):
    manual = one(
        con,
        """
        WITH cur AS (
            SELECT * FROM trades
            QUALIFY trade_version = MAX(trade_version) OVER (PARTITION BY trade_id)
        )
        SELECT SUM(CASE WHEN side = 'BUY' THEN quantity ELSE -quantity END)
        FROM cur WHERE status <> 'CANCELLED' AND UPPER(commodity_code) = 'BRENT'
    """,
    )
    view = one(con, "SELECT SUM(net_quantity) FROM positions WHERE commodity_code = 'BRENT'")
    assert manual == pytest.approx(view)


# ---- data dictionary -------------------------------------------------------------------


def test_dictionary_covers_every_table_and_column(con):
    objects = all_objects()
    db_objects = {
        r[0]
        for r in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        ).fetchall()
    }
    assert db_objects == set(objects), "dictionary and warehouse objects differ"
    for name, spec in objects.items():
        db_cols = [
            r[0]
            for r in con.execute(
                "SELECT column_name FROM information_schema.columns "
                f"WHERE table_name = '{name}' ORDER BY ordinal_position"
            ).fetchall()
        ]
        assert db_cols == list(spec["columns"]), f"columns differ for {name}"


def test_render_for_prompt():
    full = render_for_prompt()
    assert "TABLE trades" in full and "VIEW positions" in full and "Glossary" in full
    subset = render_for_prompt(["prices"])
    assert "TABLE prices" in subset and "TABLE trades" not in subset
