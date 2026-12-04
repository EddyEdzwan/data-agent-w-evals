"""Seeded generator for the synthetic commodity trading desk warehouse.

Usage:
    uv run python -m data_agent.data.generate            # writes data/generated/desk.duckdb
    uv run python -m data_agent.data.generate --seed 7 --out /tmp/desk.duckdb

The output is deterministic for a given seed. The data deliberately includes the kinds of
messiness found in real customer warehouses (see QUIRKS below and data_dictionary.yaml),
because an agent that only works on clean data is not ready for a customer.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import tempfile
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from pathlib import Path

import duckdb

from data_agent.data import reference as ref

DEFAULT_SEED = 42
START_DATE = date(2025, 1, 2)
AS_OF_DATE = date(2026, 11, 30)
DEFAULT_OUT = Path("data/generated/desk.duckdb")

# Known data quirks, documented for the agent in data_dictionary.yaml and asserted in tests.
QUIRKS = {
    "amended_trades": "Some trades have several versions; only the highest trade_version is current.",
    "cancelled_trades": "status = 'CANCELLED' trades must be excluded from volumes and P&L.",
    "lowercase_codes": "A small share of trades.commodity_code values are lower case.",
    "late_bookings": "Some trades were booked days after trade_date (booked_at > trade_date).",
    "non_usd_trades": "Some trades are priced in non-USD currencies; convert with fx_rates.",
    "price_gaps": "Benchmark prices are missing on weekends, holidays and a few random days.",
    "country_formats": "counterparties.country mixes full names and ISO-2 codes.",
    "duplicate_counterparties": "A few counterparties exist twice; parent_counterparty_id links them.",
    "null_incoterms": "Some trades have a NULL incoterm.",
}

HOLIDAYS = {(1, 1), (12, 25), (12, 26)}


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def business_days(start: date, end: date) -> list[date]:
    days, d = [], start
    while d <= end:
        if d.weekday() < 5 and (d.month, d.day) not in HOLIDAYS:
            days.append(d)
        d += timedelta(days=1)
    return days


def month_start(d: date, add_months: int = 0) -> date:
    m = d.month - 1 + add_months
    return date(d.year + m // 12, m % 12 + 1, 1)


@dataclass
class Tables:
    rows: dict[str, list[tuple]] = field(default_factory=dict)

    def add(self, table: str, row: tuple) -> None:
        self.rows.setdefault(table, []).append(row)


# Column definitions: (name, duckdb type). Order matters; rows are tuples in this order.
SCHEMAS: dict[str, list[tuple[str, str]]] = {
    "commodities": [
        ("commodity_code", "VARCHAR"),
        ("commodity_name", "VARCHAR"),
        ("commodity_group", "VARCHAR"),
        ("unit", "VARCHAR"),
    ],
    "books": [("book", "VARCHAR"), ("desk", "VARCHAR"), ("strategy", "VARCHAR")],
    "traders": [
        ("trader_id", "VARCHAR"),
        ("trader_name", "VARCHAR"),
        ("book", "VARCHAR"),
        ("start_date", "DATE"),
        ("end_date", "DATE"),
    ],
    "counterparties": [
        ("counterparty_id", "VARCHAR"),
        ("counterparty_name", "VARCHAR"),
        ("country", "VARCHAR"),
        ("region", "VARCHAR"),
        ("counterparty_type", "VARCHAR"),
        ("credit_rating", "VARCHAR"),
        ("credit_limit_usd", "DOUBLE"),
        ("parent_counterparty_id", "VARCHAR"),
        ("is_active", "BOOLEAN"),
    ],
    "prices": [
        ("price_date", "DATE"),
        ("commodity_code", "VARCHAR"),
        ("settle_price_usd", "DOUBLE"),
    ],
    "fx_rates": [("rate_date", "DATE"), ("currency", "VARCHAR"), ("usd_per_unit", "DOUBLE")],
    "freight_rates": [
        ("rate_date", "DATE"),
        ("route", "VARCHAR"),
        ("route_description", "VARCHAR"),
        ("usd_per_tonne", "DOUBLE"),
    ],
    "trades": [
        ("trade_id", "VARCHAR"),
        ("trade_version", "INTEGER"),
        ("trade_date", "DATE"),
        ("booked_at", "TIMESTAMP"),
        ("trader_id", "VARCHAR"),
        ("book", "VARCHAR"),
        ("counterparty_id", "VARCHAR"),
        ("commodity_code", "VARCHAR"),
        ("side", "VARCHAR"),
        ("quantity", "DOUBLE"),
        ("unit", "VARCHAR"),
        ("price", "DOUBLE"),
        ("currency", "VARCHAR"),
        ("delivery_month", "DATE"),
        ("incoterm", "VARCHAR"),
        ("status", "VARCHAR"),
    ],
    "shipments": [
        ("shipment_id", "VARCHAR"),
        ("trade_id", "VARCHAR"),
        ("vessel_name", "VARCHAR"),
        ("load_port", "VARCHAR"),
        ("discharge_port", "VARCHAR"),
        ("laycan_start", "DATE"),
        ("laycan_end", "DATE"),
        ("bl_date", "DATE"),
        ("quantity_loaded", "DOUBLE"),
        ("status", "VARCHAR"),
        ("demurrage_usd", "DOUBLE"),
    ],
}

VIEWS = {
    "positions": """
        -- Net open position per book / commodity / delivery month, using only the
        -- current version of each non-cancelled trade. Positive = long, negative = short.
        WITH current_trades AS (
            SELECT *
            FROM trades
            QUALIFY trade_version = MAX(trade_version) OVER (PARTITION BY trade_id)
        )
        SELECT
            book,
            UPPER(commodity_code) AS commodity_code,
            delivery_month,
            SUM(CASE WHEN side = 'BUY' THEN quantity ELSE -quantity END) AS net_quantity,
            ANY_VALUE(unit) AS unit,
            COUNT(*) AS trade_count
        FROM current_trades
        WHERE status <> 'CANCELLED'
        GROUP BY ALL
    """,
}


# --------------------------------------------------------------------------------------
# generators
# --------------------------------------------------------------------------------------


def gen_reference(t: Tables) -> None:
    for c in ref.COMMODITIES:
        t.add("commodities", (c.code, c.name, c.group, c.unit))
    for book, desk, strategy in ref.BOOKS:
        t.add("books", (book, desk, strategy))


def gen_traders(rng: random.Random, t: Tables) -> dict[str, list[tuple[str, date, date | None]]]:
    by_book: dict[str, list[tuple[str, date, date | None]]] = {}
    names = [f"{f} {ln}" for f in ref.TRADER_FIRST for ln in ref.TRADER_LAST]
    rng.shuffle(names)
    n = 0
    for book, _, _ in ref.BOOKS:
        for _ in range(rng.randint(2, 4)):
            n += 1
            tid = f"TR{n:03d}"
            start = START_DATE - timedelta(days=rng.randint(100, 2000))
            end = None
            if rng.random() < 0.15:  # some traders left during the period
                end = START_DATE + timedelta(days=rng.randint(120, 560))
            t.add("traders", (tid, names[n], book, start, end))
            by_book.setdefault(book, []).append((tid, start, end))
    return by_book


def gen_counterparties(rng: random.Random, t: Tables, n: int = 60) -> list[tuple[str, float]]:
    """Returns list of (counterparty_id, selection_weight) for active counterparties."""
    combos = [(p, s) for p in ref.CP_PREFIX for s in ref.CP_SUFFIX]
    rng.shuffle(combos)
    out: list[tuple[str, float]] = []
    created: list[tuple[str, str, tuple[str, str, str]]] = []
    for i in range(n):
        cid = f"CP{i + 1:04d}"
        prefix, suffix = combos[i]
        name = f"{prefix} {suffix}"
        country = rng.choices(ref.COUNTRIES, weights=[5, 4, 4, 3, 2, 2, 3, 1, 3, 2, 3, 2, 2, 2, 1, 1])[0]
        country_label = country[1] if rng.random() < 0.2 else country[0]  # quirk: mixed formats
        rating = rng.choice(ref.CREDIT_RATINGS)
        limit = round(rng.choice([5, 10, 15, 25, 40, 60, 100]) * 1_000_000.0, 2)
        active = rng.random() > 0.08
        t.add(
            "counterparties",
            (cid, name, country_label, country[2], rng.choice(ref.CP_TYPES), rating, limit, None, active),
        )
        created.append((cid, name, country))
        if active:
            out.append((cid, rng.paretovariate(1.3)))  # a few large counterparties dominate

    # quirk: duplicate master data records for a few counterparties
    for j, (cid, name, country) in enumerate(created[:4]):
        dup_id = f"CP{n + j + 1:04d}"
        dup_name = name.upper().replace(" PTE LTD", " PTE. LTD.").replace(" LTD", " LIMITED")
        t.add(
            "counterparties",
            (dup_id, dup_name, country[1], country[2], "Trader", "NR", 5_000_000.0, cid, True),
        )
        out.append((dup_id, 0.3))
    return out


def gen_prices(rng: random.Random, t: Tables, days: list[date]) -> dict[tuple[str, date], float]:
    prices: dict[tuple[str, date], float] = {}
    for c in ref.COMMODITIES:
        p = c.base_price_usd
        log_mean = math.log(c.base_price_usd)
        for d in days:
            shock = rng.gauss(0, c.daily_vol)
            reversion = 0.01 * (log_mean - math.log(p))
            p = p * math.exp(shock + reversion)
            prices[(c.code, d)] = p
            if rng.random() < 0.012:  # quirk: random missing days
                continue
            t.add("prices", (d, c.code, round(p, 2)))
    return prices


def gen_fx(rng: random.Random, t: Tables, days: list[date]) -> dict[tuple[str, date], float]:
    fx: dict[tuple[str, date], float] = {}
    for ccy, start, vol in ref.CURRENCIES:
        v = start
        for d in days:
            if vol:
                v = v * math.exp(rng.gauss(0, vol) + 0.02 * (math.log(start) - math.log(v)))
            fx[(ccy, d)] = v
            t.add("fx_rates", (d, ccy, round(v, 6)))
    return fx


def gen_freight(rng: random.Random, t: Tables, days: list[date]) -> None:
    fridays = [d for d in days if d.weekday() == 4]
    for route, desc, base in ref.FREIGHT_ROUTES:
        v = base
        for d in fridays:
            v = v * math.exp(rng.gauss(0, 0.06) + 0.05 * (math.log(base) - math.log(v)))
            t.add("freight_rates", (d, route, desc, round(v, 2)))


def trade_currency(rng: random.Random, commodity: str) -> str:
    if commodity == "CPO" and rng.random() < 0.35:
        return "MYR"
    if commodity in ("CU", "AL") and rng.random() < 0.15:
        return rng.choice(["EUR", "SGD"])
    if commodity == "NEWC" and rng.random() < 0.10:
        return "AUD"
    if commodity == "JKM" and rng.random() < 0.08:
        return "JPY"
    return "USD"


def gen_trades(
    rng: random.Random,
    t: Tables,
    days: list[date],
    traders: dict[str, list[tuple[str, date, date | None]]],
    counterparties: list[tuple[str, float]],
    prices: dict[tuple[str, date], float],
    fx: dict[tuple[str, date], float],
) -> list[tuple]:
    """Generates trades and returns the current version of each trade (for shipments)."""
    commodities = {c.code: c for c in ref.COMMODITIES}
    book_weights = {
        "CRUDE-PHYS": 3,
        "CRUDE-SPEC": 4,
        "PRODUCTS": 3,
        "GAS-LNG": 1.5,
        "COAL-ASIA": 2,
        "FERROUS": 1.5,
        "AGRI-OILS": 2.5,
        "AGRI-GRAINS": 1.5,
        "BASE-METALS": 2,
    }
    books = list(book_weights)
    cp_ids = [c for c, _ in counterparties]
    cp_w = [w for _, w in counterparties]
    current: list[tuple] = []
    n = 0
    for d in days:
        for _ in range(rng.choices([4, 6, 8, 10, 12], weights=[1, 3, 4, 3, 1])[0]):
            book = rng.choices(books, weights=[book_weights[b] for b in books])[0]
            eligible = [tr for tr in traders[book] if tr[1] <= d and (tr[2] is None or tr[2] >= d)]
            if not eligible:
                continue
            n += 1
            trader_id = rng.choice(eligible)[0]
            code = rng.choice(ref.BOOK_COMMODITIES[book])
            c = commodities[code]
            side = rng.choice(["BUY", "SELL"])
            lo, hi = c.typical_lot
            step = 10 ** max(0, len(str(lo)) - 2)
            qty = float(round(rng.uniform(lo, hi) / step) * step)
            ccy = trade_currency(rng, code)
            px_usd = prices[(code, d)] * (1 + rng.gauss(0, 0.012))
            px = round(px_usd / fx[(ccy, d)], 4 if ccy == "USD" else 2)
            delivery = month_start(d, rng.randint(1, 4))
            incoterm = None if rng.random() < 0.04 else rng.choice(ref.INCOTERMS)

            days_ago = (AS_OF_DATE - d).days
            r = rng.random()
            if days_ago <= 7 and r < 0.35:
                status = "PENDING"
            elif r < 0.05:
                status = "CANCELLED"
            else:
                status = "CONFIRMED"

            booked = datetime.combine(d, time(rng.randint(1, 10), rng.randint(0, 59)))
            if rng.random() < 0.03:  # quirk: late bookings
                booked += timedelta(days=rng.randint(2, 10))

            code_out = code.lower() if rng.random() < 0.01 else code  # quirk: lower case codes
            trade_id = f"T{n:06d}"
            row = [
                trade_id,
                1,
                d,
                booked,
                trader_id,
                book,
                rng.choices(cp_ids, weights=cp_w)[0],
                code_out,
                side,
                qty,
                c.unit,
                px,
                ccy,
                delivery,
                incoterm,
                status,
            ]
            t.add("trades", tuple(row))

            if rng.random() < 0.07 and status != "PENDING":  # quirk: amendments
                versions = rng.choice([2, 2, 2, 3])
                for v in range(2, versions + 1):
                    row = row.copy()
                    row[1] = v
                    row[3] = row[3] + timedelta(hours=rng.randint(2, 72))
                    row[9] = float(round(row[9] * rng.uniform(0.85, 1.15) / step) * step)
                    row[11] = round(row[11] * (1 + rng.gauss(0, 0.004)), 4 if ccy == "USD" else 2)
                    if v == versions and status == "CONFIRMED" and rng.random() < 0.15:
                        row[15] = "CANCELLED"  # cancelled via amendment
                    t.add("trades", tuple(row))
            current.append(tuple(row))
    return current


PHYSICAL_BOOKS = {
    "CRUDE-PHYS",
    "PRODUCTS",
    "GAS-LNG",
    "COAL-ASIA",
    "FERROUS",
    "AGRI-OILS",
    "AGRI-GRAINS",
    "BASE-METALS",
}


def gen_shipments(rng: random.Random, t: Tables, current_trades: list[tuple]) -> None:
    n = 0
    for tr in current_trades:
        trade_id, book, code, qty, delivery, status = tr[0], tr[5], tr[7].upper(), tr[9], tr[13], tr[15]
        if book not in PHYSICAL_BOOKS or status != "CONFIRMED":
            continue
        n += 1
        ports = ref.PORTS[code]
        load, discharge = rng.sample(ports, 2)
        laycan_start = delivery + timedelta(days=rng.randint(0, 24))
        laycan_end = laycan_start + timedelta(days=rng.choice([3, 5, 7, 10]))
        if laycan_end < AS_OF_DATE - timedelta(days=20):
            ship_status = "DELIVERED"
        elif laycan_start <= AS_OF_DATE:
            ship_status = "IN_TRANSIT"
        else:
            ship_status = "SCHEDULED"
        bl_date = None
        loaded = None
        if ship_status != "SCHEDULED":
            bl_date = laycan_start + timedelta(days=rng.randint(0, (laycan_end - laycan_start).days))
            loaded = round(qty * rng.uniform(0.95, 1.05), 1)  # +/-5% operational tolerance
        demurrage = None
        if ship_status == "DELIVERED" and rng.random() < 0.18:
            demurrage = round(rng.uniform(15_000, 420_000), 2)
        vessel = f"{rng.choice(ref.VESSEL_ADJ)} {rng.choice(ref.VESSEL_NOUN)}"
        t.add(
            "shipments",
            (
                f"S{n:06d}",
                trade_id,
                vessel,
                load,
                discharge,
                laycan_start,
                laycan_end,
                bl_date,
                loaded,
                ship_status,
                demurrage,
            ),
        )


# --------------------------------------------------------------------------------------
# writer
# --------------------------------------------------------------------------------------


def build_tables(seed: int = DEFAULT_SEED) -> Tables:
    rng = random.Random(seed)
    t = Tables()
    days = business_days(START_DATE, AS_OF_DATE)
    gen_reference(t)
    traders = gen_traders(rng, t)
    counterparties = gen_counterparties(rng, t)
    prices = gen_prices(rng, t, days)
    fx = gen_fx(rng, t, days)
    gen_freight(rng, t, days)
    current = gen_trades(rng, t, days, traders, counterparties, prices, fx)
    gen_shipments(rng, t, current)
    return t


def write_duckdb(t: Tables, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    con = duckdb.connect(str(out))
    with tempfile.TemporaryDirectory() as tmp:
        for table, cols in SCHEMAS.items():
            path = Path(tmp) / f"{table}.csv"
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                for row in t.rows.get(table, []):
                    w.writerow(["" if v is None else v for v in row])
            col_ddl = ", ".join(f"{name} {typ}" for name, typ in cols)
            col_map = "{" + ", ".join(f"'{name}': '{typ}'" for name, typ in cols) + "}"
            con.execute(f"CREATE TABLE {table} ({col_ddl})")
            con.execute(
                f"INSERT INTO {table} SELECT * FROM read_csv('{path}', header=false, "
                f"columns={col_map}, nullstr='')"
            )
    for name, sql in VIEWS.items():
        con.execute(f"CREATE VIEW {name} AS {sql}")
    con.close()
    return out


def generate(seed: int = DEFAULT_SEED, out: Path = DEFAULT_OUT) -> Path:
    return write_duckdb(build_tables(seed), out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    path = generate(args.seed, args.out)
    con = duckdb.connect(str(path), read_only=True)
    print(f"Wrote {path}")
    for table in [*SCHEMAS, *VIEWS]:
        (count,) = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        print(f"  {table:<16} {count:>8,} rows")
    con.close()


if __name__ == "__main__":
    main()
