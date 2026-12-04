"""Static reference data for the synthetic commodity trading desk.

Everything here is invented. Names are generic and do not refer to real firms.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Commodity:
    code: str
    name: str
    group: str
    unit: str
    base_price_usd: float  # starting benchmark price per unit
    daily_vol: float  # daily log-return volatility
    typical_lot: tuple[int, int]  # min/max trade quantity in units


COMMODITIES: list[Commodity] = [
    Commodity("BRENT", "Brent Crude Oil", "Energy", "bbl", 78.0, 0.018, (50_000, 600_000)),
    Commodity("WTI", "WTI Crude Oil", "Energy", "bbl", 74.0, 0.019, (50_000, 500_000)),
    Commodity("GASOIL", "Gasoil 10ppm", "Energy", "t", 720.0, 0.017, (5_000, 60_000)),
    Commodity("JKM", "LNG (JKM)", "Energy", "MMBtu", 12.5, 0.030, (500_000, 3_500_000)),
    Commodity("NEWC", "Thermal Coal (Newcastle)", "Energy", "t", 135.0, 0.022, (25_000, 160_000)),
    Commodity("CPO", "Crude Palm Oil", "Agriculture", "t", 920.0, 0.015, (2_000, 25_000)),
    Commodity("SOY", "Soybeans", "Agriculture", "t", 430.0, 0.013, (10_000, 70_000)),
    Commodity("CU", "Copper", "Metals", "t", 9_200.0, 0.014, (250, 5_000)),
    Commodity("AL", "Aluminium", "Metals", "t", 2_350.0, 0.013, (500, 10_000)),
    Commodity("FE", "Iron Ore 62% Fe", "Metals", "t", 108.0, 0.020, (50_000, 180_000)),
]

# Desk -> books (book code, strategy)
BOOKS: list[tuple[str, str, str]] = [
    ("CRUDE-PHYS", "Oil", "Physical crude cargoes"),
    ("CRUDE-SPEC", "Oil", "Crude spread and directional trading"),
    ("PRODUCTS", "Oil", "Refined products"),
    ("GAS-LNG", "Gas & Power", "LNG cargoes"),
    ("COAL-ASIA", "Dry Bulk", "Thermal coal into Asia"),
    ("FERROUS", "Dry Bulk", "Iron ore"),
    ("AGRI-OILS", "Agriculture", "Vegetable oils"),
    ("AGRI-GRAINS", "Agriculture", "Grains and oilseeds"),
    ("BASE-METALS", "Metals", "Copper and aluminium"),
]

# Which commodities each book trades
BOOK_COMMODITIES: dict[str, list[str]] = {
    "CRUDE-PHYS": ["BRENT", "WTI"],
    "CRUDE-SPEC": ["BRENT", "WTI"],
    "PRODUCTS": ["GASOIL"],
    "GAS-LNG": ["JKM"],
    "COAL-ASIA": ["NEWC"],
    "FERROUS": ["FE"],
    "AGRI-OILS": ["CPO"],
    "AGRI-GRAINS": ["SOY"],
    "BASE-METALS": ["CU", "AL"],
}

TRADER_FIRST = [
    "Aisha",
    "Ben",
    "Chen",
    "Dara",
    "Elena",
    "Farid",
    "Grace",
    "Hiro",
    "Indra",
    "Jun",
    "Kavya",
    "Liam",
    "Mei",
    "Nadia",
    "Omar",
    "Priya",
    "Quang",
    "Rina",
    "Sam",
    "Tariq",
]
TRADER_LAST = [
    "Tan",
    "Lim",
    "Wong",
    "Rahman",
    "Santos",
    "Nguyen",
    "Kumar",
    "Ong",
    "Reyes",
    "Ito",
    "Hassan",
    "Lee",
    "Chua",
    "Patel",
    "Goh",
]

# (country, ISO2, region)
COUNTRIES: list[tuple[str, str, str]] = [
    ("Singapore", "SG", "ASEAN"),
    ("Malaysia", "MY", "ASEAN"),
    ("Indonesia", "ID", "ASEAN"),
    ("Philippines", "PH", "ASEAN"),
    ("Thailand", "TH", "ASEAN"),
    ("Vietnam", "VN", "ASEAN"),
    ("Australia", "AU", "ANZ"),
    ("New Zealand", "NZ", "ANZ"),
    ("Japan", "JP", "North Asia"),
    ("South Korea", "KR", "North Asia"),
    ("China", "CN", "North Asia"),
    ("India", "IN", "South Asia"),
    ("United Arab Emirates", "AE", "Middle East"),
    ("Switzerland", "CH", "Europe"),
    ("United Kingdom", "GB", "Europe"),
    ("United States", "US", "Americas"),
]

CP_PREFIX = [
    "Meridian",
    "Straits",
    "Coral",
    "Harbour",
    "Pacific Rim",
    "Equator",
    "Monsoon",
    "Lighthouse",
    "Northstar",
    "Tidewater",
    "Summit",
    "Jade",
    "Archipelago",
    "Silverline",
    "Banyan",
    "Orchid",
    "Kestrel",
    "Highland",
    "Blue Lagoon",
    "Ironbark",
    "Sandalwood",
    "Sunda",
    "Cobalt",
    "Andaman",
]
CP_SUFFIX = [
    "Energy Pte Ltd",
    "Resources Sdn Bhd",
    "Trading SA",
    "Commodities Ltd",
    "Petroleum Corp",
    "Agri Holdings",
    "Metals AG",
    "Mining Pty Ltd",
    "Refining Co",
    "Power & Gas KK",
]
CP_TYPES = ["Producer", "Refiner", "Utility", "Trader", "End User", "Bank"]
CREDIT_RATINGS = ["AA", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB+", "BB", "NR"]

PORTS: dict[str, list[str]] = {
    "BRENT": ["Sullom Voe", "Hound Point", "Ras Tanura", "Singapore", "Ningbo", "Yeosu"],
    "WTI": ["Houston", "Corpus Christi", "Singapore", "Ulsan", "Rotterdam"],
    "GASOIL": ["Singapore", "Jurong", "Fujairah", "Port Klang", "Manila", "Sydney"],
    "JKM": ["Bintulu", "Gladstone", "Ras Laffan", "Tokyo Bay", "Incheon", "Map Ta Phut"],
    "NEWC": ["Newcastle", "Samarinda", "Taboneo", "Krishnapatnam", "Hai Phong", "Mailiao"],
    "CPO": ["Belawan", "Dumai", "Port Klang", "Pasir Gudang", "Kandla", "Rotterdam"],
    "SOY": ["Santos", "New Orleans", "Paranagua", "Dalian", "Batangas", "Tanjung Priok"],
    "CU": ["Port Klang", "Shanghai", "Busan", "Rotterdam", "Antofagasta"],
    "AL": ["Port Klang", "Singapore", "Johor", "Rotterdam", "Kaohsiung"],
    "FE": ["Port Hedland", "Dampier", "Tubarao", "Qingdao", "Rizhao", "Gwangyang"],
}

VESSEL_ADJ = [
    "Ocean",
    "Golden",
    "Eastern",
    "Silver",
    "Great",
    "Royal",
    "Bright",
    "Grand",
    "Pacific",
    "Morning",
    "Southern",
    "Emerald",
]
VESSEL_NOUN = [
    "Pioneer",
    "Spirit",
    "Harmony",
    "Venture",
    "Star",
    "Fortune",
    "Glory",
    "Pearl",
    "Trader",
    "Voyager",
    "Dawn",
    "Crest",
]

FREIGHT_ROUTES: list[tuple[str, str, float]] = [
    # route code, description, base USD/t
    ("C5", "Iron ore West Australia -> Qingdao (Capesize)", 9.5),
    ("C3", "Iron ore Tubarao -> Qingdao (Capesize)", 23.0),
    ("P5", "Coal Indonesia -> South China (Panamax)", 7.8),
    ("NEWC-JP", "Coal Newcastle -> Japan (Panamax)", 14.5),
    ("TD3C", "Crude Middle East Gulf -> China (VLCC)", 12.0),
    ("TC5", "Products Middle East Gulf -> Japan (LR1)", 30.0),
]

CURRENCIES: list[tuple[str, float, float]] = [
    # currency, starting USD value of 1 unit, daily vol
    ("USD", 1.0, 0.0),
    ("EUR", 1.08, 0.004),
    ("SGD", 0.74, 0.003),
    ("MYR", 0.215, 0.004),
    ("AUD", 0.66, 0.006),
    ("JPY", 0.0067, 0.005),
]

INCOTERMS = ["FOB", "CFR", "CIF", "DAP"]
