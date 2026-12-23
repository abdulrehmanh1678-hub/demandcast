"""Invented shops for trying the tool out and for measuring it.

Orders are simulated one by one: each day has a number of customers, each customer a basket.
What drives the customers (weekday, growth, time of year, events, a slow random drift, busy and
quiet days) is set per shop below. The numbers are made up. The dates of Eid and Black Friday are real.
"""

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

LAST_DAY = pd.Timestamp("2026-11-14")

EID_AL_FITR = ("2022-05-02", "2023-04-21", "2024-04-10", "2025-03-31", "2026-03-20")
EID_AL_ADHA = ("2022-07-09", "2023-06-28", "2024-06-16", "2025-06-07", "2026-05-27")
BLACK_FRIDAY = ("2022-11-25", "2023-11-24", "2024-11-29", "2025-11-28", "2026-11-27")


@dataclass(frozen=True)
class Happening:
    """A dated event: on each date, from ``before`` days ahead to ``after`` days past it, sales are multiplied."""

    name: str
    dates: tuple[str, ...]
    before: int
    after: int
    times: float


@dataclass(frozen=True)
class Shop:
    key: str
    label: str
    says: str
    products: tuple[tuple[str, float, float], ...]  # name, price, share of baskets
    customers: float  # a day, on average, at the start
    weekdays: tuple[float, ...]  # Monday first
    days: int
    growth: float = 0.0  # a year, compounding
    seasons: tuple[tuple[int, float, float], ...] = ()  # peak day of the year, width in days, extra share
    happenings: tuple[Happening, ...] = ()
    drift: float = 0.05  # how far the slow random drift strays
    burst: float = 0.10  # how much single days vary beyond chance
    jump: tuple[float, float] | None = None  # at this share of the history, sales are multiplied
    holidays: tuple[str, ...] = ()  # month-day on which the shop is shut
    basket: float = 0.6  # extra lines a basket


HOMEWARE = Shop(
    key="homeware",
    label="Homeware shop",
    says="grows 15% a year, busy before Christmas, shut on Sundays, two sales a year",
    products=(
        ("Stoneware mug", 14.0, 0.26), ("Linen tea towel", 9.5, 0.20), ("Soy candle", 18.0, 0.18),
        ("Serving bowl", 36.0, 0.11), ("Oak chopping board", 42.0, 0.09), ("Wool throw", 64.0, 0.07),
        ("Glass carafe", 28.0, 0.06), ("Table lamp", 89.0, 0.03),
    ),
    customers=15, weekdays=(0.8, 0.85, 0.9, 1.0, 1.25, 1.6, 0.0), days=1040, growth=0.15,
    seasons=((350, 16, 0.9), (130, 25, 0.12)),
    happenings=(
        Happening("Black Friday", BLACK_FRIDAY, 1, 3, 1.9),
        Happening("Summer sale", ("2023-07-10", "2024-07-08", "2025-07-07", "2026-07-06"), 0, 12, 1.35),
    ),
    holidays=("12-25", "12-26", "01-01"),
)  # fmt: skip

BAKERY = Shop(
    key="bakery",
    label="Bakery",
    says="the same every week, no growth, no seasons",
    products=(("Sourdough loaf", 5.2, 0.4), ("Croissant", 2.6, 0.3), ("Cinnamon roll", 3.4, 0.2),
              ("Celebration cake", 38.0, 0.02)),
    customers=70, weekdays=(0.8, 0.8, 0.85, 0.95, 1.15, 1.45, 1.1), days=800, drift=0.02, burst=0.07, basket=0.9,
)  # fmt: skip

CLOTHING = Shop(
    key="clothing",
    label="Clothing shop",
    says="lives by Eid, which moves about 11 days earlier each year",
    products=(("Lawn suit", 32.0, 0.35), ("Embroidered kurta", 45.0, 0.3), ("Dupatta", 12.0, 0.25),
              ("Formal suit", 110.0, 0.1)),
    customers=22, weekdays=(0.85, 0.85, 0.9, 0.95, 0.75, 1.4, 1.3), days=1100, growth=0.08,
    seasons=((100, 40, 0.15),),
    happenings=(
        Happening("Eid al-Fitr run-up", EID_AL_FITR, 18, -1, 2.3),
        Happening("Eid al-Adha run-up", EID_AL_ADHA, 12, -1, 1.7),
    ),
)  # fmt: skip

GIFTS = Shop(
    key="gifts",
    label="Online gift shop",
    says="erratic from day to day, with a steep December",
    products=(("Photo frame", 19.0, 0.3), ("Scented box", 24.0, 0.3), ("Card set", 8.0, 0.3), ("Hamper", 72.0, 0.1)),
    customers=18, weekdays=(1.15, 1.1, 1.05, 1.0, 0.9, 0.8, 1.0), days=1000, growth=0.25,
    seasons=((345, 14, 1.8), (44, 6, 0.7), (128, 7, 0.5)),
    happenings=(Happening("Black Friday", BLACK_FRIDAY, 0, 3, 2.2),), drift=0.10, burst=0.25,
)  # fmt: skip

MARKET = Shop(
    key="market",
    label="Market stall",
    says="open Thursday to Saturday, much depends on the weather",
    products=(("Honey jar", 9.0, 0.4), ("Farm cheese", 13.5, 0.35), ("Chutney", 6.0, 0.25)),
    customers=45, weekdays=(0.0, 0.0, 0.0, 0.8, 0.9, 1.3, 0.0), days=900,
    seasons=((196, 60, 0.35),), drift=0.04, burst=0.28,
)  # fmt: skip

CAFE = Shop(
    key="cafe",
    label="New café",
    says="only eight months old and growing fast",
    products=(("Flat white", 4.2, 0.5), ("Filter coffee", 3.2, 0.2), ("Toastie", 8.5, 0.2), ("Cake", 5.0, 0.1)),
    customers=35, weekdays=(0.9, 0.9, 0.95, 1.0, 1.1, 1.3, 1.0), days=245, growth=1.4, drift=0.04, burst=0.10,
)  # fmt: skip

HARDWARE = Shop(
    key="hardware",
    label="Hardware shop",
    says="sales jumped by 60% when a rival closed",
    products=(("Paint tin", 27.0, 0.3), ("Screw box", 6.5, 0.4), ("Hand saw", 19.0, 0.1), ("Work gloves", 11.0, 0.2)),
    customers=20, weekdays=(1.05, 1.0, 0.95, 1.0, 1.1, 1.5, 0.0), days=850,
    seasons=((125, 40, 0.25),), jump=(0.82, 1.6), drift=0.06, burst=0.12,
)  # fmt: skip

SHOPS = {shop.key: shop for shop in (HOMEWARE, BAKERY, CLOTHING, GIFTS, MARKET, CAFE, HARDWARE)}


def simulate(shop: Shop, seed: int = 0, last_day: pd.Timestamp = LAST_DAY) -> pd.DataFrame:
    """Order lines for one shop: order_id, order_date, product, quantity, unit_price, status."""
    rng = np.random.default_rng([seed, *shop.key.encode()])
    index = pd.date_range(end=last_day, periods=shop.days, freq="D")
    rate = shop.customers * expected_shape(shop, index)

    drift, shocks = np.zeros(shop.days), rng.normal(0, 1, shop.days)
    for day in range(1, shop.days):
        drift[day] = 0.97 * drift[day - 1] + shocks[day] * shop.drift * np.sqrt(1 - 0.97**2)
    burst = rng.gamma(1 / shop.burst**2, shop.burst**2, shop.days)
    customers = rng.poisson(rate * np.exp(drift) * burst)

    order_day = np.repeat(np.arange(shop.days), customers)
    minutes = np.clip(rng.normal(13.5, 2.6, len(order_day)), 8, 20.9) * 60
    order_time = index[order_day] + pd.to_timedelta(np.floor(minutes), unit="min")
    order_time = order_time[np.lexsort((order_time,))]
    lines = 1 + rng.poisson(shop.basket, len(order_time))
    line = np.repeat(np.arange(len(order_time)), lines)
    names, prices, shares = zip(*shop.products, strict=True)
    product = rng.choice(len(names), size=len(line), p=np.array(shares) / sum(shares))
    frame = pd.DataFrame(
        {
            "order_id": [f"A{number + 1001}" for number in line],
            "order_date": order_time[line],
            "product": np.array(names)[product],
            "quantity": 1 + rng.binomial(3, 0.12, len(line)),
            "unit_price": np.array(prices)[product],
            "status": "paid",
        }
    )
    return frame.drop_duplicates(["order_id", "product"], ignore_index=True)


def expected_shape(shop: Shop, index: pd.DatetimeIndex) -> np.ndarray:
    """What sales are multiplied by each day, before any chance."""
    shape = np.array(shop.weekdays)[index.day_of_week]
    age = np.arange(len(index)) / 365.25
    shape = shape * (1 + shop.growth) ** age
    day = index.day_of_year.to_numpy()
    for peak, width, extra in shop.seasons:
        apart = np.abs(day - peak)
        apart = np.minimum(apart, 365 - apart)
        shape = shape * (1 + extra * np.exp(-0.5 * (apart / width) ** 2))
    for happening in shop.happenings:
        for date in happening.dates:
            first = pd.Timestamp(date) - pd.Timedelta(days=happening.before)
            last = pd.Timestamp(date) + pd.Timedelta(days=happening.after)
            shape = np.where((index >= first) & (index <= last), shape * happening.times, shape)
    if shop.jump:
        at, times = shop.jump
        shape = np.where(np.arange(len(index)) >= at * len(index), shape * times, shape)
    return np.where(index.strftime("%m-%d").isin(shop.holidays), 0.0, shape)


def events_table(shop: Shop) -> pd.DataFrame:
    """The shop's calendar in the format that --events reads."""
    rows = [
        (
            happening.name,
            (pd.Timestamp(date) - pd.Timedelta(days=happening.before)).date().isoformat(),
            (pd.Timestamp(date) + pd.Timedelta(days=happening.after)).date().isoformat(),
        )
        for happening in shop.happenings
        for date in happening.dates
    ]
    return pd.DataFrame(rows, columns=["event", "start", "end"]).sort_values("start", ignore_index=True)


@dataclass
class Sample:
    orders: bytes
    events: bytes
    shop: Shop = field(repr=False)


def sample_files(shop: Shop = HOMEWARE, seed: int = 7) -> Sample:
    """The order export and the events file that ship with the tool, with the flaws that real exports have."""
    rng = np.random.default_rng(seed)
    frame = simulate(shop, seed)
    orders = frame["order_id"].unique()
    fallen = set(rng.choice(orders, size=len(orders) // 60, replace=False))
    frame.loc[frame["order_id"].isin(fallen), "status"] = "cancelled"

    back = frame[frame["status"] == "paid"].sample(n=len(frame) // 90, random_state=seed).copy()
    back["order_date"] += pd.to_timedelta(rng.integers(2, 15, len(back)), unit="D")
    back = back[back["order_date"] <= frame["order_date"].max()]
    back["order_id"] = "R" + back["order_id"].str[1:]
    back["quantity"] *= -1
    frame = pd.concat([frame, back]).sort_values(["order_date", "order_id"], kind="stable", ignore_index=True)
    # Two exports that overlap by a few days, pasted together.
    seam = len(frame) * 2 // 3
    overlap = frame[(frame.index < seam) & (frame["order_date"] >= frame["order_date"][seam] - pd.Timedelta(days=3))]
    frame = pd.concat([frame[:seam], overlap, frame[seam:]], ignore_index=True)

    frame["order_date"] = frame["order_date"].dt.strftime("%Y-%m-%d %H:%M")
    frame["unit_price"] = frame["unit_price"].map("${:,.2f}".format)
    spoiled = rng.choice(len(frame), size=6, replace=False)
    frame.loc[spoiled[:3], "order_date"] = "n/a"
    frame.loc[spoiled[3:], "unit_price"] = ""
    return Sample(_csv(frame), _csv(events_table(shop)), shop)


def _csv(frame: pd.DataFrame) -> bytes:
    out = io.StringIO()
    frame.to_csv(out, index=False, lineterminator="\n")
    return out.getvalue().encode()
