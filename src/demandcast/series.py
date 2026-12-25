"""From order lines to one number a day or a week."""

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from scipy import stats

from .errors import InputError
from .orders import Issue, Orders

MEASURES = ("revenue", "units", "orders")
BY_CHANCE = 0.002  # days without sales are taken for closed days when they are less likely than this


@dataclass(frozen=True)
class Frequency:
    """How a series is spaced, and the lengths that follow from it (all counted in periods)."""

    code: str
    unit: str
    days: int
    season: int
    year: int
    step: int  # periods between two backtests
    level: int  # periods that count as "lately"
    min_train: int
    default_horizon: int


DAILY = Frequency("D", "day", 1, season=7, year=364, step=7, level=28, min_train=56, default_horizon=28)
WEEKLY = Frequency("W", "week", 7, season=1, year=52, step=1, level=8, min_train=26, default_horizon=8)
FREQUENCIES = {"daily": DAILY, "weekly": WEEKLY}


@dataclass
class Sales:
    """A regular series without gaps. A weekly value is dated by the last day of its week."""

    values: pd.Series
    frequency: Frequency
    measure: str
    notes: list[Issue]
    product: str | None = None

    def future(self, horizon: int) -> pd.DatetimeIndex:
        days = pd.Timedelta(days=self.frequency.days)
        return pd.date_range(self.values.index[-1] + days, periods=horizon, freq=days)


def build_sales(
    orders: Orders,
    measure: str = "revenue",
    frequency: str = "auto",
    product: str | None = None,
    today: date | None = None,
) -> Sales:
    """Add up the orders by day or week.

    A day without orders counts as zero. The series ends on the last day with any order in
    the shop, also for one product, so a product that stopped selling shows as zeros.
    """
    if measure not in MEASURES:
        raise InputError(f"I can forecast {', '.join(MEASURES)}, not {measure}.")
    if measure not in orders.measures:
        need = "an amount, or a quantity and a price" if measure == "revenue" else "a quantity"
        raise InputError(f"The file has no column for {need}, so I can't forecast {measure}. It has enough for: "
                         f"{', '.join(orders.measures)}.")  # fmt: skip
    lines = orders.lines
    notes: list[Issue] = []
    first, last = lines["date"].min(), lines["date"].max()
    if last.date() == (today or date.today()):
        notes.append(Issue("Left today out, since it isn't over yet."))
        last -= pd.Timedelta(days=1)
        lines = lines[lines["date"] <= last]
    if product is not None:
        lines = lines[lines["product"] == product]
        if lines.empty:
            raise InputError(f'There are no orders for "{product}".')
        first = lines["date"].min()

    daily = _add_up(lines, measure).reindex(pd.date_range(first, last, freq="D"), fill_value=0.0)
    if frequency == "auto":
        frequency = "daily" if _is_steady(daily) else "weekly"
        if frequency == "weekly":
            notes.append(Issue("Many days have no sales, so I forecast by week and not by day."))
    if frequency not in FREQUENCIES:
        raise InputError(f"The frequency is daily, weekly or auto, not {frequency}.")
    spacing = FREQUENCIES[frequency]
    if spacing is WEEKLY:
        # Weeks are counted back from the last day, so the newest week is always a full one.
        daily = daily.iloc[len(daily) % 7 :]
        ends = daily.index[6::7]
        daily = pd.Series(daily.to_numpy().reshape(-1, 7).sum(axis=1), index=ends)
    daily.name = measure
    return Sales(daily.astype("float64"), spacing, measure, notes, product)


def _add_up(lines: pd.DataFrame, measure: str) -> pd.Series:
    by_day = lines.groupby("date")
    if measure == "orders":
        if lines["order"].notna().any():
            sold = lines[lines["revenue"].fillna(1) >= 0]
            return sold.groupby("date")["order"].nunique().astype("float64")
        return by_day.size().astype("float64")
    return by_day[measure].sum()


def _is_steady(daily: pd.Series) -> bool:
    """Whether daily numbers are worth forecasting: on the weekdays the shop is open, most days have sales."""
    recent = daily.iloc[-182:]
    share = (recent > 0).groupby(recent.index.day_of_week).mean()
    opened = share[share > 0.1]
    return bool(len(opened) >= 2 and opened.mean() >= 0.6)


def top_products(orders: Orders, measure: str, count: int) -> list[str]:
    """The products that sold most over the last year."""
    if orders.columns.product is None:
        raise InputError("The file has no product column. Name it with --product-column.")
    lines = orders.lines
    lines = lines[(lines["date"] > lines["date"].max() - pd.Timedelta(days=365)) & (lines["product"] != "")]
    ranked = lines.groupby("product").size() if measure == "orders" else lines.groupby("product")[measure].sum()
    return [str(name) for name in ranked.sort_values(ascending=False, kind="stable").head(count).index]


def closed_periods(values: np.ndarray, weekday: np.ndarray) -> np.ndarray:
    """Which past days the shop looks to have been closed, judged from the sales alone.

    A small shop has days without a sale while it is open, so a zero counts as closed only where chance hardly
    explains it: when the same weekday is mostly zero in the weeks around it while the other days sell, or when
    it is part of a run of zeros that is too long for how often the shop sells around then. A run that lasts until
    today is never taken for a closure: nobody knows yet whether it will end, and a product that was dropped would
    otherwise be forecast at its old level for ever.
    """
    count = len(values)
    sold = values > 0
    closed = np.zeros(count, dtype=bool)
    if count < 28:
        return closed
    reach = 28
    running = np.concatenate([[0], np.cumsum(sold)])

    def sales(low: np.ndarray, high: np.ndarray) -> np.ndarray:
        """Days with a sale from ``low`` up to ``high``."""
        return running[high] - running[low]

    low, high = np.maximum(np.arange(count) - reach, 0), np.minimum(np.arange(count) + reach + 1, count)
    around = sales(low, high) / (high - low)
    for day in range(7):
        where = np.flatnonzero(weekday == day)
        if len(where) == 0:
            continue
        zero = np.concatenate([[0], np.cumsum(~sold[where])])
        spots = np.arange(len(where))
        left, right = np.maximum(spots - 4, 0), np.minimum(spots + 5, len(where))
        zeros, weeks = zero[right] - zero[left], right - left
        others = np.clip((7 * around[where] - (1 - zeros / weeks)) / 6, 0, 1)
        chance = stats.binom.sf(zeros - 1, weeks, 1 - others)
        closed[where] = ~sold[where] & (zeros / weeks > 0.55) & (around[where] >= 0.4) & (chance < BY_CHANCE)
    start = 0
    while start < count:
        end = start
        while end < count and not sold[end]:
            end += 1
        if end - start >= 3 and end < count:
            before, after = max(start - reach, 0), min(end + reach, count)
            open_days = (start - before) + (after - end)
            rate = (running[after] - running[before]) / open_days if open_days else 0.0
            if rate >= 0.5 and (1 - rate) ** (end - start) < BY_CHANCE:
                closed[start:end] = True
        start = max(end, start + 1)
    return closed


def closed_weekdays(values: np.ndarray, weekday: np.ndarray) -> set[int]:
    """Weekdays without a single sale in the last eight weeks, if the other days do sell."""
    recent, days = values[-56:] > 0, weekday[-56:]
    quiet = {day for day in range(7) if not recent[days == day].any()}
    others = ~np.isin(days, list(quiet))
    if len(quiet) == 7 or recent[others].mean() < 0.6:
        return set()
    return quiet
