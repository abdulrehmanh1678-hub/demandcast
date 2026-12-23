import io

import numpy as np
import pandas as pd
import pytest

from demandcast import build_sales, forecast_sales, read_events, read_orders
from demandcast.orders import Issue
from demandcast.samples import SHOPS, events_table, sample_files, simulate
from demandcast.series import DAILY, WEEKLY, Sales


def csv(text: str) -> bytes:
    """A CSV written with the indentation of the test around it."""
    return "\n".join(line.strip() for line in text.strip().splitlines()).encode()


def to_sales(values, start="2025-01-06", frequency=DAILY, measure="revenue") -> Sales:
    """A series from plain numbers. The default start is a Monday."""
    index = pd.date_range(start, periods=len(values), freq=pd.Timedelta(days=frequency.days))
    return Sales(pd.Series(np.asarray(values, dtype=float), index=index), frequency, measure, [])


def weekly_pattern(days: int, seed: int = 0, noise: float = 0.1, week=(80, 85, 90, 100, 120, 160, 60)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.resize(np.array(week, dtype=float), days) * rng.gamma(1 / noise**2, noise**2, days)


@pytest.fixture(scope="session")
def sample():
    return sample_files()


@pytest.fixture(scope="session")
def sample_orders(sample):
    return read_orders(sample.orders)


@pytest.fixture(scope="session")
def homeware(sample, sample_orders):
    """The forecast that the README shows."""
    return forecast_sales(build_sales(sample_orders), events=read_events(sample.events))


@pytest.fixture(scope="session")
def cafe():
    """A shop with less than a year behind it."""
    out = io.StringIO()
    simulate(SHOPS["cafe"], 1).to_csv(out, index=False)
    return forecast_sales(build_sales(read_orders(out.getvalue().encode())), horizon=14)


@pytest.fixture(scope="session")
def weekly():
    """Two and a half years by the week, with a December peak."""
    weeks = pd.date_range("2023-01-07", periods=130, freq="7D")
    rng = np.random.default_rng(3)
    bump = 1 + 0.8 * np.exp(-0.5 * ((weeks.day_of_year.to_numpy() - 350) / 15) ** 2)
    sales = to_sales(700 * bump * rng.gamma(200, 1 / 200, 130), "2023-01-07", WEEKLY)
    return forecast_sales(sales)


__all__ = ["Issue", "csv", "events_table", "to_sales", "weekly_pattern"]
