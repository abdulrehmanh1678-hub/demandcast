"""Dates the shop knows ahead of time: holidays that move, sales, closures.

An events file has the columns event, start and (optionally) end. An event named "closed"
sets the forecast to zero on those days. Any other name is something the models can learn
from, as long as it has happened before.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from .errors import InputError
from .orders import read_table
from .parsing import parse_dates

CLOSED = "closed"


@dataclass(frozen=True)
class Events:
    """Event names, each with the days it covers."""

    days: dict[str, pd.DatetimeIndex] = field(default_factory=dict)

    @property
    def names(self) -> list[str]:
        return [name for name in self.days if name != CLOSED]

    def closed(self, index: pd.DatetimeIndex) -> np.ndarray:
        return np.asarray(index.isin(self.days.get(CLOSED, pd.DatetimeIndex([]))))

    def matrix(self, index: pd.DatetimeIndex, period_days: int) -> np.ndarray:
        """One column an event, holding the share of each period that it covers. A period ends on its index date."""
        out = np.zeros((len(index), len(self.names)))
        for column, name in enumerate(self.names):
            for back in range(period_days):
                out[:, column] += (index - pd.Timedelta(days=back)).isin(self.days[name])
        return out / period_days


def read_events(source: str | Path | IO[bytes] | bytes, day_first: bool | None = None) -> Events:
    table, _ = read_table(source, may_be_empty=True)
    table.columns = [name.lower() for name in table.columns]
    if "start" not in table and "date" in table:
        table = table.rename(columns={"date": "start"})
    if not {"event", "start"} <= set(table.columns):
        raise InputError("An events file needs the columns event and start, and may have end.")
    if table.empty:
        return Events()
    start = parse_dates(table["start"], day_first)
    end = parse_dates(table["end"], day_first) if "end" in table else start
    end = end.fillna(start)
    if start.isna().any():
        row = int(np.flatnonzero(start.isna())[0]) + 2
        raise InputError(f"Line {row} of the events file has no readable start date.")
    if (end < start).any():
        row = int(np.flatnonzero(end < start)[0]) + 2
        raise InputError(f"Line {row} of the events file ends before it starts.")
    days: dict[str, pd.DatetimeIndex] = {}
    for name, first, last in zip(table["event"].str.strip(), start, end, strict=True):
        key = CLOSED if name.lower() == CLOSED else name
        days[key] = days.get(key, pd.DatetimeIndex([])).union(pd.date_range(first.normalize(), last.normalize()))
    return Events(days)
