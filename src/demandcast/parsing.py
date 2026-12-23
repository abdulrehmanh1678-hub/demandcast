"""Turning the text in an export into dates and numbers, one column at a time.

Whether "03/04/2025" is in March or April, and whether "1.234" is one or a thousand,
can't be told from one cell. Both are decided from the whole column.
"""

import re

import numpy as np
import pandas as pd

from .errors import InputError

_CLOCK_THEN_ZONE = re.compile(r"(\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?)\s*(?:Z|UTC|GMT|[+-]\d{2}:?\d{2})$", re.IGNORECASE)
_NUMERIC_DATE = r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})(?!\d)"


def parse_dates(text: pd.Series, day_first: bool | None = None) -> pd.Series:
    """Parse a column of dates. What can't be read becomes NaT.

    A UTC offset is dropped rather than converted: an order placed at 23:30 in the shop
    belongs to that day in the shop, whatever day it was in UTC.
    """
    text = text.astype(object).str.strip().str.replace(_CLOCK_THEN_ZONE, r"\1", regex=True)
    parsed = pd.to_datetime(text, format="ISO8601", errors="coerce")
    left = parsed.isna() & (text != "")
    if not left.any():
        return parsed.astype("datetime64[ns]")

    rest = text[left]
    if day_first is None:
        day_first = _is_day_first(rest)
    second = pd.to_datetime(rest, format="mixed", dayfirst=day_first, errors="coerce")
    # With format="mixed", pandas swaps day and month when the asked-for order is impossible.
    # In a day-first file, 04/13/2025 is a typing error and not the 13th of April.
    parts = rest.str.extract(_NUMERIC_DATE)
    month = pd.to_numeric(parts[1 if day_first else 0], errors="coerce")
    second[(month > 12).to_numpy()] = pd.NaT
    parsed = parsed.astype("datetime64[ns]")
    parsed[left] = second.astype("datetime64[ns]")
    return parsed


def _is_day_first(text: pd.Series) -> bool:
    parts = text.str.extract(_NUMERIC_DATE).dropna()
    if parts.empty:
        return False
    first, second = parts[0].astype(int), parts[1].astype(int)
    says_day_first, says_month_first = int((first > 12).sum()), int((second > 12).sum())
    if says_day_first == says_month_first:
        example = text.loc[parts.index[0]]
        raise InputError(
            f'Dates like "{example}" could be read day first or month first, and the file doesn\'t settle it. '
            "Say which with --day-first or --month-first."
        )
    return says_day_first > says_month_first


def parse_numbers(text: pd.Series) -> pd.Series:
    """Parse amounts such as "$1,234.50", "1.234,50 €", "(12.00)" or "-3". Unreadable cells become NaN."""
    text = text.astype(object).str.strip()
    negative = text.str.match(r"^\(.*\)$") | text.str.contains(r"^[^\d]*-|-$", regex=True)
    bare = text.str.replace(r"[^\d.,]", "", regex=True).str.strip(".,")
    if _decimal_comma(bare):
        bare = bare.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        bare = bare.str.replace(",", "", regex=False)
    # Words with a digit in them ("n/a 2") would otherwise turn into numbers.
    wordy = text.str.contains(r"[A-Za-z]{4,}", regex=True)
    value = pd.to_numeric(bare.where(~wordy), errors="coerce").astype("float64")
    return pd.Series(np.where(negative, -value, value), index=text.index, dtype="float64")


def _decimal_comma(bare: pd.Series) -> bool:
    comma = bare.str.contains(r",\d{1,2}$", regex=True).sum()
    point = bare.str.contains(r"\.\d{1,2}$", regex=True).sum()
    return bool(comma > point)
