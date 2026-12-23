"""Reading an order export and saying what was wrong with it."""

import csv
import io
import re
from dataclasses import dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

from .errors import InputError
from .parsing import parse_dates, parse_numbers

# Header names seen in shop exports, best match first. Compared in lower case without punctuation.
KNOWN_HEADERS: dict[str, tuple[str, ...]] = {
    "date": (
        "orderdate", "invoicedate", "saledate", "salesdate", "transactiondate", "purchasedate", "createdat",
        "datecreated", "orderedat", "paidat", "date", "datetime", "timestamp", "day",
    ),
    "amount": (
        "linetotal", "lineamount", "netsales", "netamount", "revenue", "salesamount", "amount", "sales", "total",
        "ordertotal", "totalprice", "totalamount", "grandtotal", "subtotal",
    ),
    "quantity": ("quantity", "qty", "units", "unitssold", "lineitemquantity", "itemquantity", "quantityordered"),
    "price": ("unitprice", "price", "itemprice", "lineitemprice", "priceeach", "sellingprice"),
    "order": (
        "orderid", "ordernumber", "orderno", "invoiceno", "invoicenumber", "invoice", "invoiceid", "transactionid",
        "receiptnumber", "receiptno", "receipt", "order", "name",
    ),
    "product": (
        "product", "productname", "item", "itemname", "lineitemname", "description", "producttitle", "sku",
        "stockcode", "productid", "productcode",
    ),
    "status": ("status", "orderstatus", "financialstatus", "paymentstatus", "state"),
}  # fmt: skip

VOID_STATUS = re.compile(r"cancel|void|refund|fail|declin|expired|draft|abandon", re.IGNORECASE)
KEPT_STATUS = re.compile(r"partial", re.IGNORECASE)
STRAY_GAP_DAYS = 180


@dataclass(frozen=True)
class Columns:
    """Which header holds what. None means that the file doesn't have it."""

    date: str
    amount: str | None = None
    quantity: str | None = None
    price: str | None = None
    order: str | None = None
    product: str | None = None
    status: str | None = None


@dataclass(frozen=True)
class Issue:
    """Something found while cleaning, with how many rows it touched."""

    text: str
    rows: int = 0


@dataclass
class Orders:
    """Clean order lines: one row a line, with date, order, product, units and revenue."""

    lines: pd.DataFrame
    columns: Columns
    rows_read: int
    issues: list[Issue] = field(default_factory=list)

    @property
    def rows_used(self) -> int:
        return len(self.lines)

    @property
    def measures(self) -> list[str]:
        """What can be forecast from this file."""
        found = [name for name in ("revenue", "units") if self.lines[name].notna().any()]
        return [*found, "orders"]


def guess_columns(headers: list[str], **chosen: str | None) -> Columns:
    """Match headers to roles. A header named in ``chosen`` wins over a guess."""
    by_key: dict[str, str] = {}
    for header in headers:
        by_key.setdefault(re.sub(r"[^a-z0-9]", "", header.lower()), header)
    chosen = {role: name for role, name in chosen.items() if name}
    for role, name in chosen.items():
        if name not in headers:
            raise InputError(f'There is no column "{name}" for the {role}. The file has: {", ".join(headers)}.')

    found: dict[str, str | None] = {}
    taken = set(chosen.values())
    for role, names in KNOWN_HEADERS.items():
        if role in chosen:
            found[role] = chosen[role]
            continue
        match = next((by_key[key] for key in names if key in by_key and by_key[key] not in taken), None)
        found[role] = match
        if match:
            taken.add(match)
    if not found["date"]:
        raise InputError(
            f"I can't tell which column holds the date. Name it with --date-column. The file has: {', '.join(headers)}."
        )
    return Columns(**found)  # type: ignore[arg-type]


def read_table(source: str | Path | IO[bytes] | bytes, may_be_empty: bool = False) -> tuple[pd.DataFrame, int]:
    """Read a delimited file as text. Returns the table and how many malformed lines were skipped."""
    raw = _read_bytes(source)
    if raw[:4] == b"PK\x03\x04" or raw[:4] == b"\xd0\xcf\x11\xe0":
        raise InputError("This is an Excel workbook. Save the sheet as CSV first.")
    if b"\x00" in raw[:1000] and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise InputError("This doesn't look like a text file. Export the orders as CSV.")
    text = _decode(raw)
    if not text.strip():
        raise InputError("The file is empty.")

    first_line = next(line for line in text.splitlines() if line.strip())
    delimiter = max(",;\t|", key=lambda mark: len(next(csv.reader([first_line], delimiter=mark))))
    skipped = 0

    def skip(_: list[str]) -> None:
        nonlocal skipped
        skipped += 1

    options = {"sep": delimiter, "dtype": object, "keep_default_na": False, "skipinitialspace": True}
    try:
        table = pd.read_csv(io.StringIO(text), **options)
    except pd.errors.ParserError:
        table = pd.read_csv(io.StringIO(text), engine="python", on_bad_lines=skip, **options)
    table.columns = [str(name).strip() for name in table.columns]
    table = table.fillna("")
    if table.empty and not may_be_empty:
        raise InputError("The file has a header but no orders under it.")
    return table, skipped


def _read_bytes(source: str | Path | IO[bytes] | bytes) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, str | Path):
        path = Path(source)
        if not path.is_file():
            raise InputError(f"There is no file at {path}.")
        return path.read_bytes()
    return source.read()


def _decode(raw: bytes) -> str:
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def read_orders(
    source: str | Path | IO[bytes] | bytes,
    *,
    day_first: bool | None = None,
    keep_duplicates: bool = False,
    today: date | None = None,
    **chosen: str | None,
) -> Orders:
    """Read and clean an order export.

    ``chosen`` names columns by role (``date=``, ``amount=``, ``quantity=``, ``price=``,
    ``order=``, ``product=``, ``status=``). Roles left out are guessed from the headers.
    """
    unknown = set(chosen) - {item.name for item in fields(Columns)}
    if unknown:
        raise TypeError(f"unknown column role: {', '.join(sorted(unknown))}")
    table, skipped = read_table(source)
    columns = guess_columns(list(table.columns), **chosen)
    rows_read = len(table) + skipped
    issues: list[Issue] = []

    def drop(mask: pd.Series, text: str) -> None:
        nonlocal table
        count = int(mask.sum())
        if count:
            issues.append(Issue(text, count))
            table = table[~mask]

    if skipped:
        issues.append(Issue("Skipped lines with more cells than the header has.", skipped))
    drop((table == "").all(axis=1), "Skipped blank lines.")

    if columns.order and not keep_duplicates:
        copies, repeats = _copies(table, columns.order)
        drop(copies, "Dropped orders that appear a second time further down, as when two exports overlap.")
        if repeats:
            issues.append(
                Issue("Kept lines that repeat within one order, since a till can list an item twice.", repeats)
            )
    if columns.status:
        status = table[columns.status]
        void = status.str.contains(VOID_STATUS) & ~status.str.contains(KEPT_STATUS)
        names = ", ".join(sorted(status[void].str.lower().unique())[:4])
        drop(void, f"Left out orders that didn't go through ({names}).")

    when = parse_dates(table[columns.date], day_first)
    drop(when.isna(), "Dropped lines whose date can't be read.")
    when = when.loc[table.index]
    late = when.dt.date > (today or date.today())
    drop(late, "Dropped lines dated in the future.")
    when = when.loc[table.index]
    if table.empty:
        raise InputError(f'No line has a usable date in "{columns.date}". Name another with --date-column.')
    stray = _stray_dates(when)
    drop(stray, f"Dropped lines dated more than {STRAY_GAP_DAYS} days before the rest, which are likely typing errors.")
    when = when.loc[table.index]

    lines = pd.DataFrame({"date": when.dt.normalize()})
    lines["order"] = table[columns.order] if columns.order else pd.NA
    lines["product"] = table[columns.product].str.strip() if columns.product else pd.NA
    lines["units"] = parse_numbers(table[columns.quantity]) if columns.quantity else np.nan
    price = parse_numbers(table[columns.price]) if columns.price else None
    lines["revenue"], note = _revenue(table, columns, lines, price)
    issues.extend(note)

    if columns.amount or columns.price:
        unreadable = lines["revenue"].isna()
        if unreadable.all():
            raise InputError(f'No amount can be read in "{columns.amount or columns.price}".')
        if unreadable.any():
            issues.append(Issue("Dropped lines whose amount can't be read.", int(unreadable.sum())))
            lines = lines[~unreadable]
        refunds = int((lines["revenue"] < 0).sum())
        if refunds:
            issues.append(Issue("Counted refunds against the day they were made.", refunds))
    return Orders(lines.reset_index(drop=True), columns, rows_read, issues)


def _copies(table: pd.DataFrame, order: str) -> tuple[pd.Series, int]:
    """Lines that were exported twice, and a count of repeats that look genuine.

    A line that repeats right beside its order's other lines is most likely an item that was
    scanned twice. One that comes back after other orders was copied along with its order.
    """
    names = table[order]
    block = (names != names.shift()).cumsum()
    apart = block != block.groupby(names).transform("first")
    repeated = table.duplicated() & (names != "")
    return repeated & apart, int((repeated & ~apart).sum())


def _stray_dates(when: pd.Series) -> pd.Series:
    """Rows before a long gap at the start that hold almost none of the data, like one order dated 1970."""
    days = np.sort(when.dt.normalize().unique())
    gaps = np.flatnonzero(np.diff(days) > np.timedelta64(STRAY_GAP_DAYS, "D"))
    for gap in reversed(gaps):
        before = when < days[gap + 1]
        if before.mean() < 0.005:
            return before
    return pd.Series(False, index=when.index)


def _revenue(
    table: pd.DataFrame, columns: Columns, lines: pd.DataFrame, price: pd.Series | None
) -> tuple[pd.Series, list[Issue]]:
    units = lines["units"]
    product = units * price if price is not None and columns.quantity else price
    if not columns.amount:
        if product is None:
            return pd.Series(np.nan, index=table.index), []
        return product, []

    amount = parse_numbers(table[columns.amount])
    if columns.order and _is_order_total(table[columns.order], amount, product):
        if product is not None and columns.quantity:
            text = (
                f'"{columns.amount}" repeats the order\'s total on each line, so I used quantity times price instead.'
            )
            return product, [Issue(text)]
        text = f'"{columns.amount}" repeats the order\'s total on each line, so I counted it once an order.'
        filled = amount.where(amount.notna())
        first = ~pd.DataFrame({"order": table[columns.order], "blank": filled.isna()}).duplicated()
        return filled.where(first & filled.notna(), 0.0), [Issue(text)]
    return amount, []


def _is_order_total(order: pd.Series, amount: pd.Series, product: pd.Series | None) -> bool:
    """True when the amount belongs to the whole order. Summing it by line would count orders several times."""
    known = pd.DataFrame({"order": order, "amount": amount})
    known = known[known["order"] != ""]
    size = known.groupby("order")["amount"].transform("size")
    several = known[size > 1]
    if several["order"].nunique() < 20:
        return False
    if product is not None:
        fits = np.isclose(product.loc[several.index], several["amount"], rtol=0.01)
        if fits.mean() > 0.5:
            return False
    distinct = several.groupby("order")["amount"].nunique()
    return bool((distinct <= 1).mean() > 0.95)
