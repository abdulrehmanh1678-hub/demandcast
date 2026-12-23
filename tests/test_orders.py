from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import csv

from demandcast import read_orders
from demandcast.errors import InputError
from demandcast.orders import guess_columns


def issue(orders, words):
    """How many lines the matching note is about, or None when there is no such note."""
    return next((note.rows for note in orders.issues if words in note.text), None)


def test_quantity_times_price():
    orders = read_orders(
        csv("""
        Order ID,Order Date,Item,Qty,Unit Price
        1,2025-01-01,Mug,2,$4.50
        2,2025-01-02,Bowl,1,$10.00""")
    )
    assert orders.lines["revenue"].tolist() == [9.0, 10.0]
    assert orders.lines["units"].tolist() == [2, 1]
    assert orders.measures == ["revenue", "units", "orders"]
    assert orders.issues == []


def test_headers_of_common_exports():
    till = guess_columns(["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "Country"])
    assert (till.date, till.order, till.product, till.quantity, till.price) == (
        "InvoiceDate", "InvoiceNo", "Description", "Quantity", "UnitPrice"
    )  # fmt: skip
    web = guess_columns(["Name", "Financial Status", "Created at", "Total", "Lineitem quantity", "Lineitem name",
                         "Lineitem price"])  # fmt: skip
    assert (web.date, web.order, web.amount, web.status) == ("Created at", "Name", "Total", "Financial Status")


def test_a_named_column_wins_and_is_not_used_twice():
    columns = guess_columns(["date", "total", "amount"], amount="total")
    assert columns.amount == "total"
    with pytest.raises(InputError, match=r'no column "Totals" for the amount\. The file has: date, total'):
        guess_columns(["date", "total"], amount="Totals")


def test_no_date_column():
    with pytest.raises(InputError, match="--date-column"):
        read_orders(b"a,b\n1,2\n")


def test_semicolons_byte_order_mark_and_old_encodings():
    orders = read_orders("\ufeffdate;amount;product\n2025-01-13;9,50;Café\n".encode())
    assert orders.lines["revenue"].tolist() == [9.5]
    assert read_orders("date,amount,product\n2025-01-13,9.5,Café\n".encode("cp1252")).lines["product"][0] == "Café"
    assert read_orders("date\tamount\n2025-01-13\t9.5\n".encode("utf-16")).lines["revenue"][0] == 9.5


def test_an_order_total_on_every_line_is_not_added_up():
    rows = ["order_id,date,product,quantity,unit_price,order_total"]
    for n in range(30):
        rows += [f"{n},2025-01-{n + 1:02d},Mug,1,4,14", f"{n},2025-01-{n + 1:02d},Bowl,1,10,14"]
    orders = read_orders("\n".join(rows).encode(), amount="order_total")
    assert orders.lines["revenue"].sum() == 30 * 14
    assert issue(orders, "repeats the order's total") == 0

    without_price = "\n".join(",".join(row.split(",")[i] for i in (0, 1, 2, 5)) for row in rows)
    orders = read_orders(without_price.encode(), amount="order_total")
    assert orders.lines["revenue"].sum() == 30 * 14
    assert issue(orders, "counted it once an order") == 0


def test_a_total_written_on_the_first_line_only():
    rows = ["Name,Created at,Total,Lineitem name"]
    for n in range(30):
        rows += [f"#{n},2025-01-{n + 1:02d} 10:00:00 +0500,20.00,Mug", f"#{n},2025-01-{n + 1:02d} 10:00:00 +0500,,Bowl"]
    orders = read_orders("\n".join(rows).encode())
    assert orders.lines["revenue"].sum() == 600
    assert orders.rows_used == 60


def test_line_totals_are_added_up():
    rows = ["order_id,date,line_total"]
    for n in range(30):
        rows += [f"{n},2025-01-{n + 1:02d},4", f"{n},2025-01-{n + 1:02d},10"]
    assert read_orders("\n".join(rows).encode()).lines["revenue"].sum() == 30 * 14


def test_overlapping_exports_are_counted_once_but_an_item_scanned_twice_is_kept():
    orders = read_orders(
        csv("""
        order,date,product,amount
        1,2025-01-01,Mug,5
        1,2025-01-01,Mug,5
        2,2025-01-01,Bowl,9
        1,2025-01-01,Mug,5
        2,2025-01-01,Bowl,9
        3,2025-01-02,Mug,5""")
    )
    assert orders.lines["revenue"].tolist() == [5, 5, 9, 5]
    assert issue(orders, "appear a second time") == 2
    assert issue(orders, "list an item twice") == 1


def test_equal_lines_without_an_order_number_are_separate_sales():
    assert read_orders(b"date,amount\n2025-01-01,5\n2025-01-01,5\n").rows_used == 2


def test_duplicates_can_be_kept():
    text = b"order,date,amount\n1,2025-01-01,5\n2,2025-01-01,6\n1,2025-01-01,5\n"
    assert read_orders(text, keep_duplicates=True).rows_used == 3


def test_orders_that_fell_through():
    orders = read_orders(
        csv("""
        order,date,amount,status
        1,2025-01-01,5,paid
        2,2025-01-01,6,Cancelled
        3,2025-01-01,7,refunded
        4,2025-01-01,8,partially_refunded
        5,2025-01-01,9,""")
    )
    assert orders.lines["revenue"].tolist() == [5, 8, 9]
    assert issue(orders, "cancelled, refunded") == 2


def test_refunds_count_against_the_day_they_were_made():
    orders = read_orders(b"date,amount\n2025-01-01,50\n2025-01-03,-20\n")
    assert orders.lines["revenue"].sum() == 30
    assert issue(orders, "refunds") == 1


def test_unreadable_lines_are_dropped_and_counted():
    orders = read_orders(
        csv("""
        date,amount,note
        2025-01-01,5,
        someday,6,
        2025-01-02,,
        ,,
        2025-01-03,7,a,b,c
        2025-01-04,8""")
    )
    assert orders.lines["revenue"].tolist() == [5, 8]
    assert orders.rows_read == 6
    assert issue(orders, "date can't be read") == 1
    assert issue(orders, "amount can't be read") == 1
    assert issue(orders, "blank lines") == 1
    assert issue(orders, "more cells") == 1


def test_dates_in_the_future_and_from_another_age():
    days = pd.date_range("2025-01-01", periods=300).strftime("%Y-%m-%d")
    text = "date,amount\n1970-01-01,5\n2035-01-01,5\n" + "".join(f"{day},1\n" for day in days)
    orders = read_orders(text.encode(), today=date(2026, 1, 1))
    assert orders.lines["date"].min() == pd.Timestamp("2025-01-01")
    assert issue(orders, "in the future") == 1
    assert issue(orders, "before the rest") == 1


def test_a_long_break_is_not_mistaken_for_a_typing_error():
    early, late = pd.date_range("2023-01-01", periods=100), pd.date_range("2024-01-01", periods=100)
    text = "date,amount\n" + "".join(f"{day:%Y-%m-%d},1\n" for day in [*early, *late])
    assert read_orders(text.encode()).rows_used == 200


@pytest.mark.parametrize(
    ("content", "says"),
    [
        (b"", "empty"),
        (b"date,amount\n", "no orders under it"),
        (b"PK\x03\x04rest", "Excel"),
        (b"\x00\x01\x02\x03", "text file"),
        (b"date,amount\nnever,1\n", "usable date"),
        (b"date,amount\n2025-01-01,free\n", "No amount can be read"),
    ],
)
def test_files_that_cannot_be_used_say_why(content, says):
    with pytest.raises(InputError, match=says):
        read_orders(content)


def test_a_missing_file(tmp_path):
    with pytest.raises(InputError, match="no file"):
        read_orders(tmp_path / "none.csv")


def test_an_unknown_role_is_a_programming_error():
    with pytest.raises(TypeError):
        read_orders(b"date,amount\n2025-01-01,1\n", colour="date")


def test_the_sample_is_cleaned_back_to_the_simulated_shop(sample_orders):
    notes = [note.text for note in sample_orders.issues]
    for words in ("second time", "cancelled", "date can't", "amount can't", "refunds"):
        assert any(words in note for note in notes)
    assert sample_orders.rows_used > 0.95 * sample_orders.rows_read
    assert np.isfinite(sample_orders.lines["revenue"]).all()
