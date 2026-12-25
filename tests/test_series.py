from datetime import date

import numpy as np
import pandas as pd
import pytest
from conftest import csv, weekly_pattern

from demandcast import build_sales, read_events, read_orders
from demandcast.errors import InputError
from demandcast.series import closed_periods, closed_weekdays, top_products


def weekdays(count):
    return np.arange(count) % 7


def test_days_without_orders_are_zero():
    sales = build_sales(read_orders(b"date,amount\n2025-01-01,5\n2025-01-04,7\n"), frequency="daily")
    assert sales.values.tolist() == [5, 0, 0, 7]


def test_today_is_left_out_because_it_is_not_over():
    orders = read_orders(b"date,amount\n2025-01-01,5\n2025-01-02,7\n", today=date(2025, 1, 2))
    sales = build_sales(orders, frequency="daily", today=date(2025, 1, 2))
    assert sales.values.tolist() == [5]
    assert "isn't over" in sales.notes[0].text


def test_the_newest_week_is_always_a_whole_one():
    days = pd.date_range("2025-01-01", periods=16)
    orders = read_orders(("date,amount\n" + "".join(f"{day:%Y-%m-%d},1\n" for day in days)).encode())
    sales = build_sales(orders, frequency="weekly")
    assert sales.values.tolist() == [7, 7]
    assert sales.values.index[-1] == days[-1]
    assert sales.future(2)[0] == days[-1] + pd.Timedelta(days=7)


def test_measures():
    orders = read_orders(
        csv("""
        order,date,product,quantity,price
        1,2025-01-01,Mug,2,5
        1,2025-01-01,Bowl,1,9
        2,2025-01-01,Mug,1,5
        3,2025-01-01,Mug,-1,5""")
    )
    total = {name: build_sales(orders, name, "daily").values.sum() for name in ("revenue", "units", "orders")}
    assert total == {"revenue": 19, "units": 3, "orders": 2}


def test_a_measure_the_file_does_not_have():
    orders = read_orders(b"date,amount\n2025-01-01,5\n")
    with pytest.raises(InputError, match="no column for a quantity"):
        build_sales(orders, "units")
    with pytest.raises(InputError, match="not profit"):
        build_sales(orders, "profit")
    with pytest.raises(InputError, match="not hourly"):
        build_sales(orders, frequency="hourly")


def test_a_product_that_stopped_selling_ends_in_zeros():
    orders = read_orders(
        csv("""
        date,product,amount
        2025-01-01,Mug,1
        2025-01-02,Lamp,1
        2025-01-05,Mug,1""")
    )
    assert build_sales(orders, frequency="daily", product="Lamp").values.tolist() == [1, 0, 0, 0]
    with pytest.raises(InputError, match='no orders for "Vase"'):
        build_sales(orders, product="Vase")


def test_sparse_sales_are_forecast_by_the_week():
    rng = np.random.default_rng(1)
    days = pd.date_range("2024-01-01", periods=400)
    sparse = "date,amount\n" + "".join(f"{day:%Y-%m-%d},9\n" for day in days if rng.random() < 0.3)
    sales = build_sales(read_orders(sparse.encode()))
    assert sales.frequency.unit == "week"
    assert "by week and not by day" in sales.notes[0].text
    three_days = "date,amount\n" + "".join(f"{day:%Y-%m-%d},9\n" for day in days if day.day_of_week in (3, 4, 5))
    assert build_sales(read_orders(three_days.encode())).frequency.unit == "day"


def test_top_products():
    orders = read_orders(
        csv("""
        order,date,product,quantity,price
        1,2023-01-01,Old,99,9
        2,2025-01-01,Mug,5,1
        3,2025-01-01,Lamp,1,50
        4,2025-01-02,Mug,5,1""")
    )
    assert top_products(orders, "units", 1) == ["Mug"]
    assert top_products(orders, "revenue", 5) == ["Lamp", "Mug"]
    assert top_products(orders, "orders", 1) == ["Mug"]
    with pytest.raises(InputError, match="--product-column"):
        top_products(read_orders(b"date,amount\n2025-01-01,5\n"), "revenue", 1)


def test_closed_weekdays_are_found_from_the_last_weeks():
    values = weekly_pattern(140)
    assert closed_weekdays(values, weekdays(140)) == set()
    values[weekdays(140) == 6] = 0
    assert closed_weekdays(values, weekdays(140)) == {6}
    values[-1] = 50  # the shop has just started to open on Sundays
    assert closed_weekdays(values, weekdays(140)) == set()


def test_a_dead_series_has_no_closed_days():
    assert closed_weekdays(np.zeros(100), weekdays(100)) == set()
    assert not closed_periods(np.zeros(100), weekdays(100)).any()
    assert not closed_periods(np.zeros(10), weekdays(10)).any()


def test_a_closure_is_told_from_one_slow_day():
    values = weekly_pattern(140)
    values[50] = 0  # one day without sales is demand
    values[80:85] = 0  # five in a row are a holiday
    assert np.flatnonzero(closed_periods(values, weekdays(140))).tolist() == [80, 81, 82, 83, 84]


def test_zeros_are_ordinary_for_a_slow_seller():
    values = (np.random.default_rng(0).random(200) < 0.3).astype(float)
    assert not closed_periods(values, weekdays(200)).any()


@pytest.mark.parametrize("sells", [0.4, 0.5, 0.6, 0.8])
def test_quiet_days_of_a_small_shop_are_not_closed_days(sells):
    """The shop is open every day and sells something on a share of them. An earlier rule took up to a third of
    all its days for closed ones, and so forecast far too much."""
    days = [np.random.default_rng(seed).random(200) < sells for seed in range(40)]
    marked = [closed_periods(day.astype(float), weekdays(200)).sum() for day in days]
    assert np.mean(marked) < 4


def test_a_gap_that_goes_on_until_today_is_not_a_closure():
    values = weekly_pattern(140)
    values[-20:] = 0
    assert not closed_periods(values, weekdays(140))[-20:].any()


def test_real_closures_of_a_small_shop_are_still_found():
    """It sells on 8 open days in 10, never opens on Sundays, and has a week off."""
    values = (np.random.default_rng(3).random(200) < 0.8).astype(float)
    values[weekdays(200) == 6] = 0
    values[80:87] = 0
    closed = closed_periods(values, weekdays(200))
    assert closed[weekdays(200) == 6].mean() > 0.9
    assert closed[80:87].all()


def test_events_file():
    events = read_events(
        csv("""
        Event,Start,End
        Summer sale,2025-07-01,2025-07-03
        Summer sale,2026-07-01,
        CLOSED,2025-12-25,2025-12-26""")
    )
    assert events.names == ["Summer sale"]
    days = pd.date_range("2025-06-30", "2025-07-06")
    assert events.matrix(days, 1)[:, 0].tolist() == [0, 1, 1, 1, 0, 0, 0]
    assert events.matrix(pd.DatetimeIndex(["2025-07-06"]), 7)[0, 0] == pytest.approx(3 / 7)
    assert events.closed(pd.date_range("2025-12-24", periods=3)).tolist() == [False, True, True]


@pytest.mark.parametrize(
    ("text", "says"),
    [
        (b"name,when\nEid,2025-03-31\n", "columns event and start"),
        (b"event,start\nEid,2025-03-31\nSale,soon\n", "Line 3 .* no readable start"),
        (b"event,start,end\nEid,2025-03-31,2025-03-01\n", "Line 2 .* ends before"),
    ],
)
def test_events_files_with_mistakes(text, says):
    with pytest.raises(InputError, match=says):
        read_events(text)


def test_an_events_file_without_events():
    assert read_events(b"event,start,end\n").days == {}


def test_events_may_use_a_date_column():
    assert read_events(b"event,date\nFair,2025-03-31\n").names == ["Fair"]
