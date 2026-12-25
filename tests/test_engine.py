import numpy as np
import pandas as pd
import pytest
from conftest import to_sales, weekly_pattern

from demandcast import Events, forecast_products, forecast_sales
from demandcast.engine import backtest_table, errors_by_week_ahead
from demandcast.errors import InputError
from demandcast.intervals import Ranges
from demandcast.models import METHODS
from demandcast.series import closed_periods


def test_the_sample_forecast_sees_december_coming(homeware):
    before = homeware.sales.values.iloc[-28:].sum()
    assert homeware.horizon == 28
    assert homeware.total > 1.4 * before
    assert homeware.table["forecast"].sum() == pytest.approx(homeware.total)


def test_the_range_contains_the_forecast(homeware):
    table = homeware.table
    assert (table["low"] <= table["forecast"]).all()
    assert (table["forecast"] <= table["high"]).all()
    assert homeware.total_low < homeware.total < homeware.total_high
    assert (table["low"] >= 0).all()


def test_sundays_are_shut_in_the_sample(homeware):
    sundays = homeware.table[homeware.table.index.day_of_week == 6]
    assert homeware.closed_weekdays == [6]
    assert (sundays[["forecast", "low", "high"]] == 0).all().all()
    assert not sundays["open"].any()


def test_a_wider_range_for_more_certainty():
    sales = to_sales(weekly_pattern(200))
    narrow, wide = forecast_sales(sales, 7, level=0.6), forecast_sales(sales, 7, level=0.95)
    assert (wide.table["high"] > narrow.table["high"]).all()
    assert wide.total_high > narrow.total_high


def test_ranges_hold_about_as_often_as_they_say():
    """On steady noise, an 80% range should hold for close to 80% of days that it never saw."""
    held = []
    for seed in range(6):
        values = weekly_pattern(270, seed=seed, noise=0.2)
        table = forecast_sales(to_sales(values[:242])).table
        held.append(((values[242:] >= table["low"]) & (values[242:] <= table["high"])).mean())
    assert 0.7 < np.mean(held) < 0.9


def test_pure_noise_is_left_to_a_simple_method():
    rng = np.random.default_rng(11)
    result = forecast_sales(to_sales(100 * rng.gamma(4, 0.25, 400)))
    actual_level = result.table["forecast"].mean()
    assert actual_level == pytest.approx(100, rel=0.2)
    assert result.choice.key != "repeat_last"


def test_cautions(cafe, homeware):
    assert "less than a year" in cafe.notes[0].text
    assert homeware.notes == []
    fair = Events({"Fair": pd.DatetimeIndex([cafe.table.index[3]])})
    doubled = np.concatenate([weekly_pattern(364), weekly_pattern(200) * 3])
    texts = " ".join(note.text for note in forecast_sales(to_sales(doubled, "2025-01-06"), 7).notes)
    assert "fewer than two years" in texts
    assert "more than doubled" in texts
    late = Events({"Fair": pd.date_range("2025-07-26", periods=1)})
    texts = " ".join(note.text for note in forecast_sales(to_sales(weekly_pattern(200)), 7, late).notes)
    assert '"Fair" falls in the forecast but has never happened' in texts
    assert fair.names == ["Fair"]


def test_a_product_nobody_buys_any_more():
    values = np.concatenate([weekly_pattern(150), np.zeros(100)])
    result = forecast_sales(to_sales(values), 7)
    assert result.total == result.total_high == 0
    assert "Nothing was sold" in " ".join(note.text for note in result.notes)


def test_a_product_dropped_last_month_is_not_brought_back():
    values = weekly_pattern(300)
    values[-45:] = 0
    result = forecast_sales(to_sales(values), 28)
    assert not closed_periods(values, np.arange(300) % 7)[-45:].any()
    assert result.total < 0.02 * values[:-45].sum() / 255 * 28


@pytest.mark.parametrize(("options", "says"), [({"horizon": 0}, "1 to 90 days"), ({"horizon": 91}, "1 to 90 days"),
                                                ({"level": 1.0}, "50 to 99 percent")])  # fmt: skip
def test_options_out_of_bounds(options, says):
    with pytest.raises(InputError, match=says):
        forecast_sales(to_sales(weekly_pattern(200)), **options)


def test_weekly_forecast(weekly):
    assert weekly.sales.frequency.unit == "week"
    assert weekly.horizon == 8
    assert weekly.check is not None
    assert weekly.table.index[0] - weekly.sales.values.index[-1] == pd.Timedelta(days=7)


def test_products_are_forecast_one_by_one(sample_orders):
    found = forecast_products(sample_orders, 2, horizon=14)
    assert list(found.done) == ["Stoneware mug", "Linen tea towel"]
    assert all(item.sales.measure == "units" and item.horizon == 14 for item in found.done.values())
    assert found.skipped == {}


def test_products_that_cannot_be_tested_are_listed(sample_orders):
    lines = sample_orders.lines
    newest = lines["date"] > lines["date"].max() - pd.Timedelta(days=40)
    short = type(sample_orders)(lines[newest], sample_orders.columns, 0)
    found = forecast_products(short, 1)
    assert found.done == {}
    assert "I need" in next(iter(found.skipped.values()))


def test_the_table_of_methods(homeware):
    table = backtest_table(homeware)
    assert table["error"].is_monotonic_increasing
    assert table["chosen"].sum() == 1
    assert len(table) == len(METHODS) == 8


def test_errors_by_week_ahead(homeware):
    weeks = errors_by_week_ahead(homeware.check, 7)
    assert len(weeks) == 4
    assert homeware.check.wape == pytest.approx(weeks.mean(), rel=0.15)


def test_a_range_without_anything_to_learn_from():
    ranges = Ranges(low=-0.2, high=0.3, total=0.1, level=0.8)
    low, high = ranges.around(np.array([0.0, 100.0]))
    assert low.tolist() == [0, 80]
    assert high.tolist() == [0, 130]
    assert ranges.around_total(np.array([0.0, 100.0])) == pytest.approx((90, 110))
