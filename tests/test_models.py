import numpy as np
import pandas as pd
import pytest
from conftest import to_sales, weekly_pattern

from demandcast import Events
from demandcast.backtest import make_task, wape
from demandcast.models import BASELINES, BLENDED, METHODS, forecast_all
from demandcast.series import WEEKLY


def task_for(values, horizon=28, events=None, **options):
    sales = to_sales(values, **options)
    return make_task(sales, len(values), horizon, events or Events())


def test_repeat_last_copies_the_week():
    assert METHODS["repeat_last"].run(task_for(np.arange(70), 10)).tolist() == [63, 64, 65, 66, 67, 68, 69, 63, 64, 65]


def test_recent_average_is_by_weekday():
    values = np.resize([1, 2, 3, 4, 5, 6, 7], 70)
    values[-7:] += 6  # one week out of six is higher
    assert METHODS["recent_average"].run(task_for(values, 7)).tolist() == [2, 3, 4, 5, 6, 7, 8]


def test_last_year_is_scaled_to_this_year():
    values = np.resize([1, 2, 3, 4, 5, 6, 7], 728).astype(float)
    values[500:] *= 2
    assert METHODS["last_year"].run(task_for(values, 7)) == pytest.approx([2, 4, 6, 8, 10, 12, 14])
    assert METHODS["last_year"].run(task_for(values[-400:])) is None


@pytest.mark.parametrize("key", [key for key in METHODS if key != "blend"])
def test_every_method_learns_a_plain_weekly_pattern(key):
    week = np.array([80, 85, 90, 100, 120, 160, 60], dtype=float)
    task = task_for(weekly_pattern(500, noise=0.02))
    assert wape(np.resize(week, 28), np.roll(METHODS[key].run(task), task.index[-1].day_of_week + 1)[:28]) < 0.08


def test_models_beat_averages_when_the_season_turns():
    days = pd.date_range("2023-01-02", periods=1080)
    season = 1 + 0.8 * np.sin(2 * np.pi * days.day_of_year.to_numpy() / 365.25)
    values = weekly_pattern(1080, seed=2) * season
    result = forecast_all(task_for(values[:1040], start="2023-01-02"))
    actual = values[1040:1068]
    assert wape(actual, result["calendar"]) < 0.75 * wape(actual, result["recent_average"])


def test_an_event_is_learned_and_applied():
    start = pd.Timestamp("2025-01-06")
    sale = [start + pd.Timedelta(days=d) for d in (60, 61, 62, 130, 131, 132, 210, 211, 212, 305, 306)]
    values = weekly_pattern(300, noise=0.03)
    for day in sale[:9]:
        values[(day - start).days] *= 2
    events = Events({"Sale": pd.DatetimeIndex(sale)})
    with_it = METHODS["calendar"].run(task_for(values, 14, events))
    without = METHODS["calendar"].run(task_for(values, 14))
    lift = with_it / without
    assert lift[5:7] == pytest.approx([2, 2], rel=0.2)
    assert np.delete(lift, [5, 6]) == pytest.approx(np.ones(12), rel=0.1)


def test_an_event_without_a_past_changes_nothing():
    values = weekly_pattern(200)
    events = Events({"First fair": pd.date_range("2025-07-26", periods=3)})
    seen, unseen = forecast_all(task_for(values, 14, events)), forecast_all(task_for(values, 14))
    for key in METHODS:
        if key in seen:
            assert seen[key] == pytest.approx(unseen[key])


def test_shut_days_are_forecast_as_zero_by_every_method():
    values = weekly_pattern(200)
    values[np.arange(200) % 7 == 6] = 0
    holiday = pd.Timestamp("2025-01-06") + pd.Timedelta(days=202)
    result = forecast_all(task_for(values, 14, Events({"closed": pd.DatetimeIndex([holiday])})))
    for forecast in result.values():
        weekday = np.arange(200, 214) % 7
        assert (forecast[weekday == 6] == 0).all()
        assert forecast[2] == 0
        assert (np.delete(forecast, [2, *np.flatnonzero(weekday == 6)]) > 0).all()


def test_a_past_closure_does_not_drag_the_forecast_down():
    whole = weekly_pattern(200, noise=0.03)
    shut = whole.copy()
    shut[185:195] = 0
    for key in ("repeat_last", "recent_average", "smoothing", "calendar"):
        a, b = METHODS[key].run(task_for(whole)), METHODS[key].run(task_for(shut))
        assert b.sum() == pytest.approx(a.sum(), rel=0.08), key


def test_forecasts_are_finite_and_never_negative():
    falling = np.maximum(weekly_pattern(200) * np.linspace(1, 0.02, 200) - 5, -3)
    for forecast in forecast_all(task_for(falling)).values():
        assert np.isfinite(forecast).all()
        assert (forecast >= 0).all()


def test_nothing_sold_means_nothing_forecast():
    for forecast in forecast_all(task_for(np.zeros(200))).values():
        assert (forecast == 0).all()


def test_a_scale_change_only_scales_the_forecast():
    values = weekly_pattern(300)
    small, large = forecast_all(task_for(values)), forecast_all(task_for(values * 1000))
    for key in METHODS:
        if key in small:
            assert large[key] == pytest.approx(small[key] * 1000, rel=0.02), key


def test_one_freak_day_hardly_moves_the_steady_forecast():
    values = weekly_pattern(300)
    freak = values.copy()
    freak[-10] *= 12
    calm, moved = forecast_all(task_for(values)), forecast_all(task_for(freak))
    assert moved["steady"].sum() == pytest.approx(calm["steady"].sum(), rel=0.05)
    assert moved["recent_average"].sum() > 1.2 * calm["recent_average"].sum()


def test_ordinary_busy_days_are_not_held_back():
    values = np.tile([10.0, 10, 10, 10, 20, 60, 45], 40)  # a shop that earns its money at the weekend
    assert (task_for(values).capped == values).all()


def test_the_blend_is_the_average_of_the_models():
    result = forecast_all(task_for(weekly_pattern(300)))
    parts = [result[key] for key in BLENDED]
    assert result["blend"] == pytest.approx(np.mean(parts, axis=0))
    assert set(forecast_all(task_for(weekly_pattern(300)), ["blend"])) == {"blend"}


def test_weekly_series():
    values = 100 + 20 * np.sin(np.arange(150) / 52 * 2 * np.pi)
    result = forecast_all(task_for(values, 8, frequency=WEEKLY))
    assert set(BASELINES) <= set(result)
    assert "calendar" in result
    assert "boosting" in result
