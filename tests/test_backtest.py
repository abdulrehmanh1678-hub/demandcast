"""The promises about honesty: no peeking, no picking on the test data, no untested forecasts."""

import numpy as np
import pytest
from conftest import to_sales, weekly_pattern

from demandcast import Events, forecast_sales
from demandcast.backtest import (
    MIN_FOLDS,
    Backtests,
    choose,
    folds_for,
    make_task,
    plan_origins,
    replay,
    run_backtests,
    wape,
)
from demandcast.errors import NotEnoughHistory
from demandcast.models import METHODS, forecast_all
from demandcast.series import DAILY, WEEKLY


def test_wape():
    assert wape(np.array([100, 0, 50]), np.array([90, 10, 50])) == pytest.approx(20 / 150)
    assert np.isnan(wape(np.zeros(3), np.ones(3)))


@pytest.mark.parametrize("key", list(METHODS))
def test_no_method_can_see_past_its_origin(key):
    values = weekly_pattern(480, seed=4)
    poisoned = values.copy()
    poisoned[450:] = 1e9
    clean = forecast_all(make_task(to_sales(values), 450, 28, Events()), [key])
    dirty = forecast_all(make_task(to_sales(poisoned), 450, 28, Events()), [key])
    assert clean[key].tolist() == dirty[key].tolist()


def test_a_task_holds_a_copy_of_the_past_only():
    sales = to_sales(np.arange(100))
    task = make_task(sales, 60, 7, Events())
    assert len(task.values) == len(task.index) == 60
    assert task.future[0] == sales.values.index[60]
    task.values[:] = -1
    assert sales.values.iloc[0] == 0


def test_the_past_forecasts_do_not_change_when_the_newest_sales_do():
    """Replays at old dates must come out the same whatever happened later."""
    values = weekly_pattern(300, seed=5)
    changed = values.copy()
    changed[-7:] *= 3
    first = run_backtests(to_sales(values), 14, Events(), ["recent_average", "smoothing"])
    second = run_backtests(to_sales(changed), 14, Events(), ["recent_average", "smoothing"])
    for key in first.forecasts:
        assert first.forecasts[key].tolist() == second.forecasts[key].tolist()


@pytest.mark.parametrize(("frequency", "horizon", "count"), [(DAILY, 28, 1000), (DAILY, 10, 500), (WEEKLY, 8, 160)])
def test_a_choice_uses_only_backtests_that_were_over(frequency, horizon, count):
    origins = plan_origins(count, horizon, frequency)
    tests = Backtests(origins, np.zeros((len(origins), horizon)), {}, np.ones((len(origins), horizon), bool), [])
    for moment in [*origins[-8:], count]:
        folds = folds_for(tests, int(moment), frequency)
        assert (origins[folds] + horizon <= moment).all()
        assert (origins[folds] <= moment - frequency.year + frequency.step).sum() == 4
        assert len(folds) == 14


def fake_tests(errors: dict[str, float], folds: int = 6, horizon: int = 7) -> Backtests:
    actual = np.full((folds, horizon), 100.0)
    forecasts = {key: actual * (1 + error) for key, error in errors.items()}
    origins = 100 + 7 * np.arange(folds)
    return Backtests(origins, actual, forecasts, np.ones(actual.shape, dtype=bool), [])


def pick(tests: Backtests):
    return choose(tests, np.arange(len(tests.origins)), 200, DAILY)


def test_a_model_has_to_beat_the_best_baseline_clearly():
    close = {"repeat_last": 0.3, "recent_average": 0.200, "smoothing": 0.197}
    assert pick(fake_tests(close)).key == "recent_average"
    assert pick(fake_tests(close | {"smoothing": 0.18})).key == "smoothing"


def test_the_steady_method_stays_unless_another_is_clearly_better():
    close = {"recent_average": 0.195, "steady": 0.200, "calendar": 0.192}
    assert pick(fake_tests(close)).key == "steady"
    assert pick(fake_tests(close | {"calendar": 0.17})).key == "calendar"
    assert pick(fake_tests(close | {"recent_average": 0.17})).key == "recent_average"


def test_the_choice_keeps_all_the_scores():
    choice = pick(fake_tests({"repeat_last": 0.3, "recent_average": 0.2, "calendar": 0.1}))
    assert choice.scores == pytest.approx({"repeat_last": 0.3, "recent_average": 0.2, "calendar": 0.1})
    assert (choice.best_baseline, choice.best_model, choice.is_baseline) == ("recent_average", "calendar", False)


def test_a_method_that_could_not_run_everywhere_is_not_chosen():
    tests = fake_tests({"recent_average": 0.2, "calendar": 0.1})
    tests.forecasts["calendar"][0] = np.nan
    assert pick(tests).key == "recent_average"


def test_backtests_from_a_year_ago_count_for_half():
    tests = fake_tests({"recent_average": 0.1, "calendar": 0.15}, folds=6)
    tests.origins[:] = [100, 107, 450, 457, 464, 471]
    tests.forecasts["recent_average"][:2] = 40.0  # last year, the average missed the season
    choice = choose(tests, np.arange(6), 471, DAILY)
    assert choice.scores["recent_average"] == pytest.approx((0.6 + 0.1) / 2)
    assert choice.key == "calendar"


def test_the_replay_never_scores_a_choice_on_the_data_that_made_it():
    tests = fake_tests({"repeat_last": 0.3, "recent_average": 0.2, "calendar": 0.1}, folds=12)
    # The calendar model turns useless at the last origin. Only a peeking tool would know.
    tests.forecasts["calendar"][-1] = 0.0
    tests.dates = [None] * 12
    check = replay(tests, DAILY, 0.8)
    assert check.chosen[-1] == "calendar"
    assert check.wape > 0.1
    assert len(check.folds) == 8


def test_too_little_history_is_refused_with_the_way_out():
    with pytest.raises(NotEnoughHistory, match=r"There are 90 days.*need 105.*--horizon 13"):
        forecast_sales(to_sales(weekly_pattern(90)))
    with pytest.raises(NotEnoughHistory, match=r"Come back in 24 days"):
        forecast_sales(to_sales(weekly_pattern(60)))
    with pytest.raises(NotEnoughHistory, match=r"30 weeks of sales"):
        plan_origins(30, 8, WEEKLY)


def test_the_suggested_horizon_works():
    result = forecast_sales(to_sales(weekly_pattern(90)), 13)
    assert len(result.tests.origins) == MIN_FOLDS
    assert result.check is None


def test_processes_do_not_change_the_result():
    sales = to_sales(weekly_pattern(200))
    alone, shared = forecast_sales(sales, 7), forecast_sales(sales, 7, jobs=2)
    assert alone.table["forecast"].tolist() == pytest.approx(shared.table["forecast"].tolist())
