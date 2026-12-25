"""Forecasting the past, to see how good each method would have been.

Three things keep the numbers honest:

1. A backtest cuts the series at an origin and hands the methods only what came before it.
2. A method is chosen from backtests that were already over at the moment of choosing.
3. The accuracy that is reported comes from replaying that whole routine (choosing, then
   forecasting) at several later origins, so it isn't measured on the data that picked the winner.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .errors import NotEnoughHistory
from .events import Events
from .models import BASELINES, DEFAULT, METHODS, MODELS, Task, forecast_all
from .series import Frequency, Sales

RECENT_FOLDS = 10  # backtests from the last weeks that count when choosing a method
YEAR_AGO_FOLDS = (2, 1, 0, -1)  # and ones from a year ago, in steps before the same date
CHECK_FOLDS = 8  # replays used to report accuracy
MIN_FOLDS = 4
MARGIN = 0.05  # another method must beat the default by this much. Backtests are few, and small leads are mostly luck.
SLIM_MARGIN = 0.03  # without a default, a model must beat the best baseline by this much to be worth the trouble


@dataclass
class Backtests:
    """Forecasts of every method at every origin, next to what then happened. Origins run from old to new."""

    origins: np.ndarray
    actual: np.ndarray
    forecasts: dict[str, np.ndarray]
    open: np.ndarray
    dates: list[pd.DatetimeIndex]

    @property
    def horizon(self) -> int:
        return self.actual.shape[1]

    def available(self, folds: np.ndarray) -> list[str]:
        return [key for key, rows in self.forecasts.items() if np.isfinite(rows[folds]).all()]


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Weighted absolute percentage error: all the misses added up, as a share of all the sales."""
    total = np.abs(actual).sum()
    return float(np.abs(actual - forecast).sum() / total) if total > 0 else float("nan")


def make_task(sales: Sales, end: int, horizon: int, events: Events) -> Task:
    """The forecasting task as it stood after ``end`` periods."""
    index = pd.DatetimeIndex(sales.values.index)
    days = pd.Timedelta(days=sales.frequency.days)
    future = pd.date_range(index[end - 1] + days, periods=horizon, freq=days)
    return Task(sales.values.to_numpy()[:end].copy(), index[:end], future, sales.frequency, events)


def plan_origins(count: int, horizon: int, frequency: Frequency) -> np.ndarray:
    """Where to cut the series, oldest first. Raises if that leaves too few backtests."""
    step, first = frequency.step, frequency.min_train
    wait = -(-horizon // step)  # origins that pass before a backtest is over
    recent = count - horizon - step * np.arange(CHECK_FOLDS + wait - 1 + RECENT_FOLDS)
    recent = recent[recent >= first]
    if len(recent) >= MIN_FOLDS:
        moments = [count, *recent[:CHECK_FOLDS]]
        year_ago = [moment - frequency.year - step * back for moment in moments for back in YEAR_AGO_FOLDS]
        return np.unique([*recent, *(origin for origin in year_ago if origin >= first)])
    unit, need = frequency.unit, first + horizon + step * (MIN_FOLDS - 1)
    longest = count - first - step * (MIN_FOLDS - 1)
    shortest = 7 if frequency.days == 1 else 2
    message = (
        f"There are {count} {unit}s of sales. To test a forecast of {horizon} {unit}s I need {need}, "
        "and I won't give one that I can't test."
    )
    if longest >= shortest:
        message += f" With this file I can forecast up to {longest} {unit}s ahead: use --horizon {longest}."
    else:
        message += f" Come back in {first + shortest + step * (MIN_FOLDS - 1) - count} {unit}s for a short forecast."
    raise NotEnoughHistory(message)


def _run_one(task: Task, keys: list[str]) -> tuple[Task, dict[str, np.ndarray]]:
    return task, forecast_all(task, keys)


def run_backtests(
    sales: Sales, horizon: int, events: Events, keys: list[str] | None = None, jobs: int = 1
) -> Backtests:
    origins = plan_origins(len(sales.values), horizon, sales.frequency)
    keys = keys or list(METHODS)
    values = sales.values.to_numpy()
    actual = np.stack([values[origin : origin + horizon] for origin in origins])
    forecasts = {key: np.full(actual.shape, np.nan) for key in keys}
    opened, dates = np.ones(actual.shape, dtype=bool), []
    tasks = [make_task(sales, int(origin), horizon, events) for origin in origins]
    for row, (task, results) in enumerate(Parallel(n_jobs=jobs)(delayed(_run_one)(task, keys) for task in tasks)):
        opened[row] = task.open
        dates.append(task.future)
        for key, result in results.items():
            forecasts[key][row] = result
    return Backtests(origins, actual, forecasts, opened, dates)


@dataclass(frozen=True)
class Choice:
    """The method picked, and how each one did on the backtests it was picked from."""

    key: str
    scores: dict[str, float]
    best_baseline: str
    best_model: str | None

    @property
    def is_baseline(self) -> bool:
        return METHODS[self.key].baseline


def choose(tests: Backtests, folds: np.ndarray, moment: int, frequency: Frequency) -> Choice:
    """Keep the default unless another method did clearly better.

    Backtests from a year ago count for half of the score where there are any. They are few, but
    they are the ones that looked like the weeks ahead.
    """
    year_ago = tests.origins[folds] <= moment - frequency.year + frequency.step
    groups = [folds[~year_ago], folds[year_ago]] if 0 < year_ago.sum() < len(folds) else [folds]
    scores = {
        key: float(np.mean([wape(tests.actual[group], tests.forecasts[key][group]) for group in groups]))
        for key in tests.available(folds)
    }
    ranked = sorted(scores, key=lambda key: (np.nan_to_num(scores[key], nan=np.inf), list(METHODS).index(key)))
    baseline = next(key for key in ranked if key in BASELINES)
    model = next((key for key in ranked if key in MODELS), None)
    if DEFAULT in scores and np.isfinite(scores[DEFAULT]):
        first = ranked[0]
        return Choice(first if scores[first] < (1 - MARGIN) * scores[DEFAULT] else DEFAULT, scores, baseline, model)
    wins = model is not None and scores[model] < (1 - SLIM_MARGIN) * scores[baseline]
    return Choice(model if wins and model else baseline, scores, baseline, model)


@dataclass
class Check:
    """A replay of the whole routine at origins that had enough finished backtests behind them."""

    folds: np.ndarray
    chosen: list[str]
    forecast: np.ndarray
    low: np.ndarray
    high: np.ndarray
    total_low: np.ndarray
    total_high: np.ndarray
    actual: np.ndarray
    open: np.ndarray
    reference: np.ndarray
    scores: dict[str, float] = field(default_factory=dict)

    @property
    def wape(self) -> float:
        return wape(self.actual, self.forecast)

    @property
    def reference_wape(self) -> float:
        return wape(self.actual, self.reference)

    @property
    def total_error(self) -> float:
        """The typical miss on the total of the whole period."""
        return wape(self.actual.sum(axis=1), self.forecast.sum(axis=1))

    @property
    def coverage(self) -> float:
        inside = (self.actual >= self.low) & (self.actual <= self.high)
        return float(inside[self.open].mean())

    @property
    def total_coverage(self) -> float:
        total = self.actual.sum(axis=1)
        return float(((total >= self.total_low) & (total <= self.total_high)).mean())


def folds_for(tests: Backtests, moment: int, frequency: Frequency) -> np.ndarray:
    """The backtests to choose from at ``moment``: the newest that were over by then, and those from a year before.

    The ones from a year ago matter when the season is about to turn. In a quiet autumn a plain
    average looks as good as anything, and it would miss December.
    """
    over = np.flatnonzero(tests.origins + tests.horizon <= moment)
    year_ago = [moment - frequency.year - frequency.step * back for back in YEAR_AGO_FOLDS]
    return np.union1d(over[-RECENT_FOLDS:], over[np.isin(tests.origins[over], year_ago)])


def replay(tests: Backtests, frequency: Frequency, level: float) -> Check | None:
    """Do at each late origin what the tool does today. None if there is too little history for that."""
    from .intervals import Ranges

    rows = []
    for fold in range(max(0, len(tests.origins) - CHECK_FOLDS), len(tests.origins)):
        past = folds_for(tests, int(tests.origins[fold]), frequency)
        if len(past) < MIN_FOLDS:
            continue
        key = choose(tests, past, int(tests.origins[fold]), frequency).key
        forecast = tests.forecasts[key][fold]
        ranges = Ranges.learn(tests, past, key, frequency, level)
        low, high = ranges.around(forecast)
        rows.append((fold, key, forecast, low, high, *ranges.around_total(forecast)))
    if not rows:
        return None
    folds, chosen, forecast, low, high, total_low, total_high = zip(*rows, strict=True)
    picked = np.array(folds)
    actual = tests.actual[picked]
    return Check(
        folds=picked,
        chosen=list(chosen),
        forecast=np.stack(forecast),
        low=np.stack(low),
        high=np.stack(high),
        total_low=np.array(total_low),
        total_high=np.array(total_high),
        actual=actual,
        open=tests.open[picked],
        reference=tests.forecasts["repeat_last"][picked],
        scores={key: wape(actual, tests.forecasts[key][picked]) for key in tests.available(picked)},
    )
