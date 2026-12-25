"""The forecasting methods: three simple baselines, a careful default, three models and their average.

Every method gets a :class:`Task` and returns one number for each future period. A task holds
the past up to the moment of forecasting and nothing after it, so no method can peek.
"""

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .events import Events
from .series import Frequency, closed_periods, closed_weekdays

PEAK = 3.0  # a value below this many times the usual level is never taken for a one-off peak


@dataclass
class Task:
    """What is known when a forecast is made."""

    values: np.ndarray
    index: pd.DatetimeIndex
    future: pd.DatetimeIndex
    frequency: Frequency
    events: Events

    @property
    def horizon(self) -> int:
        return len(self.future)

    @property
    def daily(self) -> bool:
        return self.frequency.season == 7

    @cached_property
    def closed_weekdays(self) -> set[int]:
        return closed_weekdays(self.values, self.index.day_of_week.to_numpy()) if self.daily else set()

    @cached_property
    def usable(self) -> np.ndarray:
        """Past periods that say something about demand, so not the days when the shop was shut."""
        if not self.daily:
            return np.ones(len(self.values), dtype=bool)
        weekday = self.index.day_of_week.to_numpy()
        shut = closed_periods(self.values, weekday) | np.isin(weekday, list(self.closed_weekdays))
        return ~(shut | self.events.closed(self.index))

    @cached_property
    def open(self) -> np.ndarray:
        """Future periods in which the shop will be open."""
        if not self.daily:
            return np.ones(self.horizon, dtype=bool)
        shut = np.isin(self.future.day_of_week.to_numpy(), list(self.closed_weekdays))
        return ~(shut | self.events.closed(self.future))

    @cached_property
    def filled(self) -> np.ndarray:
        """The past with each shut day replaced by the same weekday before it (or after it, at the start)."""
        season = self.frequency.season
        out = np.maximum(self.values, 0.0)
        if self.usable.all():
            return out
        for offset in range(season):
            column, keep = out[offset::season].copy(), self.usable[offset::season]
            if not keep.any():
                continue
            last = np.where(keep, np.arange(len(column)), -1)
            last = np.maximum.accumulate(last)
            last[last < 0] = np.flatnonzero(keep)[0]
            out[offset::season] = column[last]
        return out

    @cached_property
    def capped(self) -> np.ndarray:
        """The past without its one-off peaks, for methods that carry the recent level forward.

        A Black Friday, or one customer who bought ten sofas, says little about the weeks after it. A value counts
        as a peak when it stands out from the weeks around it by much more than this shop's busy days usually do.
        """
        sales, reach = pd.Series(self.filled), 2 * self.frequency.season if self.daily else 6
        around = sales.rolling(2 * reach + 1, center=True, min_periods=reach)
        usual = np.maximum(around.median(), around.mean() / 2).to_numpy()
        ratio = np.divide(self.filled, usual, out=np.ones(len(sales)), where=usual > 0)
        limit = max(PEAK, 1.5 * float(np.quantile(ratio, 0.95)))
        return np.where(ratio > limit, limit * usual, self.filled)

    @cached_property
    def event_columns(self) -> tuple[np.ndarray, np.ndarray]:
        """Events in the past and the future, leaving out any that never happened on a usable day."""
        past = self.events.matrix(self.index, self.frequency.days)
        seen = (past[self.usable] > 0).any(axis=0) if len(past) else np.zeros(past.shape[1], dtype=bool)
        return past[:, seen], self.events.matrix(self.future, self.frequency.days)[:, seen]


# Baselines -----------------------------------------------------------------------------


def repeat_last(task: Task) -> np.ndarray:
    """The last week again (or, by the week, the last value again)."""
    season = task.frequency.season
    return np.resize(task.filled[-season:], task.horizon)


def recent_average(task: Task) -> np.ndarray:
    """For each weekday, its average over the last six weeks (by the week, the last eight weeks)."""
    return _average_round(task, task.filled)


def _average_round(task: Task, history: np.ndarray) -> np.ndarray:
    season = task.frequency.season
    rounds = 6 if task.daily else task.frequency.level
    return np.resize(history[-season * rounds :].reshape(-1, season).mean(axis=0), task.horizon)


def last_year_scaled(task: Task) -> np.ndarray | None:
    """The same days last year, scaled by how the last eight weeks compare with theirs."""
    year, window = task.frequency.year, 56 // task.frequency.days
    if len(task.values) < year + window:
        return None
    now, then = task.filled[-window:].sum(), task.filled[-year - window : -year].sum()
    if then <= 0:
        return None
    return np.resize(task.filled[-year:], task.horizon) * now / then


# Models --------------------------------------------------------------------------------


def exponential_smoothing(task: Task) -> np.ndarray | None:
    """Holt-Winters: a level, a fading trend and a weekly pattern, each following recent sales."""
    return _smooth(task, task.filled)


def steady_level(task: Task) -> np.ndarray | None:
    """The average of two ways to carry the recent level forward, neither of which gets to see one-off peaks.

    It has no idea of seasons or events. On real orders it was off by less than any other method, because it has
    little to get wrong, so it is what the tool uses unless something else has done clearly better.
    """
    return (_average_round(task, task.capped) + _smooth(task, task.capped)) / 2


def _smooth(task: Task, sales: np.ndarray) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    keep = ~np.isin(task.index.day_of_week.to_numpy(), list(task.closed_weekdays))
    history = sales[keep][-(365 if task.daily else 156) :]  # older sales barely move it, and cost time
    season = 7 - len(task.closed_weekdays) if task.daily else 0
    if history.max() <= 0:
        return np.zeros(task.horizon)
    scale = history.mean()
    pattern = {"seasonal": "add", "seasonal_periods": season} if season > 1 else {}
    if pattern and history.min() > 0.05 * scale:
        pattern["seasonal"] = "mul"
    model = ExponentialSmoothing(
        history / scale, trend="add", damped_trend=True, initialization_method="estimated", **pattern
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        steps = np.asarray(model.fit().forecast(task.horizon)) * scale
    out = np.zeros(task.horizon)
    trades = ~np.isin(task.future.day_of_week.to_numpy(), list(task.closed_weekdays))
    out[trades] = steps[: trades.sum()]
    return out


def _calendar(index: pd.DatetimeIndex, task: Task, yearly_terms: int) -> np.ndarray:
    columns = [np.asarray((index - task.index[0]).days, dtype=float) / 365.25]
    if task.daily:
        weekday, of_month = index.day_of_week.to_numpy(), index.day.to_numpy()
        columns += [weekday == day for day in range(7)]
        columns += [of_month <= 3, of_month >= 28]
    angle = 2 * np.pi * index.day_of_year.to_numpy() / 365.25
    for term in range(1, yearly_terms + 1):
        columns += [np.sin(term * angle), np.cos(term * angle)]
    return np.column_stack(columns).astype(float)


def calendar_regression(task: Task) -> np.ndarray | None:
    """A Poisson regression on the calendar: trend, weekday, start and end of month, time of year, events.

    Effects multiply, as they do in a shop: a sale that adds a third adds more on a Saturday.
    """
    from sklearn.linear_model import PoissonRegressor

    use = task.usable
    level = task.filled.mean()
    if level <= 0 or use.sum() < 14:
        return np.zeros(task.horizon) if level <= 0 else None
    years = len(task.values) * task.frequency.days / 365.25
    terms = 6 if years >= 2 else 3 if years >= 1.1 else 0
    past, future = _calendar(task.index, task, terms), _calendar(task.future, task, terms)
    events_past, events_future = task.event_columns
    past, future = np.hstack([past, events_past]), np.hstack([future, events_future])

    age = np.arange(len(use))[::-1] * task.frequency.days
    weight = 0.5 ** (age / 365.0)
    model = PoissonRegressor(alpha=1e-3, solver="newton-cholesky", max_iter=200)
    target = np.maximum(task.values, 0.0) / level
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(past[use], target[use], sample_weight=weight[use])

    # The regression describes the whole past. Move it part of the way to where sales are now.
    lately = np.flatnonzero(use)[-task.frequency.level :]
    fitted = model.predict(past[lately]).sum()
    shift = np.sqrt(target[lately].sum() / fitted) if fitted > 0 else 1.0
    return model.predict(future) * level * np.clip(shift, 0.5, 2.0)


def _boosting_rows(task: Task, origins: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features for forecasting ``steps`` periods after each origin, from sales before the origin only.

    Returns the features, the period each row is about, and the level its target is divided by.
    """
    spacing, sales, count = task.frequency, task.filled, len(task.filled)
    running = np.concatenate([[0.0], np.cumsum(sales)])

    def mean(end: np.ndarray, width: int) -> np.ndarray:
        start = np.maximum(end - width, 0)
        return (running[end] - running[start]) / np.maximum(end - start, 1)

    origin, step = (grid.ravel() for grid in np.meshgrid(origins, steps, indexing="ij"))
    target = origin + step
    level = mean(origin, spacing.level)
    safe = np.where(level > 0, level, 1.0)
    # The latest same weekday that is before the origin.
    same = target - spacing.season * (step // spacing.season + 1)
    lags = np.stack(
        [np.where(same - spacing.season * k >= 0, sales[same - spacing.season * k], np.nan) for k in range(8)]
    )

    # How the time around the target compared with the time around the origin, a year ago.
    year_origin, year_target = origin - spacing.year, target - spacing.year
    width = 7 // spacing.days
    known = (year_origin >= spacing.level) & (year_target + width // 2 + 1 <= origin)
    then = mean(np.clip(year_origin, 0, count), spacing.level)
    around = mean(np.clip(year_target + width // 2 + 1, 0, count), width)
    last_year = np.where(known & (then > 0), around / np.where(then > 0, then, 1.0), np.nan)

    dates = pd.DatetimeIndex(task.index.append(task.future))[target]
    past_events, future_events = task.event_columns
    columns = [
        step,
        mean(origin, spacing.level // 4) / safe,
        mean(origin, spacing.level * 3) / safe,
        last_year,
        np.nanmean(lags[:4], axis=0) / safe,
        np.nanmean(lags, axis=0) / safe,
        lags[0] / safe,
        dates.day_of_week.to_numpy() if task.daily else np.zeros(len(target)),
        dates.day.to_numpy(),
        *np.vstack([past_events, future_events])[target].T,
    ]
    return np.column_stack(columns).astype(float), target, level


def gradient_boosting(task: Task) -> np.ndarray | None:
    """Boosted decision trees that learn from many past moments what happened in the weeks after each."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    count, horizon, spacing = len(task.values), task.horizon, task.frequency
    first = spacing.level
    # Each origin's whole target window must lie in the past.
    origins = np.arange(count - horizon, first - 1, -1 if spacing.days == 7 else -3)[:260]
    if len(origins) < 5:
        return None
    if task.filled[-spacing.level :].sum() <= 0:
        return np.zeros(horizon)
    steps = np.arange(horizon)
    rows, target, level = _boosting_rows(task, origins, steps)
    keep = task.usable[target] & (level > 0)
    if keep.sum() < 60:
        return None
    model = HistGradientBoostingRegressor(
        loss="poisson", max_iter=120, learning_rate=0.06, max_leaf_nodes=12, min_samples_leaf=25, l2_regularization=5.0,
        early_stopping=False, random_state=0,
    )  # fmt: skip
    ratio = np.maximum(task.values[target[keep]], 0.0) / level[keep]
    # Last year is unknown on every row of a young shop, and some versions of scikit-learn can't take an empty column.
    known = np.isfinite(rows[keep]).any(axis=0)
    model.fit(rows[keep][:, known], np.minimum(ratio, 20.0))
    ahead, _, now = _boosting_rows(task, np.array([count]), steps)
    return model.predict(ahead[:, known]) * now


@dataclass(frozen=True)
class Method:
    """A way to forecast, with the name and the explanation that people get to read."""

    key: str
    label: str
    says: str
    run: Callable[[Task], np.ndarray | None] | None
    baseline: bool = False


METHODS: dict[str, Method] = {
    method.key: method
    for method in (
        Method("repeat_last", "Repeat last week", "copies the last week forward", repeat_last, baseline=True),
        Method("recent_average", "Recent average", "averages each weekday over the last few weeks",
               recent_average, baseline=True),
        Method("last_year", "Last year, scaled", "takes the same days last year, scaled to how sales run now",
               last_year_scaled, baseline=True),
        Method("steady", "Steady level",
               "averages the last weeks with exponential smoothing, and holds back one-off peaks", steady_level),
        Method("smoothing", "Exponential smoothing", "follows the recent level, trend and weekly pattern",
               exponential_smoothing),
        Method("calendar", "Calendar regression", "learns the effect of weekdays, the time of year and your events",
               calendar_regression),
        Method("boosting", "Gradient boosting", "learns from many past moments what sales did next", gradient_boosting),
        Method("blend", "Average of the models",
               "combines smoothing, calendar and trees, so their misses partly cancel out", None),
    )
}  # fmt: skip
BASELINES = [key for key, method in METHODS.items() if method.baseline]
MODELS = [key for key, method in METHODS.items() if not method.baseline]
DEFAULT = "steady"
BLENDED = ["smoothing", "calendar", "boosting"]


def forecast_all(task: Task, keys: list[str] | None = None) -> dict[str, np.ndarray]:
    """Run the methods. One that can't work with this much history is left out of the result."""
    keys = list(METHODS) if keys is None else keys
    wanted = [key for key in METHODS if key in keys or ("blend" in keys and key in BLENDED)]
    out: dict[str, np.ndarray] = {}
    for key in wanted:
        method = METHODS[key]
        whole = method.run is None and set(BLENDED) <= set(out)
        raw = np.mean([out[part] for part in BLENDED], axis=0) if whole else None
        if method.run is not None:
            with threadpool_limits(1):  # the fits are small, and extra threads slow them down
                raw = method.run(task)
        if raw is None or not np.isfinite(raw).all():
            continue
        out[key] = np.where(task.open, np.maximum(raw, 0.0), 0.0)
    return {key: value for key, value in out.items() if key in keys}
