"""The whole routine: test the methods, choose one, forecast, and check the result."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .backtest import Backtests, Check, Choice, choose, folds_for, make_task, replay, run_backtests
from .errors import DemandcastError, InputError
from .events import Events
from .intervals import Ranges
from .models import METHODS, forecast_all
from .orders import Issue, Orders
from .series import Sales, build_sales, top_products

MAX_HORIZON = {"D": 90, "W": 26}


@dataclass
class Forecast:
    """A forecast with everything needed to explain it."""

    sales: Sales
    table: pd.DataFrame  # indexed by date: forecast, low, high, open
    total: float
    total_low: float
    total_high: float
    level: float
    choice: Choice
    tests: Backtests
    check: Check | None
    events: Events
    notes: list[Issue] = field(default_factory=list)

    @property
    def horizon(self) -> int:
        return len(self.table)

    @property
    def used_last_year(self) -> bool:
        """Whether backtests from a year ago had a say in the choice."""
        spacing = self.sales.frequency
        return bool(self.tests.origins[0] <= len(self.sales.values) - spacing.year + spacing.step)

    @property
    def method(self) -> str:
        return METHODS[self.choice.key].label

    @property
    def closed_weekdays(self) -> list[int]:
        return sorted(make_task(self.sales, len(self.sales.values), 1, self.events).closed_weekdays)


def forecast_sales(
    sales: Sales,
    horizon: int | None = None,
    events: Events | None = None,
    level: float = 0.8,
    jobs: int = 1,
) -> Forecast:
    """Forecast one series. Raises NotEnoughHistory when the forecast couldn't be tested.

    ``jobs`` is how many processes share the backtests (-1 for one a processor).
    """
    events = events or Events()
    horizon = sales.frequency.default_horizon if horizon is None else horizon
    longest = MAX_HORIZON[sales.frequency.code]
    if not 1 <= horizon <= longest:
        raise InputError(f"The horizon is 1 to {longest} {sales.frequency.unit}s, not {horizon}.")
    if not 0.5 <= level <= 0.99:
        raise InputError(f"The range covers 50 to 99 percent, not {level:.0%}.")

    tests = run_backtests(sales, horizon, events, jobs=jobs)
    end = len(sales.values)
    folds = folds_for(tests, end, sales.frequency)
    choice = choose(tests, folds, end, sales.frequency)
    task = make_task(sales, end, horizon, events)
    values = forecast_all(task, [choice.key])[choice.key]
    ranges = Ranges.learn(tests, folds, choice.key, sales.frequency, level)
    low, high = ranges.around(values)
    total_low, total_high = ranges.around_total(values)
    table = pd.DataFrame({"forecast": values, "low": low, "high": high, "open": task.open}, index=task.future)
    table.index.name = "date"
    return Forecast(
        sales=sales,
        table=table,
        total=float(values.sum()),
        total_low=total_low,
        total_high=total_high,
        level=level,
        choice=choice,
        tests=tests,
        check=replay(tests, sales.frequency, level),
        events=events,
        notes=[*sales.notes, *_cautions(sales, events, task.future)],
    )


def _cautions(sales: Sales, events: Events, future: pd.DatetimeIndex) -> list[Issue]:
    """What this history can't tell, in words for the shop owner."""
    out: list[Issue] = []
    values, spacing = sales.values.to_numpy(), sales.frequency
    days = len(values) * spacing.days
    if days < 365:
        out.append(Issue(
            "There is less than a year of sales, so the forecast knows nothing about seasons. "
            "It can't see a busy December or a quiet summer coming."
        ))  # fmt: skip
    elif days < 730:
        out.append(Issue(
            "There are fewer than two years of sales, so growth and seasons are hard to tell apart. "
            "Take changes with the time of year as a rough guide."
        ))  # fmt: skip
    year, window = spacing.year, 56 // spacing.days
    if len(values) >= year + window:
        now, then = values[-window:].sum(), values[-year - window : -year].sum()
        if then > 0 and now / then > 2:
            out.append(Issue("Sales have more than doubled in a year. Forecasts are least sure in times like that."))
    if values[-window:].sum() <= 0:
        out.append(Issue("Nothing was sold in the last eight weeks, so the forecast is zero."))
    index = pd.DatetimeIndex(sales.values.index)
    past, ahead = events.matrix(index, spacing.days), events.matrix(future, spacing.days)
    for column, name in enumerate(events.names):
        if ahead[:, column].any() and not past[:, column].any():
            out.append(
                Issue(f'"{name}" falls in the forecast but has never happened in this history, so I left it out.')
            )
    return out


@dataclass
class ProductForecasts:
    done: dict[str, Forecast]
    skipped: dict[str, str]


def forecast_products(
    orders: Orders,
    count: int,
    measure: str = "units",
    frequency: str = "auto",
    horizon: int | None = None,
    events: Events | None = None,
    level: float = 0.8,
    jobs: int = 1,
    **build: object,
) -> ProductForecasts:
    """Forecast each of the best-selling products on its own. Ones that can't be tested are listed with the reason."""
    out = ProductForecasts({}, {})
    for name in top_products(orders, measure, count):
        try:
            sales = build_sales(orders, measure, frequency, product=name, **build)  # type: ignore[arg-type]
            days = horizon
            if days is not None and sales.frequency.code == "W" and frequency == "auto":
                days = max(1, round(days / 7))
            out.done[name] = forecast_sales(sales, days, events, level, jobs)
        except DemandcastError as problem:
            out.skipped[name] = str(problem)
    return out


def backtest_table(result: Forecast) -> pd.DataFrame:
    """How each method did on the later test periods, best first."""
    scores = result.check.scores if result.check else result.choice.scores
    rows = [
        {
            "method": METHODS[key].label,
            "error": score,
            "baseline": METHODS[key].baseline,
            "chosen": key == result.choice.key,
        }
        for key, score in scores.items()
    ]
    return pd.DataFrame(rows).sort_values("error", kind="stable").reset_index(drop=True)


def errors_by_week_ahead(check: Check, per_week: int) -> np.ndarray:
    """Error for the first week ahead, the second, and so on."""
    miss, size = np.abs(check.actual - check.forecast), np.abs(check.actual)
    weeks = [slice(start, start + per_week) for start in range(0, miss.shape[1] - per_week + 1, per_week)]
    return np.array([miss[:, week].sum() / max(size[:, week].sum(), 1e-12) for week in weeks])
