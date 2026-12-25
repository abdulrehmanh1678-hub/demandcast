"""Saying what the numbers mean, for someone who runs a shop and not a statistics course."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import numpy as np
import pandas as pd

from .backtest import MARGIN
from .engine import Forecast
from .models import DEFAULT, METHODS

DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
THINGS = {"revenue": "in sales", "units": "units sold", "orders": "orders"}


@dataclass
class Summary:
    headline: str
    likely: str
    compared: list[str] = field(default_factory=list)
    ahead: list[str] = field(default_factory=list)
    trust: list[str] = field(default_factory=list)
    method: str = ""
    cautions: list[str] = field(default_factory=list)


def amount(value: float, measure: str, currency: str = "", exact: bool = False) -> str:
    """A number a person would say: three figures or so, with the currency when it is money."""
    if not exact and abs(value) >= 1000:
        digits = int(np.floor(np.log10(abs(value))))
        value = round(value, 2 - digits)
    text = f"{abs(value):,.0f}"
    money = currency if measure == "revenue" else ""
    gap = " " if len(money) > 1 and money[-1].isalpha() else ""
    sign = "-" if value < 0 and text != "0" else ""
    return f"{sign}{money}{gap}{text}"


def percent(share: float) -> str:
    return f"{share * 100:.0f}%" if abs(share) >= 0.095 or share == 0 else f"{share * 100:.1f}%"


def day_text(day: pd.Timestamp, year: bool = False) -> str:
    return f"{day.day} {day:%b %Y}" if year else f"{day.day} {day:%b}"


def join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def period_text(result: Forecast) -> str:
    """The days covered, from the first day of the first period to the last day of the last."""
    index, spacing = result.table.index, result.sales.frequency
    first = index[0] - pd.Timedelta(days=spacing.days - 1)
    return f"{day_text(first, first.year != index[-1].year)} to {day_text(index[-1], True)}"


def summarize(result: Forecast, currency: str = "") -> Summary:
    sales, spacing = result.sales, result.sales.frequency
    measure, horizon, unit = sales.measure, result.horizon, spacing.unit
    say = partial(amount, measure=measure, currency=currency)
    span = f"{horizon} {unit}{'s' if horizon != 1 else ''}"
    about = f" of {sales.product}" if sales.product else ""
    thing = THINGS[measure]
    out = Summary(
        headline=f"Expect about {say(result.total)} {thing}{about} over the next {span}, {period_text(result)}.",
        likely=f"The likely range is {say(result.total_low)} to {say(result.total_high)}, "
        f"meant to hold {round(result.level * 10)} times in 10.",
    )
    out.compared = _comparisons(result, say)
    out.ahead = _ahead(result, say)
    out.trust = _trust(result)
    out.method = _method(result)
    out.cautions = [note.text for note in result.notes]
    return out


def _versus(now: float, then: float) -> str:
    change = now / then - 1
    if abs(change) < 0.02:
        return "about the same as"
    return f"{percent(abs(change))} {'more' if change > 0 else 'less'} than"


def _comparisons(result: Forecast, say: Callable[[float], str]) -> list[str]:
    values, horizon, year = result.sales.values.to_numpy(), result.horizon, result.sales.frequency.year
    unit, out = result.sales.frequency.unit, []
    before = values[-horizon:].sum()
    if len(values) >= horizon and before > 0:
        out.append(f"That is {_versus(result.total, before)} the last {horizon} {unit}s ({say(before)}).")
    if len(values) >= year:
        start = len(values) - year
        then = values[start : start + horizon].sum()
        if then > 0:
            out.append(f"It is {_versus(result.total, then)} the same {unit}s a year ago ({say(then)}).")
    return out


def _ahead(result: Forecast, say: Callable[[float], str]) -> list[str]:
    table, spacing = result.table, result.sales.frequency
    out: list[str] = []
    if result.total <= 0:
        return out
    if spacing.days == 1:
        opened = table[table["open"]]
        by_day = opened.groupby(opened.index.day_of_week)["forecast"].mean()
        if len(by_day) > 1 and len(table) >= 14:
            best = int(by_day.idxmax())
            out.append(f"{DAY_NAMES[best]} is the strongest day, at about {say(by_day.max())}.")
        if result.closed_weekdays:
            names = join([f"{DAY_NAMES[day]}s" for day in result.closed_weekdays])
            out.append(f"There have been no sales on {names} lately, so I expect none.")
    peak = table["forecast"].idxmax()
    when = (
        f"{DAY_NAMES[peak.day_of_week]} {day_text(peak)}" if spacing.days == 1 else f"The week ending {day_text(peak)}"
    )
    out.append(f"{when} looks like the peak, at about {say(table['forecast'].max())}.")
    past = result.events.matrix(pd.DatetimeIndex(result.sales.values.index), spacing.days).sum(axis=0) > 0
    coming = result.events.matrix(table.index, spacing.days).sum(axis=0) > 0
    names = [name for name, known, soon in zip(result.events.names, past, coming, strict=True) if known and soon]
    if names:
        used = "is counted in" if result.choice.key in ("calendar", "boosting", "blend") else (
            "falls in this period, but the method that tested best doesn't use events"
        )  # fmt: skip
        out.append(
            f"{join(names)} {used if len(names) == 1 else used.replace('is ', 'are ').replace('falls', 'fall')}."
        )
    return out


def _trust(result: Forecast) -> list[str]:
    check, unit = result.check, result.sales.frequency.unit
    if check is None:
        return [
            "There is too little history to replay the whole routine on past dates, so I can't say how "
            "far off it tends to be. Compare it with what happens before you rely on it."
        ]
    count = len(check.folds)
    first, last = (result.tests.dates[fold][0] for fold in (check.folds[0], check.folds[-1]))
    dates = f"({day_text(first, True)})" if count == 1 else f"({day_text(first)} to {day_text(last, True)})"
    out = [
        f"I replayed this forecast at {count} past date{'s' if count != 1 else ''} {dates}, each time using only what "
        f"was known by then. The total was off by {percent(check.total_error)} on average, and a single {unit} by "
        f"{percent(check.wape)}."
    ]
    copy = "Copying last week forward" if unit == "day" else "Repeating the last week's sales"
    gain = 1 - check.wape / check.reference_wape if check.reference_wape else 0.0
    if gain > 0.01:
        out.append(f"{copy} would have been off by {percent(check.reference_wape)} a {unit}.")
    else:
        out.append(f"{copy} did just as well ({percent(check.reference_wape)} a {unit}), so this adds little here.")
    out.append(
        f"The range for a single {unit} held {percent(check.coverage)} of the time, "
        f"against the {percent(result.level)} it aims for."
    )
    before = result.sales.values.to_numpy()[-result.horizon :].sum()
    if before > 0 and abs(result.total / before - 1) > 0.25:
        out.append(
            "I expect the period ahead to be quite different from the one just past, which makes it harder to forecast "
            "than those dates were. Go by the range more than by the average miss."
        )
    elif check.total_error < 0.08:
        out.append("That is close enough to plan stock and staff by.")
    elif check.total_error < 0.2:
        out.append("Use it as a guide, and plan for the ends of the range as well.")
    else:
        out.append("Treat it as a rough guess.")
    return out


def _method(result: Forecast) -> str:
    choice = result.choice
    picked, base = METHODS[choice.key], METHODS[choice.best_baseline]
    score = choice.scores[choice.key]
    name = "The average of the models" if choice.key == "blend" else picked.label
    if choice.key == DEFAULT:
        rivals = {key: value for key, value in choice.scores.items() if key != DEFAULT and np.isfinite(value)}
        if not rivals or np.isnan(score):
            return f"{name} was used. It {picked.says}."
        rival = METHODS[min(rivals, key=lambda key: rivals[key])].label.lower()
        return (
            f"{name} was used. It {picked.says}. It is the one I use unless another did at least {percent(MARGIN)} "
            f"better in the backtests, and the best of the others ({rival}) didn't."
        )
    if not choice.is_baseline:
        gain = 1 - score / choice.scores[choice.best_baseline]
        return (
            f"{name} was used. It {picked.says}. In the backtests it missed by {percent(gain)} less than "
            f"the best simple method ({base.label.lower()})."
        )
    if choice.best_model is None or np.isnan(score):
        return f"{name} was used. It {picked.says}."
    rival = METHODS[choice.best_model]
    return (
        f"{name} was used, which is a simple method: it {picked.says}. The best model ({rival.label.lower()}) "
        f"didn't do better, so the simple one stays."
    )


def methods_caption(result: Forecast) -> str:
    """What the chart of methods shows, and why the best bar isn't always the method in use."""
    text = f"Average miss for a single {result.sales.frequency.unit}, as a share of sales. Lower is better."
    if result.check and result.used_last_year:
        text += " These are the recent replays. The choice also counts the same weeks a year ago."
    return text


def cleaning(rows_read: int, rows_used: int, issues: list) -> list[str]:
    """What was done to the file, a line each."""
    out = [f"Used {rows_used:,} of {rows_read:,} lines."]
    for issue in issues:
        out.append(f"{issue.text} ({issue.rows:,} line{'s' if issue.rows != 1 else ''})" if issue.rows else issue.text)
    return out
