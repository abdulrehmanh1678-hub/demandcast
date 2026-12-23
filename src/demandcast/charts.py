"""Charts as plain SVG, so the report is one file that opens anywhere and loads nothing.

Colors are CSS variables that the page defines for light and dark. Each chart carries its
values as JSON for the hover readout, and the page also shows them in a table.
"""

import json
from dataclasses import dataclass
from functools import partial
from html import escape

import numpy as np
import pandas as pd

from .engine import Forecast, backtest_table
from .narrative import amount, day_text, percent

WIDTH, LEFT, RIGHT, TOP = 860, 58, 16, 14


def nice_ticks(top: float, count: int = 4) -> list[float]:
    """Round numbers from zero to at least ``top``."""
    if top <= 0:
        return [0.0, 1.0]
    raw = top / count
    power = 10 ** np.floor(np.log10(raw))
    step = next(size * power for size in (1, 2, 2.5, 5, 10) if size * power >= raw * 0.999)
    return [float(step * n) for n in range(int(np.ceil(top / step - 1e-9)) + 1)]


def tick_text(value: float, top: float) -> str:
    if value == 0:
        return "0"
    if top >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if top >= 10_000:
        return f"{value / 1_000:g}K"
    return f"{value:,.0f}" if top >= 4 else f"{value:g}"


@dataclass
class Frame:
    """The plot area and its two scales."""

    height: float
    top: float
    count: int

    def x(self, position: float) -> float:
        return LEFT + (WIDTH - LEFT - RIGHT) * position / max(self.count - 1, 1)

    def y(self, value: float) -> float:
        return TOP + (self.height - TOP) * (1 - value / self.top)

    def path(self, positions: np.ndarray, values: np.ndarray) -> str:
        return "M" + "L".join(f"{self.x(p):.1f},{self.y(v):.1f}" for p, v in zip(positions, values, strict=True))

    def grid(self) -> str:
        parts = []
        for tick in nice_ticks(self.top):
            if tick > self.top * 1.001:
                continue
            kind = "axis" if tick == 0 else "grid"
            y = self.y(tick)
            parts.append(f'<line class="{kind}" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y:.1f}" y2="{y:.1f}"/>')
            parts.append(f'<text x="{LEFT - 8}" y="{y + 4:.1f}" text-anchor="end">{tick_text(tick, self.top)}</text>')
        return "".join(parts)


def _svg(height: float, label: str, body: str, hover: list[dict] | None = None) -> str:
    data = f' data-hover="{escape(json.dumps(hover), quote=True)}"' if hover else ""
    focus = ' tabindex="0"' if hover else ""
    return (
        f'<svg viewBox="0 0 {WIDTH} {height:.0f}" role="img" aria-label="{escape(label, quote=True)}"{data}{focus}>'
        f"{body}</svg>"
    )


def forecast_chart(result: Forecast, currency: str = "") -> str:
    """Recent sales, then the forecast with its range."""
    spacing, measure = result.sales.frequency, result.sales.measure
    history = result.sales.values.iloc[-max(result.horizon * 3, 84 if spacing.days == 1 else 52) :]
    table, past = result.table, len(history)
    count = past + len(table)
    top = nice_ticks(max(history.max(), table["high"].max()) * 1.02)[-1]
    frame, foot = Frame(270, top, count), 300
    ahead = np.arange(past, count)
    body = [frame.grid()]

    upper = frame.path(ahead, table["high"].to_numpy())
    lower = "L".join(f"{frame.x(p):.1f},{frame.y(v):.1f}" for p, v in zip(ahead[::-1], table["low"][::-1], strict=True))
    body.append(f'<path class="band" d="{upper}L{lower}Z"/>')
    edge = (frame.x(past - 1) + frame.x(past)) / 2
    body.append(f'<line class="axis" x1="{edge:.1f}" x2="{edge:.1f}" y1="{TOP}" y2="{frame.height}"/>')
    body.append(f'<text x="{edge + 6:.1f}" y="{TOP + 10}">Forecast</text>')
    body.append(f'<path class="line past" d="{frame.path(np.arange(past), history.clip(lower=0).to_numpy())}"/>')
    body.append(f'<path class="line ahead" d="{frame.path(ahead, table["forecast"].to_numpy())}"/>')

    dates = history.index.append(table.index)
    last_x = -100.0
    for position, day in enumerate(dates):
        starts = day.day == 1 if spacing.days == 1 else day.day <= 7 and day.month % 2 == 1
        if starts and frame.x(position) - last_x > 60 and frame.x(position) < WIDTH - 40:
            last_x = frame.x(position)
            body.append(f'<text x="{last_x:.1f}" y="{foot - 8}" text-anchor="middle">{day_text(day)}</text>')

    say = partial(amount, measure=measure, currency=currency, exact=True)
    before = "" if spacing.days == 1 else "Week to "
    name = lambda day: f"{before}{day:%a} {day_text(day, True)}"  # noqa: E731
    hover = [
        {"x": round(frame.x(p), 1), "t": name(day), "r": [["past", "Sales", say(value)]]}
        for p, (day, value) in enumerate(history.items())
    ] + [
        {"x": round(frame.x(past + p), 1), "t": name(day),
         "r": [["ahead", "Forecast", say(row.forecast)],
               ["band", "Likely range", f"{say(row.low)} to {say(row.high)}"]]}
        for p, (day, row) in enumerate(table.iterrows())
    ]  # fmt: skip
    label = f"Sales by {spacing.unit}, and the forecast for the next {len(table)} {spacing.unit}s"
    return _svg(foot, label, "".join(body), hover)


def replay_chart(result: Forecast, currency: str = "") -> str:
    """For each past date the routine was replayed at: the range it gave for the total, and what happened."""
    check, measure = result.check, result.sales.measure
    if check is None:
        return ""
    actual, forecast = check.actual.sum(axis=1), check.forecast.sum(axis=1)
    top = nice_ticks(max(actual.max(), check.total_high.max()) * 1.02)[-1]
    frame, foot, count = Frame(200, top, 2), 232, len(actual)
    say = partial(amount, measure=measure, currency=currency)
    slot = (WIDTH - LEFT - RIGHT) / count
    body, hover = [frame.grid()], []
    for n in range(count):
        x = LEFT + slot * (n + 0.5)
        low, high = frame.y(check.total_low[n]), frame.y(check.total_high[n])
        body.append(f'<rect class="band" x="{x - 9:.1f}" y="{high:.1f}" width="18" height="{low - high:.1f}" rx="4"/>')
        body.append(f'<path class="line ahead" d="M{x - 9:.1f},{frame.y(forecast[n]):.1f}h18"/>')
        body.append(f'<circle class="dot past" cx="{x:.1f}" cy="{frame.y(actual[n]):.1f}" r="5"/>')
        start = result.tests.dates[check.folds[n]][0]
        body.append(f'<text x="{x:.1f}" y="{foot - 8}" text-anchor="middle">{day_text(start)}</text>')
        hover.append({"x": round(x, 1), "t": f"From {day_text(start, True)}", "r": [
            ["past", "Actual", say(actual[n])], ["ahead", "Forecast", say(forecast[n])],
            ["band", "Likely range", f"{say(check.total_low[n])} to {say(check.total_high[n])}"]]})  # fmt: skip
    return _svg(foot, "What the tool would have forecast at past dates, and what happened", "".join(body), hover)


def methods_chart(result: Forecast) -> str:
    """The error of each method, best first, with the one in use picked out."""
    table = backtest_table(result)
    row, left = 30, 190
    top = float(table["error"].max())
    body = []
    for n, item in table.iterrows():
        y = 6 + row * int(n)
        width = (WIDTH - left - 70) * item["error"] / top if top > 0 else 0
        kind = "past" if item["chosen"] else "rest"
        end = left + width
        shape = f"M{left},{y}H{end - 4:.1f}q4,0 4,4v10q0,4 -4,4H{left}Z"
        weight = ' class="strong"' if item["chosen"] else ""
        body.append(f'<text{weight} x="{left - 10}" y="{y + 13}" text-anchor="end">{escape(item["method"])}</text>')
        body.append(f'<path class="bar {kind}" d="{shape}"/>')
        body.append(f'<text{weight} x="{end + 8:.1f}" y="{y + 13}">{percent(item["error"])}</text>')
    height = 6 + row * len(table)
    body.append(f'<line class="axis" x1="{left}" x2="{left}" y1="0" y2="{height - 6}"/>')
    return _svg(height, "Error of each method in the replayed forecasts", "".join(body))


def week_table(result: Forecast) -> pd.DataFrame:
    """The forecast added up by seven days, for a table. Weekly forecasts are listed as they are."""
    table = result.table
    if result.sales.frequency.days == 7:
        return pd.DataFrame({"from": table.index - pd.Timedelta(days=6), "to": table.index,
                             "forecast": table["forecast"].to_numpy()})  # fmt: skip
    block = np.arange(len(table)) // 7
    rows = table.groupby(block)["forecast"].sum()
    dates = pd.Series(table.index, index=table.index).groupby(block)
    return pd.DataFrame({"from": dates.first().to_numpy(), "to": dates.last().to_numpy(), "forecast": rows.to_numpy()})
