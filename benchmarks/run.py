"""Measure demandcast on invented shops, and write the tables in the README and docs/benchmark.md.

Each run simulates one shop, cuts off its last 28 days, forecasts them from what is left, and
only then compares. The day on which the history ends is moved by up to a year, so the runs
cover all seasons. Seeds start at 100; the tool was developed on seeds below 10.

    python benchmarks/run.py            # 20 runs a shop, about 5 minutes on 4 processors
    python benchmarks/run.py --tables   # rewrite the tables from results.json
"""

import argparse
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from demandcast import build_sales, forecast_sales, read_events, read_orders
from demandcast.backtest import make_task, wape
from demandcast.models import METHODS, forecast_all
from demandcast.samples import SHOPS, events_table, expected_shape, simulate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).with_name("results.json")
HORIZON, FIRST_SEED = 28, 100


def one_run(key: str, seed: int) -> dict:
    shop = SHOPS[key]
    back = int(np.random.default_rng([seed, 1]).integers(0, 365))
    frame = simulate(shop, seed, pd.Timestamp("2026-11-14") - pd.Timedelta(days=back))
    end = frame["order_date"].max().normalize()
    seen = frame[frame["order_date"] < end - pd.Timedelta(days=HORIZON - 1)]
    events = events_table(shop)
    calendar = read_events(events.to_csv(index=False).encode()) if len(events) else None
    everything = build_sales(_orders(frame), "revenue", "daily").values
    sales = build_sales(_orders(seen), "revenue", "daily")

    result = forecast_sales(sales, HORIZON, calendar)
    actual = everything.reindex(result.table.index, fill_value=0.0).to_numpy()
    forecasts = forecast_all(make_task(sales, len(sales.values), HORIZON, result.events))
    table = result.table

    # What someone who knows the shop's recipe would forecast. It can't know the drift or the luck.
    basket = everything.sum() / expected_shape(shop, pd.DatetimeIndex(everything.index)).sum()
    recipe = expected_shape(shop, pd.DatetimeIndex(everything.index))[-HORIZON:] * basket
    opened = table["open"].to_numpy()
    inside = (actual >= table["low"]) & (actual <= table["high"])
    return {
        "shop": key,
        "seed": seed,
        "first_day": str(table.index[0].date()),
        "chosen": result.choice.key,
        "sold": round(float(actual.sum()), 2),
        "total": round(result.total, 2),
        "total_inside": bool(result.total_low <= actual.sum() <= result.total_high),
        "days_inside": round(float(inside[opened].mean()), 4),
        "claimed": round(result.check.wape, 4),
        "tool": round(wape(actual, table["forecast"].to_numpy()), 4),
        "recipe": round(wape(actual, recipe), 4),
        "methods": {name: round(wape(actual, values), 4) for name, values in forecasts.items()},
        "method_totals": {name: round(float(values.sum()), 2) for name, values in forecasts.items()},
    }


def _orders(frame: pd.DataFrame):
    out = io.StringIO()
    frame.to_csv(out, index=False)
    return read_orders(out.getvalue().encode())


def mean(rows: list[dict], pick) -> float:
    return float(np.mean([pick(row) for row in rows]))


def off(row: dict, total: float) -> float:
    return abs(total - row["sold"]) / row["sold"]


def tables(runs: list[dict]) -> dict[str, str]:
    baselines = ("repeat_last", "recent_average", "last_year")

    def cells(values: list[float | None], bold: bool = True) -> list[str]:
        shown = [None if value is None else round(value * 100, 1) for value in values]
        best = min(value for value in shown if value is not None)
        return ["n/a" if v is None else f"**{v:.1f}%**" if bold and v == best else f"{v:.1f}%" for v in shown]

    def line(label: str, rows: list[dict], kind: str) -> str:
        if kind == "day":
            values = [mean(rows, lambda row: row["tool"])]
            values += [mean(rows, lambda row, k=k: row["methods"][k]) if all(k in r["methods"] for r in rows) else None
                       for k in baselines]  # fmt: skip
            recipe = f"{mean(rows, lambda row: row['recipe']) * 100:.1f}%"
            return f"| {' | '.join([label, *cells(values), recipe])} |"
        values = [mean(rows, lambda row: off(row, row["total"]))]
        values += [mean(rows, lambda row, k=k: off(row, row["method_totals"][k]))
                   if all(k in r["methods"] for r in rows) else None for k in baselines]  # fmt: skip
        return f"| {' | '.join([label, *cells(values)])} |"

    by_shop = {key: rows for key in SHOPS if (rows := [row for row in runs if row["shop"] == key])}
    head = "| Shop | demandcast | Repeat last week | Recent average | Last year, scaled |"
    day = [head + " Knowing the recipe |", "|---|--:|--:|--:|--:|--:|"]
    day += [line(SHOPS[key].label, rows, "day") for key, rows in by_shop.items()]
    total = [head, "|---|--:|--:|--:|--:|"]
    total += [line(SHOPS[key].label, rows, "total") for key, rows in by_shop.items()]
    if len(by_shop) == len(SHOPS):
        day.append(line("All", runs, "day"))
        total.append(line("All", runs, "total"))

    honest = ["| Shop | Range held, single days | Range held, 28-day total | Error it claimed | Error it had |",
              "|---|--:|--:|--:|--:|"]  # fmt: skip
    for key, rows in [*by_shop.items(), ("all", runs)]:
        honest.append(
            f"| {SHOPS[key].label if key in SHOPS else 'All'} | {mean(rows, lambda r: r['days_inside']):.0%} "
            f"| {mean(rows, lambda r: r['total_inside']):.0%} | {mean(rows, lambda r: r['claimed']) * 100:.1f}% "
            f"| {mean(rows, lambda r: r['tool']) * 100:.1f}% |"
        )
    methods = ["| Shop | " + " | ".join(METHODS[key].label for key in METHODS) + " |", "|---|" + "--:|" * len(METHODS)]
    for key, rows in by_shop.items():
        values = [mean(rows, lambda r, k=k: r["methods"][k]) if all(k in r["methods"] for r in rows) else None
                  for k in METHODS]  # fmt: skip
        methods.append(f"| {' | '.join([SHOPS[key].label, *cells(values)])} |")
    picks = ["| Shop | What it chose, over the runs |", "|---|---|"]
    for key, rows in by_shop.items():
        chosen = [row["chosen"] for row in rows]
        order = sorted(set(chosen), key=lambda name: (-chosen.count(name), name))
        counts = ", ".join(f"{METHODS[name].label.lower()} {chosen.count(name)}" for name in order)
        picks.append(f"| {SHOPS[key].label} | {counts} |")
    wins = ["| Compared with | Closer | The same, having chosen it | Further off |", "|---|--:|--:|--:|"]
    for k in baselines:
        gaps = [row["tool"] - row["methods"][k] for row in runs if k in row["methods"]]
        counts = (sum(gap < 0 for gap in gaps), sum(gap == 0 for gap in gaps), sum(gap > 0 for gap in gaps))
        wins.append(f"| {METHODS[k].label} | {counts[0]} | {counts[1]} | {counts[2]} |")
    made = {"day": day, "total": total, "honest": honest, "methods": methods, "picks": picks, "wins": wins}
    return {name: "\n".join(rows) for name, rows in made.items()}


def write_tables(runs: list[dict]) -> None:
    made = tables(runs)
    for path in (ROOT / "README.md", ROOT / "docs" / "benchmark.md"):
        text = path.read_text(encoding="utf-8")
        for name, table in made.items():
            pattern = rf"(<!-- table:{name} -->\n).*?(<!-- end -->)"
            text = re.sub(pattern, lambda found, table=table: f"{found[1]}{table}\n{found[2]}", text, flags=re.S)
        path.write_text(text, encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=20, help="simulations a shop")
    parser.add_argument("--shops", nargs="+", choices=list(SHOPS), default=list(SHOPS))
    parser.add_argument("--first-seed", type=int, default=FIRST_SEED)
    parser.add_argument("--tables", action="store_true", help="only rewrite the tables")
    parser.add_argument("--out", type=Path, default=RESULTS)
    options = parser.parse_args()
    if not options.tables:
        seeds = range(options.first_seed, options.first_seed + options.runs)
        jobs = [delayed(one_run)(key, seed) for seed in seeds for key in options.shops]
        runs = Parallel(n_jobs=-1, verbose=1)(jobs)
        runs.sort(key=lambda row: (list(SHOPS).index(row["shop"]), row["seed"]))
        options.out.write_text("[\n" + ",\n".join(json.dumps(row) for row in runs) + "\n]\n", encoding="utf-8")
    runs = json.loads(options.out.read_text(encoding="utf-8"))
    if options.out == RESULTS:
        write_tables(runs)
    for name, table in tables(runs).items():
        print(f"\n{name}\n{table}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
