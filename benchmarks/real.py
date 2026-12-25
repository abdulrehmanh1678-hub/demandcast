"""Measure demandcast on real orders: a Brazilian marketplace, its largest categories and its busiest sellers.

The orders come from Olist, which published them on GitHub under the MIT licence. They are downloaded once from a
fixed version and checked against a fingerprint. Nothing of them is stored in this repository except the results.

    python benchmarks/real.py            # download, forecast, compare: a few minutes on 4 processors
    python benchmarks/real.py --tables   # rewrite the tables from real.json
"""

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from demandcast import build_sales, forecast_sales, read_orders
from demandcast.backtest import make_task
from demandcast.errors import DemandcastError
from demandcast.models import METHODS, forecast_all

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).with_name("real.json")
CACHE = Path(__file__).with_name("data")
SOURCE = "https://raw.githubusercontent.com/olist/work-at-olist-data/d9e49802f3e92d09ee94ab9ccc5e457f207a8959/datasets/"
FILES = {
    "olist_orders_dataset.csv": "8df58ef3d2d7e9944010f7beecd9b75367f5588ec6e3c91cec19ae3345ef9ecf",
    "olist_order_items_dataset.csv": "4f6abdbbc94036d0df4a76fa0520c072e31a40119d70f7f370fba1e2285d2bcb",
    "olist_products_dataset.csv": "3e6569628a17fbc75fd206ee357b59e20364b9afa90f5b6cd5b4d624c58aa9cc",
    "product_category_name_translation.csv": "a81f0d1f27b27e7293f761bc79e3ce8f348ee39c4b3ed3e49bde38f478586278",
}

# The first months are a trial with a few hundred orders and an empty November. In the last ten days the extract
# thins out to nothing, because it only holds orders that were far enough along to be exported.
FIRST_DAY, LAST_DAY = pd.Timestamp("2017-01-05"), pd.Timestamp("2018-08-19")
HORIZON, WINDOWS = 28, 13
CATEGORIES, SELLERS = 10, 12
BASELINES = ("repeat_last", "recent_average", "last_year")
GROUPS = {"marketplace": "The whole marketplace", "category": "A product category", "seller": "One seller's shop"}


def download() -> dict[str, Path]:
    CACHE.mkdir(exist_ok=True)
    paths = {}
    for name, fingerprint in FILES.items():
        path = paths[name] = CACHE / name
        if not path.exists():
            print(f"Downloading {name}", file=sys.stderr)
            with urllib.request.urlopen(SOURCE + name, timeout=120) as answer:
                path.write_bytes(answer.read())
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        if found != fingerprint:
            raise SystemExit(f"{path} isn't the file that was measured (its fingerprint is {found}).")
    return paths


def load() -> pd.DataFrame:
    """One line an item sold, with the headers a shop's export might have."""
    paths = list(download().values())
    orders = pd.read_csv(paths[0], usecols=["order_id", "order_status", "order_purchase_timestamp"])
    items = pd.read_csv(paths[1], usecols=["order_id", "product_id", "seller_id", "price"])
    products = pd.read_csv(paths[2], usecols=["product_id", "product_category_name"])
    english = pd.read_csv(paths[3], encoding="utf-8-sig")
    lines = items.merge(orders, on="order_id").merge(products, on="product_id", how="left")
    lines = lines.merge(english, on="product_category_name", how="left")
    lines["order_date"] = pd.to_datetime(lines.pop("order_purchase_timestamp"))
    lines["category"] = lines.pop("product_category_name_english")
    day = lines["order_date"].dt.normalize()
    return lines[(day >= FIRST_DAY) & (day <= LAST_DAY)].sort_values("order_date", kind="stable")


def starts() -> list[pd.Timestamp]:
    """The first day of each period to forecast. The periods follow each other, and the last one ends on LAST_DAY."""
    last = LAST_DAY - pd.Timedelta(days=HORIZON - 1)
    return [last - pd.Timedelta(days=HORIZON * back) for back in reversed(range(WINDOWS))]


def shops(lines: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    """The series to forecast. They are picked by what was known before the first forecast, so ones that later
    shrank or stopped are in it too."""
    known = lines[lines["order_date"] < starts()[0]]
    picked = [("marketplace", "all", lines)]
    for group, column, count, by in (
        ("category", "category", CATEGORIES, "price"),
        ("seller", "seller_id", SELLERS, "days"),
    ):
        size = (
            known.groupby(column)["price"].sum()
            if by == "price"
            else (known.assign(day=known["order_date"].dt.normalize()).groupby(column)["day"].nunique())
        )
        for rank, name in enumerate(size.sort_values(ascending=False, kind="stable").index[:count], 1):
            label = name if group == "category" else f"seller {rank}"
            picked.append((group, label, lines[lines[column] == name]))
    return picked


def one_run(group: str, name: str, frame: pd.DataFrame, start: pd.Timestamp) -> dict:
    """Forecast 28 days from ``start`` on, seeing only the orders before it, and compare."""
    row = {"group": group, "name": name, "first_day": str(start.date())}
    export = frame.loc[frame["order_date"] < start, ["order_id", "order_date", "price", "order_status"]]
    try:
        sales = build_sales(read_orders(export.to_csv(index=False).encode()))
        weekly = sales.frequency.code == "W"
        result = forecast_sales(sales, HORIZON // 7 if weekly else HORIZON)
    except DemandcastError as problem:
        return {**row, "refused": str(problem)}
    went = frame[~frame["order_status"].isin(["canceled"])]
    days = pd.date_range(sales.values.index[-1] + pd.Timedelta(days=1), periods=HORIZON)
    actual = went.groupby(went["order_date"].dt.normalize())["price"].sum().reindex(days, fill_value=0.0).to_numpy()
    actual = actual.reshape(-1, 7).sum(axis=1) if weekly else actual
    table = result.table
    methods = forecast_all(make_task(sales, len(sales.values), len(table), result.events))
    return {
        **row,
        "sold": round(float(actual.sum()), 2),
        "late_by": int((start - days[0]).days),
        "frequency": sales.frequency.unit,
        "chosen": result.choice.key,
        "total": round(result.total, 2),
        "total_inside": bool(result.total_low <= actual.sum() <= result.total_high),
        "inside": round(float(((actual >= table["low"]) & (actual <= table["high"])).mean()), 4),
        "claimed": round(result.check.wape, 4) if result.check else None,
        "claimed_total": round(result.check.total_error, 4) if result.check else None,
        "miss": round(float(np.abs(actual - table["forecast"].to_numpy()).sum()), 2),
        "methods": {key: round(float(np.abs(actual - value).sum()), 2) for key, value in methods.items()},
        "method_totals": {key: round(float(value.sum()), 2) for key, value in methods.items()},
    }


def pooled(rows: list[dict], pick) -> float:
    """All the misses as a share of all the sales, so a period with hardly a sale can't decide the average."""
    return sum(pick(row) for row in rows) / sum(row["sold"] for row in rows)


def tables(runs: list[dict]) -> dict[str, str]:
    done = [row for row in runs if "refused" not in row]
    groups = {label: [row for row in done if row["group"] == group] for group, label in GROUPS.items()}

    def row_of(label: str, rows: list[dict], own, other) -> str:
        values = [pooled(rows, own)]
        for key in BASELINES:
            known = [row for row in rows if key in row["methods"]]
            values.append(pooled(known, lambda row, key=key: other(row, key)))
        shown = [round(value * 100, 1) for value in values]
        cells = [f"**{value:.1f}%**" if value == min(shown) else f"{value:.1f}%" for value in shown]
        return f"| {label} | {len(rows)} | {' | '.join(cells)} |"

    def total_miss(row: dict) -> float:
        return abs(row["total"] - row["sold"])

    def total_miss_of(row: dict, key: str) -> float:
        return abs(row["method_totals"][key] - row["sold"])

    head = [
        "| | Periods | demandcast | Repeat last week | Recent average | Last year, scaled |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    total = head + [row_of(label, rows, total_miss, total_miss_of) for label, rows in groups.items()]
    halves = head[:]
    for group, label in GROUPS.items():
        names = list(dict.fromkeys(row["name"] for row in runs if row["group"] == group))
        for told, kept in (("used for tuning", names[0::2]), ("kept aside", names[1::2])):
            if len(names) > 1:
                rows = [row for row in groups[label] if row["name"] in kept]
                halves.append(row_of(f"{label}, {told}", rows, total_miss, total_miss_of))
    single = head + [
        row_of(label, rows, lambda row: row["miss"], lambda row, key: row["methods"][key])
        for label, rows in groups.items()
    ]
    honest = [
        "| | Range held, single days or weeks | Range held, 28-day total | Error it claimed | Error it had |",
        "|---|--:|--:|--:|--:|",
    ]
    for label, rows in groups.items():
        told = [row for row in rows if row["claimed"] is not None]
        held = [np.mean([row[key] for row in rows]) for key in ("inside", "total_inside")]
        claimed, had = np.mean([row["claimed"] for row in told]), pooled(told, lambda row: row["miss"])
        honest.append(f"| {label} | {held[0]:.0%} | {held[1]:.0%} | {claimed:.0%} | {had:.0%} |")
    windows = ["| 28 days from | Sold | demandcast's total | Off by | Likely range held |", "|---|--:|--:|--:|---|"]
    for row in groups[GROUPS["marketplace"]]:
        gap, first = row["total"] / row["sold"] - 1, pd.Timestamp(row["first_day"])
        windows.append(
            f"| {first.day} {first:%b %Y} | R$ {row['sold']:,.0f} | R$ {row['total']:,.0f} | {gap:+.0%} "
            f"| {'yes' if row['total_inside'] else 'no'} |"
        )
    methods = ["| | " + " | ".join(METHODS[key].label for key in METHODS) + " |", "|---|" + "--:|" * len(METHODS)]
    for label, rows in groups.items():
        values = []
        for key in METHODS:
            known = [row for row in rows if key in row["methods"]]
            values.append(
                round(pooled(known, lambda row, key=key: abs(row["method_totals"][key] - row["sold"])) * 100, 1)
            )
        methods.append(
            f"| {label} | " + " | ".join(f"**{v:.1f}%**" if v == min(values) else f"{v:.1f}%" for v in values) + " |"
        )
    made = {
        "total": total,
        "halves": halves,
        "single": single,
        "honest": honest,
        "windows": windows,
        "methods": methods,
    }
    return {f"real-{name}": "\n".join(rows) for name, rows in made.items()}


def write_tables(runs: list[dict]) -> None:
    made = tables(runs)
    for path in (ROOT / "README.md", ROOT / "docs" / "real-orders.md"):
        text = path.read_text(encoding="utf-8")
        for name, table in made.items():
            pattern = rf"(<!-- table:{name} -->\n).*?(<!-- end -->)"
            text = re.sub(pattern, lambda found, table=table: f"{found[1]}{table}\n{found[2]}", text, flags=re.S)
        path.write_text(text, encoding="utf-8", newline="\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", action="store_true", help="only rewrite the tables")
    parser.add_argument("--out", type=Path, default=RESULTS)
    options = parser.parse_args()
    if not options.tables:
        measure(options.out)
    runs = json.loads(options.out.read_text(encoding="utf-8"))
    if options.out == RESULTS:
        write_tables(runs)
    for name, table in tables(runs).items():
        print(f"\n{name}\n{table}")
    return 0


def measure(out: Path) -> None:
    picked = shops(load())
    jobs = [delayed(one_run)(group, name, frame, start) for start in starts() for group, name, frame in picked]
    runs = Parallel(n_jobs=-1, verbose=1)(jobs)
    order = [(group, name) for group, name, _ in picked]
    runs.sort(key=lambda row: (order.index((row["group"], row["name"])), row["first_day"]))
    out.write_text("[\n" + ",\n".join(json.dumps(row) for row in runs) + "\n]\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
