"""The command line."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .engine import Forecast, ProductForecasts, backtest_table, forecast_products, forecast_sales
from .errors import DemandcastError, InputError, NotEnoughHistory
from .events import Events, read_events
from .narrative import amount, cleaning, day_text, percent, summarize
from .orders import Orders, read_orders
from .samples import SHOPS, sample_files
from .series import FREQUENCIES, MEASURES, build_sales


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="demandcast", description="Forecast a shop's sales from a CSV of its orders.")
    parser.add_argument("--version", action="version", version=f"demandcast {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    file = argparse.ArgumentParser(add_help=False)
    file.add_argument("orders", help="the CSV of orders")
    columns = file.add_argument_group("columns (guessed from the header when left out)")
    for role in ("date", "amount", "quantity", "price", "order", "product", "status"):
        columns.add_argument(f"--{role}-column", metavar="HEADER")
    dates = file.add_mutually_exclusive_group()
    dates.add_argument("--day-first", dest="day_first", action="store_true", default=None, help="03/04 is 3 April")
    dates.add_argument("--month-first", dest="day_first", action="store_false", help="03/04 is March 4")
    file.add_argument("--keep-duplicates", action="store_true", help="count lines that repeat an earlier line exactly")
    file.add_argument("--measure", choices=MEASURES, help="what to forecast (default: revenue if the file has it)")
    file.add_argument("--frequency", choices=("auto", *FREQUENCIES), default="auto", help="by day or by week")
    file.add_argument("--currency", default="", help='shown before amounts, such as "$" or "Rs"')

    commands.add_parser("check", parents=[file], help="read the file and say what is in it, without forecasting")

    make = commands.add_parser("forecast", parents=[file], help="forecast sales")
    make.add_argument("--horizon", type=int, metavar="N", help="days (or weeks) ahead; default 28 days or 8 weeks")
    make.add_argument("--events", metavar="CSV", help="holidays, sales and closures you know of: event, start, end")
    make.add_argument("--product", metavar="NAME", help="forecast one product")
    make.add_argument("--top", type=int, metavar="N", help="also forecast each of the N best-selling products")
    make.add_argument("--range", type=float, default=80, metavar="PERCENT", help="how often the range should hold (80)")
    make.add_argument("--csv", metavar="FILE", help="write the forecast as CSV")
    make.add_argument("--report", metavar="FILE", help="write the owner's report as one HTML file")
    make.add_argument("--json", metavar="FILE", help="write everything as JSON (- for standard output)")
    make.add_argument("--title", default="Sales forecast", help="title of the report")
    make.add_argument("--jobs", type=int, default=-1, metavar="N", help="processes to use (default: one a processor)")

    sample = commands.add_parser("sample", help="write an invented shop's orders and events, to try the tool on")
    sample.add_argument("folder", nargs="?", default=".")
    sample.add_argument("--shop", choices=sorted(SHOPS), default="homeware")

    commands.add_parser("dashboard", help="open the dashboard in a browser")
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    options = _parser().parse_args(argv)
    try:
        return {"check": _check, "forecast": _forecast, "sample": _sample, "dashboard": _dashboard}[options.command](
            options
        )
    except NotEnoughHistory as problem:
        print(f"Not enough history. {problem}", file=sys.stderr)
        return 3
    except DemandcastError as problem:
        print(f"Error: {problem}", file=sys.stderr)
        return 2
    except OSError as problem:
        print(f"Error: {problem.strerror}: {problem.filename}", file=sys.stderr)
        return 2


def _read(options: argparse.Namespace) -> tuple[Orders, str]:
    roles = ("date", "amount", "quantity", "price", "order", "product", "status")
    orders = read_orders(
        options.orders,
        day_first=options.day_first,
        keep_duplicates=options.keep_duplicates,
        **{role: getattr(options, f"{role}_column") for role in roles},
    )
    return orders, options.measure or orders.measures[0]


def _check(options: argparse.Namespace) -> int:
    orders, measure = _read(options)
    sales = build_sales(orders, measure, options.frequency)
    values, unit = sales.values, sales.frequency.unit
    print(f"{day_text(values.index[0], True)} to {day_text(values.index[-1], True)}: {len(values):,} {unit}s")
    print(f"{amount(values.sum(), measure, options.currency, exact=True)} {measure}, "
          f"{amount(values.mean(), measure, options.currency, exact=True)} in an average {unit}")  # fmt: skip
    used = {role: name for role, name in vars(orders.columns).items() if name}
    print("\nColumns: " + ", ".join(f"{role} = {name}" for role, name in used.items()))
    _print_list(cleaning(orders.rows_read, orders.rows_used, orders.issues + sales.notes))
    return 0


def _forecast(options: argparse.Namespace) -> int:
    orders, measure = _read(options)
    events = read_events(options.events, options.day_first) if options.events else Events()
    if options.top is not None and options.top < 1:
        raise InputError("--top needs a number of 1 or more.")
    level = options.range / 100
    sales = build_sales(orders, measure, options.frequency, product=options.product)
    result = forecast_sales(sales, options.horizon, events, level, options.jobs)
    products = None
    if options.top:
        by = measure if options.measure else ("units" if "units" in orders.measures else measure)
        products = forecast_products(
            orders, options.top, by, options.frequency, options.horizon, events, level, options.jobs
        )

    if options.csv:
        _write(options.csv, forecast_csv(result, products))
    if options.report:
        from .report import render_report

        _write(options.report, render_report(result, orders, products, options.title, options.currency))
    if options.json == "-":
        print(json.dumps(as_dict(result, orders, products), indent=2))
        return 0
    if options.json:
        _write(options.json, json.dumps(as_dict(result, orders, products), indent=2) + "\n")
    _print_forecast(result, products, options.currency)
    for name in filter(None, (options.csv, options.report, options.json)):
        print(f"Wrote {name}")
    return 0


def _write(path: str, text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8", newline="\n")


def _print_list(items: list[str]) -> None:
    for item in items:
        print(f"  - {item}")


def _print_forecast(result: Forecast, products: ProductForecasts | None, currency: str) -> None:
    words = summarize(result, currency)
    print(words.headline)
    print(words.likely)
    for title, items in (
        ("", words.compared + words.ahead),
        ("How far to trust it", words.trust),
        ("Method", [words.method]),
        ("What it can't know", words.cautions),
    ):
        if items:
            print(f"\n{title}" if title else "")
            _print_list(items)
    if products:
        print("\nBest-selling products")
        for name, item in products.done.items():
            off = f"usually off by {percent(item.check.total_error)}" if item.check else "not tested"
            say = amount(item.total, item.sales.measure, currency, exact=True)
            low, high = (amount(v, item.sales.measure, currency, exact=True) for v in (item.total_low, item.total_high))
            print(f"  - {name}: {say} {item.sales.measure} in {item.horizon} {item.sales.frequency.unit}s "
                  f"({low} to {high}), {off}")  # fmt: skip
        _print_list([f"{name}: {why}" for name, why in products.skipped.items()])
    print()


def forecast_csv(result: Forecast, products: ProductForecasts | None = None) -> str:
    """One row a period. Products follow the total, told apart by the product column."""
    parts = [("", result), *(products.done.items() if products else ())]
    frames = []
    for name, item in parts:
        table = item.table[["forecast", "low", "high"]].round(2)
        table.insert(0, "measure", item.sales.measure)
        table.insert(0, "product", name or item.sales.product or "(all)")
        table.index = pd.Index([day.date().isoformat() for day in table.index], name="date")
        frames.append(table)
    return pd.concat(frames).to_csv(lineterminator="\n")


def as_dict(result: Forecast, orders: Orders | None = None, products: ProductForecasts | None = None) -> dict:
    """The forecast and its tests as plain values, for other programs."""
    check = result.check
    out = {
        "measure": result.sales.measure,
        "frequency": result.sales.frequency.unit,
        "product": result.sales.product,
        "method": result.choice.key,
        "total": {"forecast": round(result.total, 2), "low": round(result.total_low, 2),
                  "high": round(result.total_high, 2)},
        "range": result.level,
        "periods": [
            {"date": day.date().isoformat(), "forecast": round(row.forecast, 2), "low": round(row.low, 2),
             "high": round(row.high, 2)}
            for day, row in result.table.iterrows()
        ],
        "tests": None if check is None else {
            "replays": len(check.folds),
            "error": round(check.wape, 4),
            "error_on_total": round(check.total_error, 4),
            "range_held": round(check.coverage, 4),
            "error_by_method": {row["method"]: round(row["error"], 4) for _, row in backtest_table(result).iterrows()},
        },
        "cautions": [note.text for note in result.notes],
    }  # fmt: skip
    if orders:
        out["file"] = {
            "lines_read": orders.rows_read,
            "lines_used": orders.rows_used,
            "issues": [{"text": issue.text, "lines": issue.rows} for issue in orders.issues],
        }
    if products:
        out["products"] = {name: as_dict(item) for name, item in products.done.items()}
        out["products_skipped"] = products.skipped
    return out


def _sample(options: argparse.Namespace) -> int:
    folder = Path(options.folder)
    folder.mkdir(parents=True, exist_ok=True)
    sample = sample_files(SHOPS[options.shop])
    for name, content in (("orders.csv", sample.orders), ("events.csv", sample.events)):
        path = folder / name
        if path.exists():
            raise InputError(f"{path} is already there, and I won't overwrite it.")
        path.write_bytes(content)
        print(f"Wrote {path}")
    print(f"\n{sample.shop.label}: {sample.shop.says}. The numbers are invented.")
    return 0


def _dashboard(_: argparse.Namespace) -> int:
    import subprocess

    try:
        import streamlit  # noqa: F401
    except ImportError:
        raise InputError(
            'The dashboard needs Streamlit. Install it with: pip install "demandcast[dashboard]"'
        ) from None
    script = Path(__file__).with_name("dashboard.py")
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(script)])


if __name__ == "__main__":
    sys.exit(main())
