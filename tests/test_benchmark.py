"""The accuracy that the README and the docs publish is the accuracy that was measured."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(f"benchmark_{name}", ROOT / "benchmarks" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def benchmark():
    return load("run")


@pytest.fixture(scope="module")
def real():
    return load("real")


def test_the_published_tables_come_from_the_results(benchmark):
    made = benchmark.tables(json.loads(benchmark.RESULTS.read_text(encoding="utf-8")))
    readme, docs = ((ROOT / name).read_text(encoding="utf-8") for name in ("README.md", "docs/benchmark.md"))
    assert made["total"] in readme
    for name, table in made.items():
        assert table in docs, name


def test_a_run_can_be_repeated(benchmark):
    """The café is the quickest shop. Small differences between versions of the libraries are allowed."""
    old = next(row for row in json.loads(benchmark.RESULTS.read_text()) if row["shop"] == "cafe" and row["seed"] == 100)
    new = benchmark.one_run("cafe", 100)
    assert new["sold"] == old["sold"]
    assert new["total"] == pytest.approx(old["total"], rel=0.03)


def test_the_published_real_results_come_from_the_results(real):
    made = real.tables(json.loads(real.RESULTS.read_text(encoding="utf-8")))
    readme, docs = ((ROOT / name).read_text(encoding="utf-8") for name in ("README.md", "docs/real-orders.md"))
    assert made["real-total"] in readme
    for name, table in made.items():
        assert table in docs, name


def test_a_real_run_sees_only_the_orders_before_its_date(real):
    """Sales triple on the first day of the period. A forecast that knew would not stay near the old level."""
    start = real.starts()[3]
    days = pd.date_range(start - pd.Timedelta(days=200), periods=200 + real.HORIZON)
    level = np.where(days < start, 100.0, 300.0) + 10.0 * (days.day_of_week >= 5)
    frame = pd.DataFrame(
        {"order_id": range(len(days)), "order_date": days, "price": level, "order_status": "delivered"}
    )
    row = real.one_run("seller", "seller 1", frame, start)
    assert row["sold"] == pytest.approx(300 * 28, rel=0.05)
    assert row["total"] == pytest.approx(100 * 28, rel=0.1)
    assert row["miss"] == pytest.approx(200 * 28, rel=0.1)


def test_real_shops_are_picked_by_what_was_known_at_the_start(real):
    """One category is the largest only because of what it sells later on."""
    early, late = real.starts()[0] - pd.Timedelta(days=30), real.starts()[-1]
    lines = pd.DataFrame(
        {
            "order_date": [early, early, late],
            "category": ["tools", "toys", "late star"],
            "seller_id": ["a", "b", "c"],
            "price": [20.0, 10.0, 9999.0],
        }
    )
    assert [name for _, name, _ in real.shops(lines)] == ["all", "tools", "toys", "seller 1", "seller 2"]
