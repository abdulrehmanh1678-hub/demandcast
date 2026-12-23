"""The accuracy that the README and the docs publish is the accuracy that was measured."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def benchmark():
    spec = importlib.util.spec_from_file_location("benchmark_run", ROOT / "benchmarks" / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
