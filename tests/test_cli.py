import io
import json
import sys

import pandas as pd
import pytest

from demandcast import __version__
from demandcast.cli import main


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    folder = tmp_path_factory.mktemp("shop")
    assert main(["sample", str(folder), "--shop", "cafe"]) == 0
    return folder


def run(capsys, *arguments):
    code = main([str(argument) for argument in arguments])
    out, err = capsys.readouterr()
    return code, out, err


def test_sample_writes_two_files_and_never_overwrites(shop, capsys):
    assert (shop / "orders.csv").read_text().startswith("order_id,order_date,product,quantity,unit_price,status\n")
    assert (shop / "events.csv").exists()
    code, _, err = run(capsys, "sample", shop)
    assert code == 2
    assert "won't overwrite" in err


def test_check(shop, capsys):
    code, out, _ = run(capsys, "check", shop / "orders.csv", "--currency", "$")
    assert code == 0
    assert "245 days" in out
    assert "date = order_date" in out
    assert "(cancelled)" in out


def test_forecast_with_every_output(shop, capsys):
    files = {kind: shop / "out" / f"forecast.{kind}" for kind in ("csv", "html", "json")}
    code, out, _ = run(
        capsys, "forecast", shop / "orders.csv", "--horizon", 14, "--currency", "$", "--top", 1, "--jobs", 1,
        "--csv", files["csv"], "--report", files["html"], "--json", files["json"],
    )  # fmt: skip
    assert code == 0
    assert out.startswith("Expect about $")
    assert "Best-selling products\n  - Flat white:" in out
    assert "What it can't know" in out

    table = pd.read_csv(files["csv"])
    assert list(table.columns) == ["date", "product", "measure", "forecast", "low", "high"]
    assert table["product"].tolist() == ["(all)"] * 14 + ["Flat white"] * 14
    data = json.loads(files["json"].read_text())
    assert data["total"]["forecast"] == pytest.approx(table["forecast"][:14].sum(), abs=0.2)
    assert data["tests"]["replays"] == 8
    assert set(data["products"]) == {"Flat white"}
    assert files["html"].read_text(encoding="utf-8").startswith("<!doctype html>")


def test_json_alone_on_standard_output(shop, capsys):
    options = ("--horizon", 7, "--product", "Cake", "--measure", "units", "--jobs", 1, "--json", "-")
    code, out, _ = run(capsys, "forecast", shop / "orders.csv", *options)
    assert code == 0
    assert json.loads(out)["product"] == "Cake"


def test_events_are_read(shop, capsys):
    calendar = shop / "closed.csv"
    calendar.write_text("event,start,end\nclosed,2026-11-16,2026-11-17\n")
    options = ("--horizon", 7, "--events", calendar, "--jobs", 1, "--json", "-")
    _, out, _ = run(capsys, "forecast", shop / "orders.csv", *options)
    assert [day["forecast"] == 0 for day in json.loads(out)["periods"]] == [False, True, True, *[False] * 4]


@pytest.mark.parametrize(
    ("arguments", "code", "says"),
    [
        (["forecast", "{shop}/none.csv"], 2, "no file"),
        (["forecast", "{shop}/orders.csv", "--date-column", "when"], 2, 'no column "when"'),
        (["forecast", "{shop}/orders.csv", "--horizon", "400"], 2, "1 to 90"),
        (["forecast", "{shop}/orders.csv", "--top", "0"], 2, "1 or more"),
        (["forecast", "{shop}/orders.csv", "--horizon", "90", "--frequency", "weekly"], 2, "1 to 26 weeks"),
        (["forecast", "{shop}/short.csv"], 3, "Not enough history. There are 20 days"),
    ],
)
def test_problems_are_one_line_with_an_exit_code(shop, capsys, arguments, code, says):
    days = pd.date_range("2026-01-01", periods=20).strftime("%Y-%m-%d")
    (shop / "short.csv").write_text("date,amount\n" + "".join(f"{day},5\n" for day in days))
    got, out, err = run(capsys, *(argument.format(shop=shop) for argument in arguments))
    assert (got, out) == (code, "")
    assert says in err
    assert "Traceback" not in err


def test_a_folder_in_place_of_an_output_file(shop, capsys):
    code, _, err = run(capsys, "forecast", shop / "orders.csv", "--horizon", 7, "--jobs", 1, "--csv", shop)
    assert code == 2
    assert err.startswith("Error: ")


def test_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_dashboard_starts_streamlit(monkeypatch):
    pytest.importorskip("streamlit")
    calls = []
    monkeypatch.setattr("subprocess.call", lambda command: calls.append(command) or 0)
    assert main(["dashboard"]) == 0
    assert calls[0][1:4] == ["-m", "streamlit", "run"]


def test_dashboard_without_streamlit(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "streamlit", None)
    code, _, err = run(capsys, "dashboard")
    assert code == 2
    assert 'pip install "demandcast[dashboard]"' in err


def test_output_that_is_not_a_terminal(monkeypatch, shop):
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    assert main(["check", str(shop / "orders.csv")]) == 0
