"""What people read: the summary, the charts and the report."""

import json
import re
from dataclasses import replace
from html import unescape
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest
from conftest import to_sales, weekly_pattern

from demandcast import forecast_sales
from demandcast.backtest import Backtests, Choice, choose
from demandcast.charts import nice_ticks, tick_text, week_table
from demandcast.engine import ProductForecasts
from demandcast.narrative import amount, cleaning, join, methods_caption, percent, summarize
from demandcast.orders import Issue
from demandcast.report import render_report
from demandcast.series import DAILY


def test_amounts_are_said_the_way_people_say_them():
    assert amount(52_187.4, "revenue", "$") == "$52,200"
    assert amount(52_187.4, "revenue", "$", exact=True) == "$52,187"
    assert amount(934.6, "revenue", "Rs") == "Rs 935"
    assert amount(-40, "revenue", "$") == "-$40"
    assert amount(-0.2, "revenue", "$") == "$0"
    assert amount(1_234, "units", "$") == "1,230"


def test_percent_and_join():
    assert [percent(share) for share in (0, 0.0123, 0.0949, 0.096, 0.5)] == ["0%", "1.2%", "9.5%", "10%", "50%"]
    assert join(["a"]) == "a"
    assert join(["a", "b", "c"]) == "a, b and c"


def test_the_summary_of_the_sample(homeware):
    words = summarize(homeware, "$")
    assert re.match(r"Expect about \$[\d,]+ in sales over the next 28 days, 15 Nov to 12 Dec 2026\.$", words.headline)
    assert "8 times in 10" in words.likely
    assert any("more than the last 28 days" in line for line in words.compared)
    assert any("the same days a year ago" in line for line in words.compared)
    ahead = " ".join(words.ahead)
    assert "Saturday is the strongest day" in ahead
    assert "no sales on Sundays" in ahead
    assert "Black Friday is counted in." in ahead
    trust = " ".join(words.trust)
    assert "8 past dates (30 Aug to 18 Oct 2026)" in trust
    assert "quite different from the one just past" in trust


def test_a_short_history_is_said_plainly(cafe):
    words = summarize(cafe)
    assert any("nothing about seasons" in line for line in words.cautions)
    assert not any("a year ago" in line for line in words.compared)


def test_a_forecast_that_was_never_replayed_says_so():
    words = summarize(forecast_sales(to_sales(weekly_pattern(90)), 13))
    assert "too little history to replay" in words.trust[0]
    assert len(words.trust) == 1


@pytest.mark.parametrize(
    ("scores", "says"),
    [
        ({"steady": 0.20, "calendar": 0.19, "recent_average": 0.21}, "the best of the others (calendar regression)"),
        ({"steady": 0.20, "calendar": 0.15, "recent_average": 0.20}, "missed by 25% less than the best simple method"),
        ({"steady": 0.20, "calendar": 0.19, "recent_average": 0.15}, "which is a simple method: it"),
        ({"smoothing": 0.20, "recent_average": 0.199}, "The best model (exponential smoothing) didn't do better"),
    ],
)  # fmt: skip
def test_the_choice_of_method_is_explained(cafe, scores, says):
    folds = 6
    tests = Backtests(100 + 7 * np.arange(folds), np.full((folds, 7), 100.0),
                      {key: np.full((folds, 7), 100.0 * (1 + error)) for key, error in scores.items()},
                      np.ones((folds, 7), dtype=bool), [])  # fmt: skip
    assert says in summarize(replace(cafe, choice=choose(tests, np.arange(folds), 200, DAILY))).method


def test_a_method_without_a_score_is_only_named(cafe):
    nothing_sold = Choice(
        "steady", {"steady": float("nan"), "recent_average": float("nan")}, "recent_average", "steady"
    )
    assert summarize(replace(cafe, choice=nothing_sold)).method.endswith("holds back one-off peaks.")


def test_the_methods_caption(homeware, cafe):
    assert "a year ago" in methods_caption(homeware)
    assert "a year ago" not in methods_caption(cafe)


def test_the_average_of_the_models_is_a_sentence(homeware):
    choice = replace(homeware.choice, key="blend")
    words = summarize(replace(homeware, choice=choice))
    assert words.method.startswith("The average of the models was used. It combines ")


def test_weekly_wording(weekly):
    words = summarize(weekly)
    assert "over the next 8 weeks" in words.headline
    assert any(line.startswith("The week ending") for line in words.ahead)
    assert any("Repeating the last week's sales" in line for line in words.trust)


def test_cleaning_lines():
    assert cleaning(1000, 990, [Issue("Dropped some.", 1), Issue("Left today out.")]) == [
        "Used 990 of 1,000 lines.", "Dropped some. (1 line)", "Left today out."
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("top", "ticks"), [(0, [0, 1]), (9, [0, 2.5, 5, 7.5, 10]), (3800, [0, 1000, 2000, 3000, 4000])]
)
def test_ticks_are_round(top, ticks):
    assert nice_ticks(top) == ticks


def test_tick_labels():
    assert [tick_text(*pair) for pair in ((2000, 4000), (20_000, 40_000), (1.5e6, 2e6), (0.5, 1), (0, 9e9))] == [
        "2,000", "20K", "1.5M", "0.5", "0"
    ]  # fmt: skip


def test_the_weeks_add_up_to_the_total(homeware, weekly):
    assert week_table(homeware)["forecast"].sum() == pytest.approx(homeware.total)
    assert len(week_table(homeware)) == 4
    assert week_table(weekly)["from"][0] == weekly.table.index[0] - pd.Timedelta(days=6)


class Outline(HTMLParser):
    """Checks that tags nest, and collects the text and the charts' data."""

    VOID = ("meta", "line", "path", "rect", "circle", "br")

    def __init__(self):
        super().__init__()
        self.stack, self.text, self.hovers, self.links = [], [], [], []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name == "data-hover":
                self.hovers.append(json.loads(value))
            if name in ("src", "href"):
                self.links.append(value)
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        assert self.stack.pop() == tag

    def handle_data(self, data):
        if self.stack and self.stack[-1] not in ("style", "script"):
            self.text.append(data)


def read(page: str) -> Outline:
    outline = Outline()
    outline.feed(page)
    outline.close()
    assert outline.stack == []
    return outline


def test_the_report_is_one_sound_page(homeware, sample_orders):
    page = render_report(homeware, sample_orders, currency="$", title="Corner shop")
    outline = read(page)
    text = " ".join(outline.text)
    for words in ("Corner shop", "What's coming", "How far to trust it", "The methods that were tried", "Used "):
        assert words in text
    assert outline.links == []
    assert "http" not in page.replace("http://www.w3.org/2000/svg", "")
    assert "nan" not in text.lower().split()


def test_the_charts_carry_the_numbers_of_the_forecast(homeware):
    past_and_ahead, replays = read(render_report(homeware, currency="$")).hovers
    assert len(past_and_ahead) == 84 + 28
    assert past_and_ahead[-1]["r"][0] == [
        "ahead",
        "Forecast",
        amount(homeware.table["forecast"].iloc[-1], "revenue", "$", True),
    ]
    assert [point["x"] for point in past_and_ahead] == sorted(point["x"] for point in past_and_ahead)
    assert len(replays) == 8


def test_names_from_the_file_cannot_become_markup():
    sales = to_sales(weekly_pattern(150))
    sales.product = '<img src=x onerror="alert(1)">'
    result = forecast_sales(sales, 7)
    evil = ProductForecasts({"<script>alert(2)</script>": result}, {"<b>shy</b>": "too <i>new</i>"})
    page = render_report(result, products=evil, title="<u>mine</u>", currency="<s>")
    for tag in ("<img", "<script>alert", "<b>shy", "<i>new", "<u>mine", "<s>"):
        assert tag not in page
    assert '<img src=x onerror="alert(1)">' in unescape(page)


def test_a_report_without_replays_or_history(weekly):
    short = forecast_sales(to_sales(weekly_pattern(90)), 13)
    assert "What it would have said before" not in render_report(short)
    read(render_report(short))
    read(render_report(weekly))
