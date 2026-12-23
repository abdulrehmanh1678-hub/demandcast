"""The dashboard: drop in an order export, get the forecast. Run it with ``demandcast dashboard``."""

import altair as alt
import pandas as pd
import streamlit as st

from demandcast.charts import week_table
from demandcast.cli import forecast_csv
from demandcast.engine import Forecast, backtest_table, forecast_products, forecast_sales
from demandcast.errors import DemandcastError, NotEnoughHistory
from demandcast.events import Events, read_events
from demandcast.narrative import amount, cleaning, day_text, methods_caption, percent, summarize
from demandcast.orders import KNOWN_HEADERS, Orders, read_orders, read_table
from demandcast.report import render_report
from demandcast.samples import SHOPS, sample_files
from demandcast.series import build_sales

PAST, AHEAD, REST = "#257de0", "#f47230", "#c2c2c2"
CACHE = {"show_spinner": False, "max_entries": 20}


@st.cache_data(**CACHE)
def load(content: bytes, chosen: dict, day_first: bool | None) -> Orders:
    return read_orders(content, day_first=day_first, **chosen)


@st.cache_data(**CACHE)
def predict(
    content: bytes, chosen: dict, day_first: bool | None, events: bytes | None,
    measure: str, frequency: str, product: str | None, horizon: int | None, level: float,
) -> Forecast:  # fmt: skip
    sales = build_sales(load(content, chosen, day_first), measure, frequency, product=product)
    return forecast_sales(sales, horizon, read_events(events) if events else Events(), level, jobs=-1)


@st.cache_data(**CACHE)
def sample(shop: str) -> tuple[bytes, bytes]:
    made = sample_files(SHOPS[shop])
    return made.orders, made.events


def pick_source() -> tuple[bytes, bytes | None] | None:
    """The orders to work on: an upload, or an invented shop."""
    upload = st.sidebar.file_uploader(
        "Orders (CSV)", type=["csv", "txt", "tsv"], help="One line per order or per item."
    )
    events = st.sidebar.file_uploader(
        "Holidays, sales and closures (optional CSV)", type=["csv"],
        help='Columns: event, start, end. An event called "closed" sets the forecast to zero.',
    )  # fmt: skip
    if upload:
        return upload.getvalue(), events.getvalue() if events else None
    names = {shop.label: key for key, shop in SHOPS.items()}
    label = st.sidebar.selectbox("Or try an invented shop", list(names), index=0)
    st.info(f"An invented {label.lower()}: {SHOPS[names[label]].says}. Add your own orders on the left.")
    orders, own_events = sample(names[label])
    return orders, events.getvalue() if events else own_events


def pick_columns(content: bytes) -> tuple[dict, bool | None]:
    """Let the user put right a column that was guessed wrong."""
    with st.sidebar.expander("Columns and dates"):
        headers = list(read_table(content)[0].columns)
        chosen = {}
        for role in KNOWN_HEADERS:
            choice = st.selectbox(role.capitalize(), ["Find it for me", *headers], key=f"column_{role}")
            chosen[role] = None if choice == "Find it for me" else choice
        order = st.radio("Dates like 03/04 are", ["Find out for me", "3 April", "March 4"], key="day_order")
    return chosen, {"3 April": True, "March 4": False}.get(order)


def forecast_figure(result: Forecast, currency: str) -> alt.LayerChart:
    measure, unit = result.sales.measure, result.sales.frequency.unit
    past = result.sales.values.iloc[-max(result.horizon * 3, 84) :].clip(lower=0).rename("value").rename_axis("date")
    ahead = result.table.rename(columns={"forecast": "value"}).reset_index()
    colors = alt.Scale(domain=["Sales so far", "Forecast"], range=[PAST, AHEAD])
    x = alt.X("date:T", title=None, axis=alt.Axis(format="%-d %b", grid=False, labelFlush=True))
    prefix = f"{currency} " if measure == "revenue" and currency else ""
    past_tip = [alt.Tooltip("date:T", format="%a %-d %b %Y"), alt.Tooltip("value:Q", title="Sales", format=",.0f")]
    ahead_tip = [
        alt.Tooltip("date:T", format="%a %-d %b %Y"), alt.Tooltip("value:Q", title="Forecast", format=",.0f"),
        alt.Tooltip("low:Q", title="Likely from", format=",.0f"),
        alt.Tooltip("high:Q", title="Likely to", format=",.0f"),
    ]  # fmt: skip
    title = f"{prefix}{measure} a {unit}"
    y = alt.Y("value:Q", title=title)
    history = alt.Chart(past.reset_index().assign(kind="Sales so far"))
    future = alt.Chart(ahead.assign(kind="Forecast"))
    color = alt.Color("kind:N", scale=colors, title=None, legend=alt.Legend(orient="top"))
    return alt.layer(
        future.mark_area(opacity=0.16, color=AHEAD).encode(x=x, y=alt.Y("low:Q", title=title), y2="high:Q"),
        history.mark_line(strokeWidth=2, strokeJoin="round").encode(x=x, y=y, color=color),
        future.mark_line(strokeWidth=2, strokeJoin="round").encode(x=x, y=y, color=color),
        history.mark_point(size=260, opacity=0).encode(x=x, y=y, tooltip=past_tip),
        future.mark_point(size=260, opacity=0).encode(x=x, y=y, tooltip=ahead_tip),
    ).properties(height=340)


def methods_figure(result: Forecast) -> alt.LayerChart:
    table = backtest_table(result).assign(shown=lambda rows: rows["error"].map(percent))
    base = alt.Chart(table).encode(
        y=alt.Y("method:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, ticks=False, domain=False)),
        x=alt.X("error:Q", title=None, axis=None),
        tooltip=[alt.Tooltip("method:N", title="Method"), alt.Tooltip("shown:N", title="Error")],
    )
    color = alt.condition(alt.datum.chosen, alt.value(PAST), alt.value(REST))
    bars = base.mark_bar(size=16, cornerRadiusEnd=4).encode(color=color)
    return alt.layer(bars, base.mark_text(align="left", dx=6).encode(text="shown:N")).properties(height=230)


def show(result: Forecast, orders: Orders, currency: str) -> None:
    words = summarize(result, currency)
    measure, unit = result.sales.measure, result.sales.frequency.unit
    st.subheader(words.headline.replace("$", r"\$"))
    left, middle, right = st.columns(3)
    left.metric(f"Next {result.horizon} {unit}s", amount(result.total, measure, currency))
    middle.metric(
        "Likely range",
        f"{amount(result.total_low, measure, currency)} to {amount(result.total_high, measure, currency)}",
    )
    right.metric("Usually off by", percent(result.check.total_error) if result.check else "Not tested",
                 help="How far the total was from what happened, when replayed at past dates.")  # fmt: skip
    st.altair_chart(forecast_figure(result, currency), width="stretch")
    st.caption(
        f"The shaded band is the likely range for each {unit}, meant to hold {percent(result.level)} of the time."
    )

    def bullets(items: list[str]) -> None:
        st.markdown("\n".join(f"- {item}" for item in items).replace("$", r"\$"))

    bullets(words.compared + words.ahead)
    about, tried, table, file = st.tabs(["How far to trust it", "Methods tried", "Numbers", "Your file"])
    with about:
        bullets(words.trust + words.cautions)
    with tried:
        st.write(words.method)
        st.caption(methods_caption(result))
        st.altair_chart(methods_figure(result), width="stretch")
    with table:
        weeks = week_table(result)
        weeks["Days"] = [f"{day_text(a)} to {day_text(b)}" for a, b in zip(weeks["from"], weeks["to"], strict=True)]
        weeks["Forecast"] = [amount(value, measure, currency, exact=True) for value in weeks["forecast"]]
        st.dataframe(weeks[["Days", "Forecast"]], hide_index=True)
        shown = result.table[["forecast", "low", "high"]].round().rename(columns=str.capitalize)
        shown.index = pd.Index([day.date() for day in shown.index], name="Date")
        st.dataframe(shown)
    with file:
        bullets(cleaning(orders.rows_read, orders.rows_used, orders.issues))

    one, two, _ = st.columns([1, 1, 2])
    one.download_button(
        "Download the report", render_report(result, orders, currency=currency), "sales-report.html", "text/html"
    )
    two.download_button("Download the numbers", forecast_csv(result), "sales-forecast.csv", "text/csv")


def show_products(orders: Orders, count: int, events: bytes | None, level: float) -> None:
    measure = "units" if "units" in orders.measures else orders.measures[0]
    with st.spinner("Testing each product"):
        found = forecast_products(
            orders, count, measure, events=read_events(events) if events else None, level=level, jobs=-1
        )
    rows = [
        {
            "Product": name,
            "Ahead": f"{item.horizon} {item.sales.frequency.unit}s",
            f"Forecast {measure}": round(item.total),
            "Likely from": round(item.total_low),
            "Likely to": round(item.total_high),
            "Usually off by": percent(item.check.total_error) if item.check else "Not tested",
        }
        for name, item in found.done.items()
    ]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    for name, why in found.skipped.items():
        st.caption(f"{name}: {why}")


def main() -> None:
    st.set_page_config(page_title="demandcast", page_icon=":material/show_chart:", layout="wide")
    st.title("Sales forecast")
    try:
        orders_file, events = pick_source()
        chosen, day_first = pick_columns(orders_file)
        orders = load(orders_file, chosen, day_first)

        bar = st.columns([1.2, 1, 1, 1, 0.8])
        measure = bar[0].selectbox("Forecast", orders.measures, format_func=str.capitalize)
        products = sorted(orders.lines["product"].dropna().unique()) if orders.columns.product else []
        product = bar[1].selectbox("Product", ["All", *products])
        spacing = bar[2].selectbox("By", ["auto", "daily", "weekly"], format_func=str.capitalize)
        weekly = spacing == "weekly"
        horizon = bar[3].number_input(
            "Weeks ahead" if weekly else "Days ahead", 1, 26 if weekly else 90, 8 if weekly else 28
        )
        currency = bar[4].text_input("Currency", "$", max_chars=4)
        with st.spinner("Testing seven methods on your past sales"):
            result = predict(
                orders_file, chosen, day_first, events, measure, spacing, None if product == "All" else product,
                int(horizon) if spacing != "auto" or horizon != 28 else None, 0.8,
            )  # fmt: skip
        show(result, orders, currency)
        if products:
            st.subheader("Best-selling products")
            count = st.slider("How many", 1, min(10, len(products)), min(3, len(products)))
            if st.button("Forecast them"):
                show_products(orders, count, events, 0.8)
    except NotEnoughHistory as problem:
        st.warning(f"Not enough history. {problem}")
    except DemandcastError as problem:
        st.error(str(problem))


if __name__ == "__main__":
    main()
