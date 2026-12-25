# demandcast

Give it a CSV of a shop's past orders. It forecasts the coming weeks, gives a likely range, and writes a report that the shop's owner can read.

[![CI](https://github.com/abdulrehmanh1678-hub/demandcast/actions/workflows/ci.yml/badge.svg)](https://github.com/abdulrehmanh1678-hub/demandcast/actions/workflows/ci.yml)

![The report for an invented homeware shop, with last season's sales, the forecast and its range](docs/report.png)

[The whole report](docs/report-full.png), from the same invented shop.

Most of the work in a forecast is knowing whether to believe it. So demandcast tests eight methods on the shop's own past, three of them simple enough for a spreadsheet. It starts from a careful one and only turns to another, machine learning included, when that one did clearly better, and it refuses to forecast when there is too little history to test.

## What it does

- **Copes with messy exports.** It finds the columns by their headers, works out day-first or month-first dates and decimal commas, and leaves out cancelled orders and overlapping exports. It lists every change it made to your data.
- **Tests before it promises.** Each method forecasts many past dates, seeing only what was known then. The error in the report comes from replaying the whole routine, choice included.
- **Knows the calendar.** Weekdays, the time of year, closed days, and your own list of events, such as sales or holidays that move each year like Eid.
- **Gives ranges.** They are learned from past misses, and the report says how often they held.
- **Speaks plainly.** The answer comes first, and then how far to trust it.

## Try it

```bash
git clone https://github.com/abdulrehmanh1678-hub/demandcast.git
cd demandcast
pip install ".[dashboard]"

demandcast sample shop          # writes an invented shop's orders.csv and events.csv
demandcast forecast shop/orders.csv --events shop/events.csv --currency "$" --report report.html
```

```text
Expect about $52,200 in sales over the next 28 days, 15 Nov to 12 Dec 2026.
The likely range is $40,800 to $63,600, meant to hold 8 times in 10.

  - That is 62% more than the last 28 days ($32,200).
  - It is 13% more than the same days a year ago ($46,400).
  - Saturday is the strongest day, at about $3,440.
  - There have been no sales on Sundays lately, so I expect none.
  - Saturday 28 Nov looks like the peak, at about $4,900.
  - Black Friday is counted in.

How far to trust it
  - I replayed this forecast at 8 past dates (30 Aug to 18 Oct 2026), each time using only what was
    known by then. The total was off by 4.4% on average, and a single day by 22%.
  - Copying last week forward would have been off by 31% a day.
  - The range for a single day held 88% of the time, against the 80% it aims for.
  - I expect the period ahead to be quite different from the one just past, which makes it harder to
    forecast than those dates were. Go by the range more than by the average miss.

Method
  - Calendar regression was used. It learns the effect of weekdays, the time of year and your
    events. In the backtests it missed by 28% less than the best simple method (last year, scaled).
```

`demandcast dashboard` opens the same thing in a browser, where you can drop in a file and change the settings.

![The dashboard with the same invented shop](docs/dashboard.png)

## Your own orders

All it needs is a date and an amount, or a quantity and a price. An order number, a product and a status make it better.

```bash
demandcast check orders.csv                                  # what it reads, and what it had to clean
demandcast forecast orders.csv --horizon 14                  # two weeks ahead
demandcast forecast orders.csv --measure units --top 5       # and each of the five best sellers
demandcast forecast orders.csv --frequency weekly --csv forecast.csv
demandcast forecast orders.csv --date-column "Sold on" --day-first
```

An events file has three columns. An event called `closed` sets the forecast to zero on those days.

```csv
event,start,end
Eid al-Fitr run-up,2025-03-13,2025-03-30
Eid al-Fitr run-up,2026-03-02,2026-03-19
closed,2026-12-25,2026-12-26
```

From Python:

```python
from demandcast import build_sales, forecast_sales, read_orders

sales = build_sales(read_orders("orders.csv"))
result = forecast_sales(sales, horizon=28)
result.table  # forecast, low and high for each day
result.check.total_error  # how far off the total was, when replayed on past dates
```

## How good is it?

I measured it on 140 simulated histories: seven kinds of shop, 20 runs each. The last 28 days were hidden, forecast, and only then compared. This is the average error for the 28-day total, lowest in bold:

<!-- table:total -->
| Shop | demandcast | Repeat last week | Recent average | Last year, scaled |
|---|--:|--:|--:|--:|
| Homeware shop | **7.3%** | 9.7% | 9.0% | 10.0% |
| Bakery | 3.9% | 4.6% | **3.6%** | 4.9% |
| Clothing shop | **5.7%** | 24.6% | 19.8% | 17.8% |
| Online gift shop | **11.6%** | 19.4% | 14.4% | 14.9% |
| Market stall | 10.1% | 20.7% | **9.1%** | 16.3% |
| New café | **5.8%** | 7.2% | 7.7% | n/a |
| Hardware shop | 7.6% | 9.5% | **6.8%** | 8.0% |
| All | **7.4%** | 13.7% | 10.1% | n/a |
<!-- end -->

- **It usually wins, and not always.** Over all runs its total was off by 7.4%, against 13.7% for repeating last week and 10.1% for an average of recent weeks. For the bakery, the market stall and the hardware shop, that plain average did better.
- **It helps most when the calendar moves.** The clothing shop sells most before Eid. There the total was off by 5.7%, against 17.8% for the best simple method.
- **It is honest about itself.** Its daily ranges aim to hold 80% of the time, and they held 80%. It said it would be off by 22.4% on a single day, and it was off by 22.0%.

**These shops are invented.** The simulator and the calendar regression share a view of how sales work, so real shops are harder. [The full benchmark](docs/benchmark.md) has the daily errors, every method on its own, and the code to run it again.

### On real orders

So I also ran it on 97,000 real orders that the Brazilian marketplace [Olist](https://github.com/olist/work-at-olist-data) has published: the whole marketplace, its 10 largest categories and 12 of its sellers, at 13 dates each. The error for the 28-day total:

<!-- table:real-total -->
| | Periods | demandcast | Repeat last week | Recent average | Last year, scaled |
|---|--:|--:|--:|--:|--:|
| The whole marketplace | 13 | **14.4%** | 17.7% | 16.7% | 26.1% |
| A product category | 130 | **22.0%** | 23.7% | 23.4% | 32.4% |
| One seller's shop | 154 | **39.5%** | 43.2% | 40.6% | 86.2% |
<!-- end -->

- **The lead over an average of recent weeks is small.** The orders cover 20 months of fast growth, one Black Friday and a truckers' strike, so there is little for a cleverer method to learn from.
- **The first version had no lead at all.** These orders showed two faults and a habit of picking methods that had only been lucky. On shops that were kept out of the tuning, the fixes took sellers from 43.9% to 37.4% and did nothing for categories (24.3%).
- **It knows how unsure it is.** Its ranges aim to hold 80% of the time. They held 80% of the time for categories and 81% for sellers.

[The full results](docs/real-orders.md) show where it went wrong, and what changed.

## How it works

1. **Clean** the orders and add them up by day, or by week when many days have no sales.
2. **Backtest** eight methods at up to 36 past dates: three baselines (repeat last week, average of recent weeks, last year scaled to now), a steady level (recent weeks and smoothing averaged, without one-off peaks), exponential smoothing, a Poisson regression on the calendar, gradient-boosted trees, and the average of the last three.
3. **Choose.** The steady level stays unless another method beat it by 5%, because small leads in backtests are mostly luck. Backtests from the same weeks last year count for half, because a quiet October says little about December.
4. **Forecast**, with a range taken from the chosen method's past misses (split conformal prediction).
5. **Replay** steps 2 to 4 at eight past dates, to report an error that the choice has not already seen.

### Keeping the future out

Leaks are the usual reason why a forecast looks good on paper and fails in the shop. These are the guards, and each one has a test:

- A method gets an object that holds the past and nothing else. The tests put absurd sales into the future and check that no forecast moves.
- The trees learn from past moments whose whole target window was over before the forecast date.
- Closed days are worked out from the past alone, again at each date.
- A method is chosen only from backtests that had ended by the date of the choice.

## Limits

- **It needs about 15 weeks of daily sales** for a four-week forecast. With less it says how far ahead it can go, or when to come back. With under a year it can't know about seasons, and says so.
- **It expects the future to resemble the past.** A new rival, a viral post or a burst pipe isn't in the data.
- **It counts sales, not demand.** If a shelf was empty, the forecast learns that nobody wanted the product.
- **Events are only as good as your list.** One that has never happened before can't be learned, and is left out with a note.
- **Ranges for totals run a little wide.** In the benchmark they held 86% of the time, where they aim for 80%.

## Development

```bash
pip install -e ".[dev]"
pytest -n auto
ruff check . && ruff format --check .
```

183 tests run on Python 3.11 to 3.13, on Linux and Windows, and once more with the oldest supported versions of the libraries. A separate job opens the report and the dashboard in Chrome.

| File | What is in it |
|---|---|
| [`orders.py`](src/demandcast/orders.py), [`parsing.py`](src/demandcast/parsing.py) | reading and cleaning exports |
| [`series.py`](src/demandcast/series.py), [`events.py`](src/demandcast/events.py) | daily and weekly series, closed days, events |
| [`models.py`](src/demandcast/models.py) | the eight methods |
| [`backtest.py`](src/demandcast/backtest.py), [`intervals.py`](src/demandcast/intervals.py) | testing, choosing, ranges |
| [`narrative.py`](src/demandcast/narrative.py), [`report.py`](src/demandcast/report.py), [`charts.py`](src/demandcast/charts.py) | the words, the report and its charts |
| [`samples.py`](src/demandcast/samples.py) | the invented shops |

## Licence

[MIT](LICENSE)
