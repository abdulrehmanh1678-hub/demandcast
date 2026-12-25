# Benchmark

How far off demandcast is on sales it has never seen, next to three things that a shop owner could do in a spreadsheet.

**The shops are invented.** Their orders come from [`samples.py`](../src/demandcast/samples.py), which simulates customers one by one. That makes the test repeatable, and it lets a shop have exactly one difficulty at a time. It also flatters the tool: real sales are messier than a simulation, and the calendar regression has much the same shape as the simulator (effects that multiply). Read these tables as proof that the method works as intended, and not as what it will do for your shop. Your own report says that, from your own sales. There is also a test on [real orders](real-orders.md), with a more sober result.

## How it is measured

1. Simulate a shop. The day its history ends is moved by up to a year from run to run, so that all seasons are covered.
2. Cut off the last 28 days and put them away.
3. Give demandcast the rest, as an order export with an events file, and let it choose a method.
4. Compare its forecast with the 28 days that were put away.

There are 20 runs for each of seven shops, with seeds 100 to 119. The tool was developed on seeds below 10, and its forecasts haven't changed since this benchmark was run.

The error is the sum of all misses as a share of all sales (WAPE). Bold is the lowest of the four.

"Knowing the recipe" is a forecast by someone who knows the simulator's exact settings, but not its random drift or its luck. Much below that, there is nothing left to predict.

## Error for a single day

<!-- table:day -->
| Shop | demandcast | Repeat last week | Recent average | Last year, scaled | Knowing the recipe |
|---|--:|--:|--:|--:|--:|
| Homeware shop | **25.3%** | 31.1% | 26.6% | 36.7% | 23.9% |
| Bakery | **15.3%** | 23.0% | 15.8% | 22.2% | 15.0% |
| Clothing shop | **20.1%** | 43.3% | 33.1% | 39.8% | 19.1% |
| Online gift shop | **31.9%** | 43.4% | 33.8% | 41.7% | 28.5% |
| Market stall | 27.7% | 37.6% | **27.0%** | 38.4% | 26.1% |
| New café | **14.8%** | 19.5% | 16.1% | n/a | 14.2% |
| Hardware shop | 21.3% | 27.4% | **21.1%** | 30.2% | 19.4% |
| All | **22.3%** | 32.2% | 24.8% | n/a | 20.9% |
<!-- end -->

## Error for the 28-day total

This is the number to order stock by.

<!-- table:total -->
| Shop | demandcast | Repeat last week | Recent average | Last year, scaled |
|---|--:|--:|--:|--:|
| Homeware shop | **7.7%** | 9.7% | 9.0% | 10.0% |
| Bakery | 4.0% | 4.6% | **3.6%** | 4.9% |
| Clothing shop | **5.8%** | 24.6% | 19.8% | 17.8% |
| Online gift shop | **12.6%** | 19.4% | 14.4% | 14.9% |
| Market stall | 11.1% | 20.7% | **9.1%** | 16.3% |
| New café | **4.5%** | 7.2% | 7.7% | n/a |
| Hardware shop | 9.3% | 9.5% | **6.8%** | 8.0% |
| All | **7.9%** | 13.7% | 10.1% | n/a |
<!-- end -->

## How often it was closer

For single days, counted over all runs. The new café has too little history for a comparison with last year.

<!-- table:wins -->
| Compared with | Closer | The same, having chosen it | Further off |
|---|--:|--:|--:|
| Repeat last week | 127 | 0 | 13 |
| Recent average | 85 | 17 | 38 |
| Last year, scaled | 113 | 1 | 6 |
<!-- end -->

## Is it honest about itself?

The likely range aims to hold 80% of the time. "Error it claimed" is what the tool said it would be off by, from its own replays, before the 28 days were looked at.

<!-- table:honest -->
| Shop | Range held, single days | Range held, 28-day total | Error it claimed | Error it had |
|---|--:|--:|--:|--:|
| Homeware shop | 80% | 80% | 25.2% | 25.3% |
| Bakery | 81% | 90% | 15.7% | 15.3% |
| Clothing shop | 81% | 85% | 21.3% | 20.1% |
| Online gift shop | 78% | 85% | 30.1% | 31.9% |
| Market stall | 77% | 95% | 27.0% | 27.7% |
| New café | 80% | 90% | 16.2% | 14.8% |
| Hardware shop | 79% | 85% | 21.3% | 21.3% |
| All | 80% | 87% | 22.4% | 22.3% |
<!-- end -->

## Every method on its own

What each method would have scored if it had always been used. The tool can't know this in advance; it has to choose from backtests. Always using the calendar regression would have done a little better than choosing, which is no surprise on data from a simulator that works much the same way.

<!-- table:methods -->
| Shop | Repeat last week | Recent average | Last year, scaled | Exponential smoothing | Calendar regression | Gradient boosting | Average of the models |
|---|--:|--:|--:|--:|--:|--:|--:|
| Homeware shop | 31.1% | 26.6% | 36.7% | 25.4% | **25.0%** | 26.8% | 25.2% |
| Bakery | 23.0% | 15.8% | 22.2% | 15.2% | **15.1%** | 15.8% | 15.2% |
| Clothing shop | 43.3% | 33.1% | 39.8% | 35.4% | **19.9%** | 21.3% | 23.0% |
| Online gift shop | 43.4% | 33.8% | 41.7% | 35.6% | **30.7%** | 32.8% | 31.7% |
| Market stall | 37.6% | 27.0% | 38.4% | **25.7%** | 27.7% | 28.3% | 26.5% |
| New café | 19.5% | 16.1% | n/a | 15.3% | **14.6%** | 17.3% | 15.2% |
| Hardware shop | 27.4% | 21.1% | 30.2% | 20.4% | 21.6% | 21.5% | **20.0%** |
<!-- end -->

<!-- table:picks -->
| Shop | What it chose, over the runs |
|---|---|
| Homeware shop | calendar regression 14, average of the models 5, gradient boosting 1 |
| Bakery | exponential smoothing 11, average of the models 5, calendar regression 2, gradient boosting 1, recent average 1 |
| Clothing shop | calendar regression 17, average of the models 1, gradient boosting 1, recent average 1 |
| Online gift shop | average of the models 10, calendar regression 6, gradient boosting 2, recent average 1, exponential smoothing 1 |
| Market stall | calendar regression 5, recent average 5, exponential smoothing 5, average of the models 4, last year, scaled 1 |
| New café | calendar regression 10, exponential smoothing 7, average of the models 2, recent average 1 |
| Hardware shop | recent average 8, exponential smoothing 8, average of the models 2, calendar regression 2 |
<!-- end -->

## Run it yourself

```bash
pip install -e ".[dev]"
python benchmarks/run.py
```

This rewrites [`results.json`](../benchmarks/results.json), the tables here and the ones in the README.
