# Benchmark

How far off demandcast is on sales it has never seen, next to three things that a shop owner could do in a spreadsheet.

**The shops are invented.** Their orders come from [`samples.py`](../src/demandcast/samples.py), which simulates customers one by one. That makes the test repeatable, and it lets a shop have exactly one difficulty at a time. It also flatters the tool: real sales are messier than a simulation, and the calendar regression has much the same shape as the simulator (effects that multiply). Read these tables as proof that the method works as intended, and not as what it will do for your shop. Your own report says that, from your own sales. There is also a test on [real orders](real-orders.md), with a smaller lead.

## How it is measured

1. Simulate a shop. The day its history ends is moved by up to a year from run to run, so that all seasons are covered.
2. Cut off the last 28 days and put them away.
3. Give demandcast the rest, as an order export with an events file, and let it choose a method.
4. Compare its forecast with the 28 days that were put away.

There are 20 runs for each of seven shops, with seeds 100 to 119. The tool was developed on seeds below 10, and its forecasts haven't changed since this benchmark was run.

This is the second run. The first was before [real orders](real-orders.md) changed how the tool picks a method and what it takes for a closed day. The 28-day total was off by 7.9% then and is off by 7.4% now. The new café is the one shop that got worse, from 4.5% to 5.8%.

The error is the sum of all misses as a share of all sales (WAPE). Bold is the lowest of the four.

"Knowing the recipe" is a forecast by someone who knows the simulator's exact settings, but not its random drift or its luck. Much below that, there is nothing left to predict.

## Error for a single day

<!-- table:day -->
| Shop | demandcast | Repeat last week | Recent average | Last year, scaled | Knowing the recipe |
|---|--:|--:|--:|--:|--:|
| Homeware shop | **25.4%** | 31.1% | 26.6% | 36.7% | 23.9% |
| Bakery | **15.3%** | 23.0% | 15.8% | 22.2% | 15.0% |
| Clothing shop | **20.0%** | 43.3% | 33.1% | 39.8% | 19.1% |
| Online gift shop | **31.5%** | 43.4% | 33.8% | 41.7% | 28.5% |
| Market stall | **26.1%** | 37.6% | 27.0% | 38.4% | 26.1% |
| New café | **15.1%** | 19.5% | 16.1% | n/a | 14.2% |
| Hardware shop | **20.6%** | 27.4% | 21.1% | 30.2% | 19.4% |
| All | **22.0%** | 32.2% | 24.8% | n/a | 20.9% |
<!-- end -->

## Error for the 28-day total

This is the number to order stock by.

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

## How often it was closer

For single days, counted over all runs. The new café has too little history for a comparison with last year.

<!-- table:wins -->
| Compared with | Closer | The same, having chosen it | Further off |
|---|--:|--:|--:|
| Repeat last week | 128 | 0 | 12 |
| Recent average | 105 | 2 | 33 |
| Last year, scaled | 114 | 0 | 6 |
<!-- end -->

## Is it honest about itself?

The likely range aims to hold 80% of the time. "Error it claimed" is what the tool said it would be off by, from its own replays, before the 28 days were looked at.

<!-- table:honest -->
| Shop | Range held, single days | Range held, 28-day total | Error it claimed | Error it had |
|---|--:|--:|--:|--:|
| Homeware shop | 80% | 80% | 25.2% | 25.4% |
| Bakery | 82% | 85% | 15.9% | 15.3% |
| Clothing shop | 81% | 85% | 21.6% | 20.0% |
| Online gift shop | 79% | 85% | 29.8% | 31.5% |
| Market stall | 79% | 90% | 27.0% | 26.1% |
| New café | 80% | 85% | 16.2% | 15.1% |
| Hardware shop | 82% | 95% | 21.1% | 20.6% |
| All | 80% | 86% | 22.4% | 22.0% |
<!-- end -->

## Every method on its own

What each method would have scored if it had always been used. The tool can't know this in advance; it has to choose from backtests. Always using the calendar regression would have done about as well as choosing (22.1% against 22.0%), which is no surprise on data from a simulator that works much the same way. On real orders it was one of the worst.

<!-- table:methods -->
| Shop | Repeat last week | Recent average | Last year, scaled | Steady level | Exponential smoothing | Calendar regression | Gradient boosting | Average of the models |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Homeware shop | 31.1% | 26.6% | 36.7% | 25.2% | 25.4% | **25.1%** | 27.0% | **25.1%** |
| Bakery | 23.0% | 15.8% | 22.2% | 15.2% | 15.2% | **15.1%** | 15.8% | 15.2% |
| Clothing shop | 43.3% | 33.1% | 39.8% | 31.9% | 35.4% | **19.9%** | 21.3% | 23.0% |
| Online gift shop | 43.4% | 33.8% | 41.7% | 33.1% | 35.6% | **30.7%** | 32.8% | 31.7% |
| Market stall | 37.6% | 27.0% | 38.4% | 25.9% | **25.7%** | 27.7% | 28.3% | 26.5% |
| New café | 19.5% | 16.1% | n/a | 15.4% | 15.3% | **14.6%** | 17.3% | 15.2% |
| Hardware shop | 27.4% | 21.1% | 30.2% | 20.3% | 20.4% | 21.6% | 21.5% | **20.0%** |
<!-- end -->

<!-- table:picks -->
| Shop | What it chose, over the runs |
|---|---|
| Homeware shop | calendar regression 11, steady level 5, average of the models 3, gradient boosting 1 |
| Bakery | steady level 18, gradient boosting 1, exponential smoothing 1 |
| Clothing shop | calendar regression 17, steady level 2, gradient boosting 1 |
| Online gift shop | average of the models 6, calendar regression 6, steady level 6, gradient boosting 2 |
| Market stall | steady level 15, calendar regression 3, average of the models 1, exponential smoothing 1 |
| New café | steady level 14, calendar regression 5, average of the models 1 |
| Hardware shop | steady level 17, average of the models 1, calendar regression 1, exponential smoothing 1 |
<!-- end -->

## Run it yourself

```bash
pip install -e ".[dev]"
python benchmarks/run.py
```

This rewrites [`results.json`](../benchmarks/results.json), the tables here and the ones in the README.
