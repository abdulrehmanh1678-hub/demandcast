# Benchmark

How far off demandcast is on sales it has never seen, next to three things that a shop owner could do in a spreadsheet.

**The shops are invented.** Their orders come from [`samples.py`](../src/demandcast/samples.py), which simulates customers one by one. That makes the test repeatable, and it lets a shop have exactly one difficulty at a time. It also flatters the tool: real sales are messier than a simulation, and the calendar regression has much the same shape as the simulator (effects that multiply). Read these tables as proof that the method works as intended, and not as what it will do for your shop. Your own report says that, from your own sales.

## How it is measured

1. Simulate a shop. The day its history ends is moved by up to a year from run to run, so that all seasons are covered.
2. Cut off the last 28 days and put them away.
3. Give demandcast the rest, as an order export with an events file, and let it choose a method.
4. Compare its forecast with the 28 days that were put away.

There are 20 runs for each of seven shops, with seeds 100 to 119. The tool was developed on seeds below 10, and it wasn't changed after this benchmark was run.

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

## How often it was closer

For single days, counted over all runs. The new café has too little history for a comparison with last year.

<!-- table:wins -->
| Compared with | Closer | The same, having chosen it | Further off |
|---|--:|--:|--:|
| Repeat last week | 127 | 0 | 13 |
| Recent average | 85 | 17 | 38 |
| Last year, scaled | 113 | 1 | 6 |
<!-- end -->

<!-- table:picks -->
<!-- end -->

## Run it yourself

```bash
pip install -e ".[dev]"
python benchmarks/run.py
```

This rewrites [`results.json`](../benchmarks/results.json), the tables here and the ones in the README.
