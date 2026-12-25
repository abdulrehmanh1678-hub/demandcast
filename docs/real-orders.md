# On real orders

The [benchmark](benchmark.md) uses invented shops. This one uses 97,000 real orders, and the result is less flattering.

**Where they come from.** [Olist](https://github.com/olist/work-at-olist-data) sells the goods of small Brazilian shops on the large marketplaces. It published a sample of its orders from 2016 to 2018 under the MIT licence, with the names of customers and sellers replaced by codes.

**What is forecast.** The daily sales of three kinds of business, 28 days ahead, at 13 dates from August 2017 to July 2018:

- the whole marketplace
- each of its 10 largest product categories
- each of the 12 sellers who sold on the most days. Most sell something on every second day only, and some sell a few expensive things. That is hard to forecast for anyone.

Categories and sellers are picked by what was known before the first date, so ones that later shrank or stopped are included. The tool gets a CSV of the orders before each date and nothing else: no list of events, and no hint that Black Friday is coming.

The error is all the misses added up, as a share of all the sales. Bold is the lowest.

## Error for the 28-day total

<!-- table:real-total -->
| | Periods | demandcast | Repeat last week | Recent average | Last year, scaled |
|---|--:|--:|--:|--:|--:|
| The whole marketplace | 13 | 17.6% | 17.7% | **16.7%** | 26.1% |
| A product category | 130 | 23.6% | 23.7% | **23.4%** | 31.3% |
| One seller's shop | 154 | 45.0% | 44.8% | **42.1%** | 79.1% |
<!-- end -->

## Error for a single day (or week, where many days have no sales)

<!-- table:real-single -->
| | Periods | demandcast | Repeat last week | Recent average | Last year, scaled |
|---|--:|--:|--:|--:|--:|
| The whole marketplace | 13 | 24.8% | 26.4% | **24.4%** | 36.7% |
| A product category | 130 | **45.5%** | 54.1% | 45.8% | 76.5% |
| One seller's shop | 154 | 83.3% | 94.2% | **82.5%** | 131.2% |
<!-- end -->

## Is it honest about itself?

The likely range aims to hold 80% of the time.

<!-- table:real-honest -->
| | Range held, single days or weeks | Range held, 28-day total | Error it claimed | Error it had |
|---|--:|--:|--:|--:|
| The whole marketplace | 70% | 85% | 24% | 25% |
| A product category | 80% | 79% | 50% | 46% |
| One seller's shop | 79% | 79% | 81% | 83% |
<!-- end -->

## The marketplace, date by date

Black Friday was on 24 November 2017. In May 2018 a truckers' strike stopped deliveries in Brazil for ten days.

<!-- table:real-windows -->
| 28 days from | Sold | demandcast's total | Off by | Likely range held |
|---|--:|--:|--:|---|
| 21 Aug 2017 | R$ 579,725 | R$ 484,868 | -16% | yes |
| 18 Sep 2017 | R$ 570,834 | R$ 618,696 | +8% | yes |
| 16 Oct 2017 | R$ 602,244 | R$ 660,415 | +10% | yes |
| 13 Nov 2017 | R$ 1,069,119 | R$ 599,300 | -44% | no |
| 11 Dec 2017 | R$ 602,878 | R$ 1,023,377 | +70% | yes |
| 8 Jan 2018 | R$ 866,799 | R$ 728,171 | -16% | yes |
| 5 Feb 2018 | R$ 863,092 | R$ 767,564 | -11% | yes |
| 5 Mar 2018 | R$ 880,756 | R$ 846,680 | -4% | yes |
| 2 Apr 2018 | R$ 928,514 | R$ 899,296 | -3% | yes |
| 30 Apr 2018 | R$ 931,955 | R$ 954,287 | +2% | yes |
| 28 May 2018 | R$ 798,726 | R$ 935,113 | +17% | yes |
| 25 Jun 2018 | R$ 716,421 | R$ 793,993 | +11% | yes |
| 23 Jul 2018 | R$ 1,034,671 | R$ 822,871 | -20% | no |
<!-- end -->

## Every method on its own

The error for the 28-day total if one method had always been used.

<!-- table:real-methods -->
| | Repeat last week | Recent average | Last year, scaled | Exponential smoothing | Calendar regression | Gradient boosting | Average of the models |
|---|--:|--:|--:|--:|--:|--:|--:|
| The whole marketplace | 17.7% | **16.7%** | 26.1% | 17.0% | 22.9% | 21.7% | 17.1% |
| A product category | 23.7% | **23.4%** | 31.3% | 23.9% | 29.4% | 28.3% | 24.4% |
| One seller's shop | 44.8% | 42.1% | 79.1% | **42.0%** | 56.1% | 51.7% | 48.1% |
<!-- end -->

## Run it yourself

```bash
pip install -e ".[dev]"
python benchmarks/real.py
```

It downloads four files from Olist's repository (35 MB), checks that they are the ones that were measured, and takes about six minutes on four processors.
