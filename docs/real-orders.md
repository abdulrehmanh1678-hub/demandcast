# On real orders

The [benchmark](benchmark.md) uses invented shops. This one uses 97,000 real orders. It found two faults and a weakness that the invented shops had hidden, and [the end of this page](#what-the-first-run-showed) says how they were dealt with.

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
| The whole marketplace | 13 | **14.4%** | 17.7% | 16.7% | 26.1% |
| A product category | 130 | **22.0%** | 23.7% | 23.4% | 32.4% |
| One seller's shop | 154 | **39.5%** | 43.2% | 40.6% | 86.2% |
<!-- end -->

## Error for a single day (or week, where many days have no sales)

<!-- table:real-single -->
| | Periods | demandcast | Repeat last week | Recent average | Last year, scaled |
|---|--:|--:|--:|--:|--:|
| The whole marketplace | 13 | **22.3%** | 26.4% | 24.4% | 36.7% |
| A product category | 130 | **43.9%** | 54.1% | 45.8% | 77.5% |
| One seller's shop | 154 | **77.5%** | 93.0% | 81.5% | 139.6% |
<!-- end -->

## Is it honest about itself?

The likely range aims to hold 80% of the time.

<!-- table:real-honest -->
| | Range held, single days or weeks | Range held, 28-day total | Error it claimed | Error it had |
|---|--:|--:|--:|--:|
| The whole marketplace | 75% | 77% | 23% | 22% |
| A product category | 80% | 80% | 49% | 44% |
| One seller's shop | 79% | 81% | 76% | 78% |
<!-- end -->

## The marketplace, date by date

Black Friday was on 24 November 2017. In May 2018 a truckers' strike stopped deliveries in Brazil for ten days.

<!-- table:real-windows -->
| 28 days from | Sold | demandcast's total | Off by | Likely range held |
|---|--:|--:|--:|---|
| 21 Aug 2017 | R$ 579,725 | R$ 481,254 | -17% | no |
| 18 Sep 2017 | R$ 570,834 | R$ 584,019 | +2% | yes |
| 16 Oct 2017 | R$ 602,244 | R$ 660,415 | +10% | yes |
| 13 Nov 2017 | R$ 1,069,119 | R$ 616,974 | -42% | no |
| 11 Dec 2017 | R$ 602,878 | R$ 834,148 | +38% | yes |
| 8 Jan 2018 | R$ 866,799 | R$ 793,670 | -8% | yes |
| 5 Feb 2018 | R$ 863,092 | R$ 778,656 | -10% | yes |
| 5 Mar 2018 | R$ 880,756 | R$ 932,236 | +6% | yes |
| 2 Apr 2018 | R$ 928,514 | R$ 891,682 | -4% | yes |
| 30 Apr 2018 | R$ 931,955 | R$ 954,287 | +2% | yes |
| 28 May 2018 | R$ 798,726 | R$ 700,790 | -12% | yes |
| 25 Jun 2018 | R$ 716,421 | R$ 775,227 | +8% | yes |
| 23 Jul 2018 | R$ 1,034,671 | R$ 809,136 | -22% | no |
<!-- end -->

## Every method on its own

The error for the 28-day total if one method had always been used.

<!-- table:real-methods -->
| | Repeat last week | Recent average | Last year, scaled | Steady level | Exponential smoothing | Calendar regression | Gradient boosting | Average of the models |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| The whole marketplace | 17.7% | 16.7% | 26.1% | **14.6%** | 17.0% | 22.9% | 21.7% | 17.1% |
| A product category | 23.7% | 23.4% | 32.4% | **22.0%** | 23.9% | 29.6% | 28.5% | 24.3% |
| One seller's shop | 43.2% | 40.6% | 86.2% | **39.6%** | 40.6% | 57.9% | 51.4% | 47.7% |
<!-- end -->

## What the first run showed

The first run was sobering. The tool did no better than an average of recent weeks:

| 28-day total | First run | Now | Best simple method |
|---|--:|--:|--:|
| The whole marketplace | 17.6% | 14.4% | 16.7% |
| A product category | 23.6% | 22.0% | 23.4% |
| One seller's shop | 45.0% | 39.5% | 40.6% |

Three things were behind it.

1. **Quiet days were taken for closed days.** A seller who sells every other day has weekdays without a sale by chance. They were marked as closed and filled in, so forecasts for small sellers came out far too high. A day now counts as closed only when chance hardly explains it.
2. **A seller who had stopped was taken for one on holiday.** The gap at the end was filled in too, and the tool went on forecasting full sales.
3. **Clever methods won backtests by luck.** With 20 months of growth there are few backtests to choose from, and a method that led by a little did worse afterwards. There is a new method, the steady level: it averages the last weeks with exponential smoothing and sees no one-off peaks. It is the default now, and another method has to beat it by 5%.

**Was that just tuning to the test?** Partly, so here is the check. The faults were found in the results of all the shops. But the new method and the 5% were settled on every other category and seller, and on invented shops outside the benchmark. The rest were only looked at once it was done.

<!-- table:real-halves -->
| | Periods | demandcast | Repeat last week | Recent average | Last year, scaled |
|---|--:|--:|--:|--:|--:|
| A product category, used for tuning | 65 | **19.2%** | 20.8% | 20.7% | 39.1% |
| A product category, kept aside | 65 | **24.3%** | 26.1% | 25.7% | 27.1% |
| One seller's shop, used for tuning | 77 | **43.7%** | 51.7% | 44.0% | 93.3% |
| One seller's shop, kept aside | 77 | **37.4%** | 39.1% | 38.9% | 82.0% |
<!-- end -->

In the first run the kept-aside categories were off by 24.3% and the kept-aside sellers by 43.9%. So the sellers got better by as much as in the other half, and **the categories didn't get better at all**: the gain there is 3.6 points in the half used for tuning and nothing in the half kept aside. Trust the lower rows. The marketplace as a whole is made of the same orders, so its number is no independent check.

**What it still can't do.** Black Friday is still missed by 42%, because nobody told the tool that it was coming and there was no earlier one to learn from. An [events file](../README.md#your-own-orders) is the place for that.

## Run it yourself

```bash
pip install -e ".[dev]"
python benchmarks/real.py
```

It downloads four files from Olist's repository (35 MB), checks that they are the ones that were measured, and takes about six minutes on four processors.
