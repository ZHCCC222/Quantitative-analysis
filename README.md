# ETF Rotation Research

How much of an ETF rotation strategy's historical performance depends on its signal, and how much depends on the investments it can choose from? This Python project compares an equal-weight benchmark, a momentum strategy, and a momentum-plus-efficiency strategy in a fixed pool of 12 ETFs listed in mainland China. The pool spans domestic and overseas equities, bonds, and gold.

## Research design

- **Signal.** Rank ETFs by their 20-trading-day return and by their efficiency ratio, the absolute net price change divided by the sum of absolute daily changes. The composite weights the two percentile ranks at 30% and 70%, respectively.
- **Portfolio.** Hold up to two ETFs. Review the portfolio every 10 trading days and require the new selection to improve its average score by more than 15% to replace the current holdings.
- **Execution.** Calculate signals from the prior close and model fills at the next session's open. The simulator includes 1 basis point of commission and 5 basis points of slippage per side. `walk_forward.py` also compares next-session open and close fills for the momentum baseline.
- **Benchmark.** Start each window with an equally weighted buy-and-hold portfolio of the same ETFs. The benchmark assumes no trading costs.

## Historical results

The local cache reproduced these figures on December 7, 2026. The six non-overlapping windows each contain 126 trading sessions and span June 19, 2023 to July 31, 2026. The metrics are averages across windows, with each window starting from cash.

| Model | Windows above benchmark | Mean window return | Mean annualized Sharpe | Mean max drawdown |
| --- | ---: | ---: | ---: | ---: |
| Equal-weight benchmark | — | 4.4% | — | — |
| Momentum | 5/6 | 10.6% | 1.03 | -10.6% |
| Momentum + efficiency (30/70) | 6/6 | 13.5% | 1.32 | -8.8% |

With weights fixed at 30/70, the 15-, 20-, and 25-session lookbacks returned 12.3%, 13.5%, and 13.2% per window on average. These same windows informed the model comparison, so the results are exploratory. In a separate exploratory run on a broader liquidity-screened pool, the momentum rule's mean return was close to that pool's equal-weight benchmark. The pools had different data coverage, which limits direct comparison.

A next test would define the eligible ETFs using only information available at each date, use the same dates and assumptions for both pools, and reserve a later period for final evaluation. Modeled execution uses fixed trading costs and omits market impact. The repository runs historical simulations locally.

## Run the research

Use Python 3.10 or newer. The commands below use Bash, including Git Bash on Windows. Run them from the repository root.

```bash
python -m pip install -r requirements.txt
pool=510300,510500,513100,513180,518880,512890,512880,159915,510050,511010,512010,159928
python -X utf8 walk_forward.py --pool="$pool"
python -X utf8 scan_composite.py --pool="$pool"
```

Before running the scans, place one CSV per ticker in `data/`, named `data/<ticker>.csv`. Use the date as the first column and include `开盘` (open) and `收盘` (close) on the same price basis. The scans need at least 626 common observations with both prices present. A fresh download will depend on the provider's available dates and price adjustments.

To download raw daily prices into a fresh `data/` folder, run the following after setting `pool` as above. This writes each ticker's CSV, so keep any curated files separately. Review corporate actions and missing prices before interpreting the scans. `fix_adjust.py` contains the original large-jump adjustment heuristic for the 12-ETF pool. Verify suspected split or distribution dates against corporate-action records before using it.

```bash
for ticker in ${pool//,/ }; do
  python -X utf8 fetch_data.py "$ticker" 3000 || break
done
```

## Files

| File | Purpose |
| --- | --- |
| `rotation.py` | Signal ranking, portfolio simulation, and performance metrics |
| `walk_forward.py` | Fixed-parameter momentum tests across sequential windows |
| `scan_composite.py` | Weight comparisons and lookback sensitivity tests |
| `fetch_data.py` | Daily price downloads via AkShare |
| `fix_adjust.py` | Historical large-jump adjustment heuristic |
