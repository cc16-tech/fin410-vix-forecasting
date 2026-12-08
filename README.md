# Forecasting the VIX Five Trading Days Ahead

FIN 410 Data Mining & Machine Learning, Project 2 (Fall 2026)

**Team:** Cristian Calix

<!-- CRISTIAN WRITES: The problem (2 to 4 sentences, your own words).
What is the VIX, why does a 5-trading-day forecast matter, and what question does this project answer? -->

## Dataset

- **Source:** Cboe Global Markets, official VIX daily history: https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv (listed on https://www.cboe.com/tradable_products/vix/vix_historical_data)
- **Fields used:** date and daily closing level (the file also has open, high, low).
- **Size used:** 9,327 trading days, January 2, 1990 to November 30, 2026 (frozen cutoff).
- **License:** Cboe publishes the file for public download, but its redistribution terms were not confirmed, so the data is **not included** in this repository. `run_all.py` downloads it and keeps only rows up to the cutoff.
- **Fixed data version:** the frozen slice has SHA-256 `a0bfb4730e0657b277c1116ceabd0e0820c50a1572c949f8182e48eedcb8de84` (see `results/data_manifest.json`). If Cboe ever revises old values, the run prints a warning and the numbers may differ from the table below.

<!-- CRISTIAN WRITES: Why Cboe? (the professor's question at the proposal). -->

## Approach

- **Target:** VIX close 5 trading days after the forecast day t. The forecast is made after day t's close is known.
- **Features (past data only):** recent closes, 1/5/21-day log changes, 5/21/63/252-day moving averages and the gap from them, 5/21-day volatility of daily changes. 20 features in total.
- **Models:**
  1. Persistence: forecast = today's close.
  2. AR(p): linear regression of the 5-day-ahead close on the last p closes. p chosen on validation from {1, 2, 5, 10, 21}.
  3. Gradient boosting (scikit-learn): predicts the 5-day change, added back to today's close. Settings chosen on validation from an 8-setting grid.
- **Chronological split (fixed before seeing results):** train 1990 to 2014, validation 2015 to 2019, test January 2020 to November 2026. A training row is only used if its 5-day-ahead target falls inside the training period, so no future label leaks across a boundary. After tuning, models are refit on train plus validation and scored once on the test period.

<!-- CRISTIAN WRITES: Explain the approach in your own words, including why predict the change instead of the level. -->

## Results (test period, 1,766 forecasts, VIX points)

| Model | MAE | RMSE | MAE skill vs persistence |
|---|---|---|---|
| Persistence | 2.506 | 4.133 | 0.0% |
| AR(10) | 2.435 | 4.053 | 2.8% |
| Gradient boosting | 2.423 | 4.080 | 3.3% |

Validation MAE (2015 to 2019): persistence 1.967, AR(10) 1.934, best gradient boosting 2.092.

More tables in `results/`: by VIX regime (`metrics_test_by_regime.csv`), by year (`metrics_test_by_year.csv`), and all tuning scores (`validation_tuning.csv`). Figures in `results/figures/`.

<!-- CRISTIAN WRITES: What the results mean, including where the models failed. -->

**Caution:** daily 5-day-ahead errors overlap, so they are not independent. No significance test was run, and the small differences above should not be read as proven improvements.

## Reproduce from a fresh clone

Python 3.12.

```bash
git clone <this repository URL>
cd fin410-vix-forecasting
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_all.py
```

Runtime: about 2 minutes on a laptop. No API keys needed. Internet is needed once to download the data. Random seed is fixed (`SEED = 42` in `src/config.py`), and two consecutive runs produced byte-identical result files.

## Repository layout

```
run_all.py          single entry point
src/config.py       every fixed setting (dates, horizon, grids, seed)
src/data.py         download, freeze at cutoff, checksum
src/features.py     past-only features, target, chronological split
src/models.py       persistence, AR, gradient boosting, validation tuning
src/evaluate.py     MAE/RMSE overall, by regime, by year
src/plots.py        figures
results/            saved tables, figures, data manifest
ai_log/             prompts given to the AI coding agent and what was kept or fixed
report/             written report (max 4 pages)
slides/             final presentation
```
