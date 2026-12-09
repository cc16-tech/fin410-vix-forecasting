# Forecasting the VIX Five Trading Days Ahead

FIN 410 Data Mining & Machine Learning, Project 2 (Fall 2026)

**Team:** Cristian Calix

The VIX measures how much volatility the market expects from the S&P 500 over the next 30 days, not which direction it will move. I'm trying to predict the closing level of the VIX five trading days ahead. I chose this because I like to monitor volatility when evaluating the risk in my own portfolio. I wanted to see whether machine learning could give me a better forecast than simply using today's VIX.

## Dataset

- **Source:** Cboe Global Markets, official VIX daily history: https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv (listed on https://www.cboe.com/tradable_products/vix/vix_historical_data)
- **Fields used:** date and daily closing level (the file also has open, high, low).
- **Size used:** 9,327 trading days, January 2, 1990 to November 30, 2026 (frozen cutoff).
- **License:** Cboe publishes the file for public download, but its redistribution terms were not confirmed, so the data is **not included** in this repository. `run_all.py` downloads it and keeps only rows up to the cutoff.
- **Fixed data version:** the frozen slice has SHA-256 `a0bfb4730e0657b277c1116ceabd0e0820c50a1572c949f8182e48eedcb8de84` (see `results/data_manifest.json`). If Cboe ever revises old values, the run prints a warning and the numbers may differ from the table below.

I used Cboe because it publishes the VIX, so I could get the data directly from the source. I was able to retrieve 9,327 daily closes covering almost 37 years without needing a login. I haven't confirmed the redistribution rights, so the raw data isn't included in the repository and is downloaded when the code runs.

## Approach

- **Target:** VIX close 5 trading days after the forecast day t. The forecast is made after day t's close is known.
- **Features (past data only):** recent closes, 1/5/21-day log changes, 5/21/63/252-day moving averages and the gap from them, 5/21-day volatility of daily changes. 20 features in total.
- **Models:**
  1. Persistence: forecast = today's close.
  2. AR(p): linear regression of the 5-day-ahead close on the last p closes. p chosen on validation from {1, 2, 5, 10, 21}.
  3. Gradient boosting (scikit-learn): predicts the 5-day change, added back to today's close. Settings chosen on validation from an 8-setting grid.
- **Chronological split (fixed before seeing results):** train 1990 to 2014, validation 2015 to 2019, test January 2020 to November 2026. A training row is only used if its 5-day-ahead target falls inside the training period, so no future label leaks across a boundary. After tuning, models are refit on train plus validation and scored once on the test period.

I split the data by date because I didn't want the models training on answers from the future. I used 1990 to 2014 for training, 2015 to 2019 for tuning, and 2020 to November 2026 for testing. Persistence assumes the VIX will be the same five trading days from now as it is today. AR(10) uses linear regression based on the last 10 daily closes. Gradient boosting uses 20 features from historical VIX data to predict the five-day change. Since tree-based models struggle to predict levels outside what they've seen during training, I used today's VIX as the starting point and added the predicted change. I tried different settings using only the validation period to compare them, then refit the models on the training and validation data without using the test period to make those decisions.

## Results (test period, 1,766 forecasts, VIX points)

| Model | MAE | RMSE | MAE skill vs persistence |
|---|---|---|---|
| Persistence | 2.506 | 4.133 | 0.0% |
| AR(10) | 2.435 | 4.053 | 2.8% |
| Gradient boosting | 2.423 | 4.080 | 3.3% |

Validation MAE (2015 to 2019): persistence 1.967, AR(10) 1.934, best gradient boosting 2.092.

More tables in `results/`: by VIX regime (`metrics_test_by_regime.csv`), by year (`metrics_test_by_year.csv`), and all tuning scores (`validation_tuning.csv`). Figures in `results/figures/`.

Gradient boosting had the lowest average error, but the improvement wasn't that large. Its test MAE was 2.423 compared to 2.506 for persistence, which is about a 3.3% improvement. AR(10) had the lowest RMSE at 4.053, and gradient boosting actually lost to persistence during the 2015 to 2019 validation period (2.09 vs. 1.97 MAE). When the VIX was 30 or higher at the time of the forecast, AR(10) improved on persistence by 11.4%, compared to 8.5% for gradient boosting. I can't say whether that 3.3% overall improvement is a real edge or just specific to this test period because the daily forecast errors overlap and I didn't run a significance test. Looking at the charts, the models tend to react to major spikes after they happen rather than predict them ahead of time.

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
