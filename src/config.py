"""All fixed settings for the project live here, so every number in the results can be traced to one place."""

from pathlib import Path

# Paths are relative to the repository root, so the project runs on any machine.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# Official Cboe daily VIX history (no API key needed).
VIX_URL = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"

# Frozen data version: only rows on or before this date are used.
# Cboe keeps adding new days to the same file, so freezing the end date keeps the test set fixed.
DATA_CUTOFF = "2026-11-30"

# Forecast horizon: the VIX close 5 trading days after the forecast day.
HORIZON = 5

# Chronological split by forecast-origin date (chosen before looking at any results).
TRAIN_END = "2014-12-31"
VALID_END = "2019-12-31"
# Test = 2020-01-01 through the last origin whose 5-day-ahead target is on or before DATA_CUTOFF.

# Regime slices for the test set, based on the VIX level on the forecast day (known at forecast time).
REGIMES = [("calm (<20)", 0, 20), ("elevated (20-30)", 20, 30), ("stressed (>=30)", 30, 1000)]

SEED = 42

# Candidate settings tuned on the validation period only.
AR_LAG_CHOICES = [1, 2, 5, 10, 21]
GB_GRID = {
    "n_estimators": [200, 500],
    "learning_rate": [0.03, 0.1],
    "max_depth": [2, 3],
}
