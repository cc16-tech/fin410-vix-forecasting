"""Step 3: the three forecasters and how each is tuned on the validation period."""

import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from src import config
from src.features import FEATURES


def mae(y, p):
    p = np.asarray(p)
    assert np.isfinite(p).all(), "non-finite prediction"
    return float(np.mean(np.abs(np.asarray(y) - p)))


def predict_ar(model: LinearRegression, rows: pd.DataFrame, p: int) -> np.ndarray:
    # NumPy 2 on Apple's math library can print false divide/overflow warnings during matrix
    # multiplication. We silence only those warnings and then check every prediction is a real number.
    with np.errstate(all="ignore"):
        pred = model.predict(rows[ar_columns(p)])
    assert np.isfinite(pred).all(), "non-finite AR prediction"
    return pred


def persistence(rows: pd.DataFrame) -> np.ndarray:
    """Baseline 1: the forecast for 5 days ahead is simply today's close."""
    return rows["lag_0"].to_numpy()


def ar_columns(p: int):
    """Lagged closes used by an AR model with p lags (lags 0 to p-1)."""
    return [f"ar_lag_{i}" for i in range(p)]


def add_ar_lags(table: pd.DataFrame, max_p: int) -> pd.DataFrame:
    for i in range(max_p):
        table[f"ar_lag_{i}"] = table["close"].shift(i)
    return table


def fit_ar(train: pd.DataFrame, p: int) -> LinearRegression:
    """Baseline 2: linear regression of the 5-day-ahead close on the last p closes (direct forecast)."""
    return LinearRegression().fit(train[ar_columns(p)], train["target"])


def tune_ar(train, valid):
    scores = []
    for p in config.AR_LAG_CHOICES:
        model = fit_ar(train, p)
        scores.append({"model": "AR", "p": p, "valid_mae": mae(valid["target"], predict_ar(model, valid, p))})
    scores = pd.DataFrame(scores)
    best_p = int(scores.loc[scores["valid_mae"].idxmin(), "p"])
    return best_p, scores


def fit_gb(train: pd.DataFrame, params: dict) -> GradientBoostingRegressor:
    """ML model: gradient boosting predicts the CHANGE in VIX over 5 days.
    Trees cannot extrapolate to levels they never saw, so predicting the change and adding it
    back to today's close works better than predicting the level directly."""
    model = GradientBoostingRegressor(random_state=config.SEED, **params)
    model.fit(train[FEATURES], train["target"] - train["lag_0"])
    return model


def predict_gb(model, rows: pd.DataFrame) -> np.ndarray:
    return rows["lag_0"].to_numpy() + model.predict(rows[FEATURES])


def tune_gb(train, valid):
    scores = []
    keys = list(config.GB_GRID)
    for values in itertools.product(*config.GB_GRID.values()):
        params = dict(zip(keys, values))
        model = fit_gb(train, params)
        scores.append({"model": "GB", **params, "valid_mae": mae(valid["target"], predict_gb(model, valid))})
    scores = pd.DataFrame(scores)
    best = scores.loc[scores["valid_mae"].idxmin(), keys].to_dict()
    best = {k: (int(v) if k != "learning_rate" else float(v)) for k, v in best.items()}
    return best, scores
