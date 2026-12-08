"""Step 4: score the test-period forecasts overall, by VIX regime, and by year."""

import numpy as np
import pandas as pd

from src import config


def scores(y, p):
    err = np.asarray(p) - np.asarray(y)
    return {"MAE": np.mean(np.abs(err)), "RMSE": np.sqrt(np.mean(err**2)), "n": len(err)}


def metric_table(preds: pd.DataFrame, models: list) -> pd.DataFrame:
    rows = []
    base = scores(preds["actual"], preds["Persistence"])
    for m in models:
        s = scores(preds["actual"], preds[m])
        s["MAE_skill_vs_persistence"] = 1 - s["MAE"] / base["MAE"]
        rows.append({"model": m, **s})
    return pd.DataFrame(rows)


def by_regime(preds: pd.DataFrame, models: list) -> pd.DataFrame:
    parts = []
    for name, lo, hi in config.REGIMES:
        sub = preds[(preds["origin_close"] >= lo) & (preds["origin_close"] < hi)]
        if len(sub):
            t = metric_table(sub, models)
            t.insert(0, "regime", name)
            parts.append(t)
    return pd.concat(parts, ignore_index=True)


def by_year(preds: pd.DataFrame, models: list) -> pd.DataFrame:
    parts = []
    for year, sub in preds.groupby(preds["date"].dt.year):
        t = metric_table(sub, models)
        t.insert(0, "year", year)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)
