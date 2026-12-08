"""Step 2: build features from past VIX closes only, plus the 5-day-ahead target."""

import numpy as np
import pandas as pd

from src import config


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Each row is a forecast origin (day t). Every feature uses closes from day t or earlier."""
    out = pd.DataFrame({"date": df["date"], "close": df["close"]})
    c = out["close"]
    log_c = np.log(c)

    # Lagged levels: today's close and a few past closes.
    for lag in [0, 1, 2, 3, 4, 9, 21]:
        out[f"lag_{lag}"] = c.shift(lag)

    # Recent changes in log VIX over 1, 5, and 21 trading days.
    for k in [1, 5, 21]:
        out[f"logchg_{k}"] = log_c - log_c.shift(k)

    # Moving averages: how far today's VIX is from its recent average (VIX tends to revert).
    for w in [5, 21, 63, 252]:
        out[f"ma_{w}"] = c.rolling(w).mean()
        out[f"gap_ma_{w}"] = c / out[f"ma_{w}"] - 1

    # Recent volatility of daily log changes.
    daily = log_c.diff()
    for w in [5, 21]:
        out[f"vol_{w}"] = daily.rolling(w).std()

    # Target: the close HORIZON trading rows ahead, and the date it is observed.
    out["target"] = c.shift(-config.HORIZON)
    out["target_date"] = out["date"].shift(-config.HORIZON)
    return out


FEATURES = (
    [f"lag_{lag}" for lag in [0, 1, 2, 3, 4, 9, 21]]
    + [f"logchg_{k}" for k in [1, 5, 21]]
    + [f"ma_{w}" for w in [5, 21, 63, 252]]
    + [f"gap_ma_{w}" for w in [5, 21, 63, 252]]
    + [f"vol_{w}" for w in [5, 21]]
)


def split(table: pd.DataFrame):
    """Chronological split. A row is only used for training if its TARGET date is inside the
    training period, so no label from the future leaks across the boundary."""
    t = table.dropna(subset=FEATURES + ["target"]).copy()
    train = t[t["target_date"] <= config.TRAIN_END]
    valid = t[(t["date"] > config.TRAIN_END) & (t["target_date"] <= config.VALID_END)]
    test = t[t["date"] > config.VALID_END]  # target_date <= cutoff is guaranteed by dropna
    return train, valid, test
