"""Step 5: save the figures used in the README, report, and slides."""

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from src import config


def history(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(df["date"], df["close"], lw=0.7, color="black")
    ax.axvspan(df["date"].min(), pd.Timestamp(config.TRAIN_END), alpha=0.08, color="tab:blue", label="train")
    ax.axvspan(pd.Timestamp(config.TRAIN_END), pd.Timestamp(config.VALID_END), alpha=0.15, color="tab:orange", label="validation")
    ax.axvspan(pd.Timestamp(config.VALID_END), df["date"].max(), alpha=0.15, color="tab:green", label="test")
    ax.set_title("VIX daily close, 1990 to cutoff, with chronological split")
    ax.set_ylabel("VIX")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "01_vix_history_split.png", dpi=150)
    plt.close(fig)


def actual_vs_pred(preds: pd.DataFrame, models: list):
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(preds["target_date"], preds["actual"], lw=1.2, color="black", label="actual (t+5)")
    for m in models:
        ax.plot(preds["target_date"], preds[m], lw=0.7, alpha=0.8, label=m)
    ax.set_title("Test period: actual VIX vs 5-day-ahead forecasts")
    ax.set_ylabel("VIX")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "02_test_actual_vs_forecast.png", dpi=150)
    plt.close(fig)


def rolling_error(preds: pd.DataFrame, models: list, window: int = 63):
    fig, ax = plt.subplots(figsize=(11, 4))
    for m in models:
        err = (preds[m] - preds["actual"]).abs().rolling(window).mean()
        ax.plot(preds["target_date"], err, lw=1, label=m)
    ax.set_title(f"Test period: rolling {window}-day mean absolute error (VIX points)")
    ax.set_ylabel("MAE")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "03_test_rolling_mae.png", dpi=150)
    plt.close(fig)


def importance(names, values):
    s = pd.Series(values, index=names).sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    s.plot.barh(ax=ax, color="tab:blue")
    ax.set_title("Gradient boosting feature importance (impurity based)")
    fig.tight_layout()
    fig.savefig(config.FIG_DIR / "04_gb_feature_importance.png", dpi=150)
    plt.close(fig)
