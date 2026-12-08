"""Single entry point: python run_all.py
Downloads the data, builds features, tunes on validation, scores the test period,
and writes every table and figure into results/."""

import json

import pandas as pd

from src import config, data, evaluate, features, models, plots


def main():
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Data
    df = data.load_frozen()
    print(f"Data: {len(df)} trading days, {df['date'].min().date()} to {df['date'].max().date()}")

    # 2. Features and chronological split
    table = features.build_features(df)
    table = models.add_ar_lags(table, max(config.AR_LAG_CHOICES))
    train, valid, test = features.split(table)
    print(f"Rows: train {len(train)}, validation {len(valid)}, test {len(test)}")

    # 3. Tune on validation only
    best_p, ar_scores = models.tune_ar(train, valid)
    best_gb, gb_scores = models.tune_gb(train, valid)
    persist_valid = pd.DataFrame([{"model": "Persistence", "valid_mae": models.mae(valid["target"], models.persistence(valid))}])
    pd.concat([persist_valid, ar_scores, gb_scores], ignore_index=True).to_csv(
        config.RESULTS_DIR / "validation_tuning.csv", index=False)
    print(f"Chosen on validation: AR p={best_p}, GB {best_gb}")

    # 4. Refit on train + validation, then forecast the untouched test period once
    dev = pd.concat([train, valid])
    ar = models.fit_ar(dev, best_p)
    gb = models.fit_gb(dev, best_gb)

    preds = pd.DataFrame({
        "date": test["date"].to_numpy(),
        "target_date": test["target_date"].to_numpy(),
        "origin_close": test["lag_0"].to_numpy(),
        "actual": test["target"].to_numpy(),
        "Persistence": models.persistence(test),
        f"AR({best_p})": models.predict_ar(ar, test, best_p),
        "GradientBoosting": models.predict_gb(gb, test),
    })
    names = ["Persistence", f"AR({best_p})", "GradientBoosting"]
    preds.round(4).to_csv(config.RESULTS_DIR / "test_predictions.csv", index=False)

    # 5. Scores
    overall = evaluate.metric_table(preds, names)
    overall.round(4).to_csv(config.RESULTS_DIR / "metrics_test_overall.csv", index=False)
    evaluate.by_regime(preds, names).round(4).to_csv(config.RESULTS_DIR / "metrics_test_by_regime.csv", index=False)
    evaluate.by_year(preds, names).round(4).to_csv(config.RESULTS_DIR / "metrics_test_by_year.csv", index=False)
    json.dump({"ar_lags": best_p, "gb_params": best_gb}, open(config.RESULTS_DIR / "chosen_settings.json", "w"), indent=2)

    # 6. Figures
    plots.history(df)
    plots.actual_vs_pred(preds, names)
    plots.rolling_error(preds, names)
    plots.importance(features.FEATURES, gb.feature_importances_)

    print("\nTest period results (VIX points):")
    print(overall.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
