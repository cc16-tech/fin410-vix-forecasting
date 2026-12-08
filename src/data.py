"""Step 1: download the Cboe VIX history, freeze it at DATA_CUTOFF, and record a checksum."""

import hashlib
import io
import json

import pandas as pd
import requests

from src import config

RAW_FILE = config.DATA_DIR / "VIX_History_raw.csv"
FROZEN_FILE = config.DATA_DIR / "vix_frozen.csv"
MANIFEST = config.RESULTS_DIR / "data_manifest.json"


def download_raw() -> str:
    """Download the CSV once and keep a local copy, so later runs do not re-download."""
    if RAW_FILE.exists():
        return RAW_FILE.read_text()
    response = requests.get(config.VIX_URL, timeout=60)
    response.raise_for_status()
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_FILE.write_text(response.text)
    return response.text


def load_frozen() -> pd.DataFrame:
    """Return a clean daily table (date, close) for dates up to DATA_CUTOFF."""
    df = pd.read_csv(io.StringIO(download_raw()))
    df["date"] = pd.to_datetime(df["DATE"], format="%m/%d/%Y")
    df = df[df["date"] <= config.DATA_CUTOFF]
    df = df[["date", "CLOSE"]].rename(columns={"CLOSE": "close"})

    # Basic quality checks: sorted, no duplicate days, no missing or non-positive values.
    df = df.sort_values("date").reset_index(drop=True)
    assert not df["date"].duplicated().any(), "duplicate trading dates"
    assert df["close"].notna().all(), "missing close values"
    assert (df["close"] > 0).all(), "non-positive close values"

    # Checksum of the exact frozen slice, so anyone can confirm they have the same data.
    text = df.to_csv(index=False, date_format="%Y-%m-%d", float_format="%.2f")
    FROZEN_FILE.write_text(text)
    sha = hashlib.sha256(text.encode()).hexdigest()

    manifest = {
        "source": config.VIX_URL,
        "cutoff": config.DATA_CUTOFF,
        "rows": len(df),
        "first_date": df["date"].min().strftime("%Y-%m-%d"),
        "last_date": df["date"].max().strftime("%Y-%m-%d"),
        "sha256_frozen_slice": sha,
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # If a saved manifest exists from an earlier run, warn when the data no longer matches it.
    if MANIFEST.exists():
        old = json.loads(MANIFEST.read_text())
        if old.get("sha256_frozen_slice") != sha:
            print("WARNING: frozen data differs from the saved manifest. "
                  "Cboe may have revised history; results may not match the README.")
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    return df
