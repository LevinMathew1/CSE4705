"""
Data loading, cleaning, and target construction.
Merges both Kaggle CSVs: oil_geopolitics_dataset_2010_2026.csv
and geopolitical_events_timeline.csv.
"""

import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"

MAIN_FILE = "oil_geopolitics_dataset_2010_2026.csv"
EVENTS_FILE = "geopolitical_events_timeline.csv"


def load_raw() -> pd.DataFrame:
    main = pd.read_csv(RAW_DIR / MAIN_FILE, parse_dates=["date"])
    events = pd.read_csv(RAW_DIR / EVENTS_FILE, parse_dates=["date"])

    # Rename events columns to avoid collision, then merge on date
    events = events.rename(columns={
        "event_type": "timeline_event_type",
        "event_description": "timeline_description",
        "event_severity": "timeline_severity",
    })

    df = main.merge(events, on="date", how="left")
    df = df.sort_values("date").reset_index(drop=True)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Use richer timeline description where available, else fall back to main
    df["event_description"] = np.where(
        df["timeline_description"].notna(),
        df["timeline_description"],
        df["event_description"].replace("none", ""),
    )

    # Prefer timeline event_type when available
    df["event_type"] = np.where(
        df["timeline_event_type"].notna(),
        df["timeline_event_type"],
        df["event_type"],
    )

    # Use max severity between the two sources
    df["event_severity"] = np.where(
        df["timeline_severity"].notna(),
        df["timeline_severity"],
        df["event_severity"],
    )

    df = df.drop(columns=["timeline_event_type", "timeline_description", "timeline_severity"])

    # Clean text
    df["event_type"] = df["event_type"].fillna("none").str.strip().str.lower()
    df["event_description"] = df["event_description"].fillna("").astype(str)

    # Binary: has_event
    df["has_event"] = (df["event_type"] != "none").astype(int)

    df = df.set_index("date").sort_index()
    return df


def make_targets(df: pd.DataFrame, vol_threshold: float = 0.012) -> pd.DataFrame:
    """Next-day WTI volatility: 1=High (|return|>threshold), 0=Low.
    Volatility clusters and is predictable; direction is not (efficient markets).
    Threshold of 1.2% gives ~50/50 class balance.
    """
    df = df.copy()
    df["next_return"] = df["wti_return"].shift(-1)
    df["label"] = (df["next_return"].abs() > vol_threshold).astype(int)
    df = df.dropna(subset=["next_return"])
    return df


def time_split(df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15):
    n = len(df)
    t1 = int(n * train_frac)
    t2 = int(n * (train_frac + val_frac))
    return df.iloc[:t1], df.iloc[t1:t2], df.iloc[t2:]


def run():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    df = clean(df)
    df = make_targets(df)
    train, val, test = time_split(df)
    train.to_parquet(PROCESSED_DIR / "train.parquet")
    val.to_parquet(PROCESSED_DIR / "val.parquet")
    test.to_parquet(PROCESSED_DIR / "test.parquet")
    print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    print("Label distribution (train):\n", train["label"].value_counts().sort_index())
    print("\nEvent rows merged:", train["has_event"].sum(), "in train split")
    return df


if __name__ == "__main__":
    run()
