"""Loading and cleaning of the UCI Wine Quality data."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TARGET = "quality"
RANDOM_STATE = 42


def load_raw() -> pd.DataFrame:
    """Read the red and white files and add an `is_red` indicator."""
    frames = []
    for colour, is_red in (("red", 1), ("white", 0)):
        df = pd.read_csv(DATA_DIR / f"winequality-{colour}.csv", sep=";")
        df["is_red"] = is_red
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip().replace(" ", "_") for c in df.columns]
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows (before any split, to avoid train/test leakage)."""
    return df.drop_duplicates().reset_index(drop=True)


def iqr_outlier_counts(df: pd.DataFrame) -> pd.Series:
    """Number of values outside 1.5 * IQR for each physicochemical column."""
    x = df.drop(columns=[TARGET, "is_red"])
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    return ((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum().sort_values(ascending=False)
