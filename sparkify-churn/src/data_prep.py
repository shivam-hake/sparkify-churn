"""
data_prep.py  (Step 1)
Load the raw Sparkify event log, clean it, and create the churn label.

Input : data/raw/mini_sparkify_event_data.json  (one JSON object per line = one event)
Output: data/processed/events_clean.parquet
"""
import zipfile
import pandas as pd
from config import RAW_FILE, RAW_ZIP, CLEAN_FILE


def ensure_raw_file():
    """The JSON is shipped zipped to keep the project small. Unzip it on first run."""
    if RAW_FILE.exists():
        return
    if not RAW_ZIP.exists():
        raise FileNotFoundError(
            f"Dataset not found. Put mini_sparkify_event_data.json in {RAW_FILE.parent}"
        )
    print("Unzipping dataset (first run only)...")
    with zipfile.ZipFile(RAW_ZIP) as z:
        z.extractall(RAW_FILE.parent)


def load_raw() -> pd.DataFrame:
    ensure_raw_file()
    # lines=True because every line is a separate JSON event
    return pd.read_json(RAW_FILE, lines=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    n0 = len(df)

    # 1) Guests and logged-out visitors have an empty userId -> they cannot be tracked
    df = df[df["userId"].astype(str).str.strip() != ""].copy()
    df["userId"] = df["userId"].astype(str)

    # 2) Timestamps are milliseconds since 1970 -> convert to datetime
    df["ts"] = pd.to_datetime(df["ts"], unit="ms")
    df["registration"] = pd.to_datetime(df["registration"], unit="ms")

    # 3) Keep only the columns we use (saves memory on an 8 GB laptop)
    keep = ["userId", "ts", "sessionId", "page", "level", "song", "artist",
            "length", "registration", "gender", "userAgent"]
    df = df[keep]

    df = df.sort_values(["userId", "ts"]).reset_index(drop=True)
    print(f"Rows: {n0:,} raw -> {len(df):,} after removing anonymous events")
    return df


def add_churn_label(df: pd.DataFrame) -> pd.DataFrame:
    """A user has churned if they ever reached the 'Cancellation Confirmation' page."""
    churned_users = df.loc[df["page"] == "Cancellation Confirmation", "userId"].unique()
    df["churn"] = df["userId"].isin(churned_users).astype(int)
    n_users = df["userId"].nunique()
    print(f"Users: {n_users} | churned: {len(churned_users)} "
          f"({len(churned_users) / n_users:.1%})")
    return df


def main():
    df = load_raw()
    df = clean(df)
    df = add_churn_label(df)
    df.to_parquet(CLEAN_FILE, index=False)
    print(f"Saved clean events -> {CLEAN_FILE}")


if __name__ == "__main__":
    main()
