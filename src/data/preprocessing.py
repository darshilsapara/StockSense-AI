import pandas as pd
from src.utils.config import RAW_DATA_PATH, PROCESSED_DATA_PATH


def clean_stock_data():
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_DATA_PATH}")

    df = pd.read_csv(RAW_DATA_PATH)

    required_columns = ["Date", "Open", "High", "Low", "Close", "Volume"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.sort_values("Date")
    df = df.drop_duplicates(subset=["Date"], keep="first")

    df = df.drop(columns=["Unnamed: 0", "Symbol"], errors="ignore")

    numeric_columns = [
        "Open", "High", "Low", "Close", "PrevClose",
        "Volume", "Turnover", "VWAP", "Trades"
    ]
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    df = df.reset_index(drop=True)

    # Recalculate indicators so they are consistent after duplicate removal.
    df["Daily_Return_%"] = df["Close"].pct_change() * 100
    df["MA_20"] = df["Close"].rolling(window=20).mean()
    df["MA_50"] = df["Close"].rolling(window=50).mean()

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)

    print("Data cleaning completed")
    print("Total unique trading dates:", len(df))
    print("\nMissing values:")
    print(df.isnull().sum())

    return df


if __name__ == "__main__":
    clean_stock_data()
