import numpy as np
import pandas as pd

from src.utils.config import (
    PROCESSED_DATA_PATH,
    FEATURE_DATA_PATH,
    TARGET_REGRESSION,
    TARGET_CLASSIFICATION,
)


def calculate_rsi(series, window=14):
    delta = series.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    average_gain = gains.rolling(window=window).mean()
    average_loss = losses.rolling(window=window).mean()

    relative_strength = average_gain / average_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + relative_strength))

    # A period with gains and no losses has RSI 100.
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100)
    # A period with no gains and no losses has neutral RSI 50.
    rsi = rsi.mask((average_loss == 0) & (average_gain == 0), 50)
    return rsi


def create_features():
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            "Processed data not found. Run `python main.py --clean` first."
        )

    df = pd.read_csv(PROCESSED_DATA_PATH, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # Features available after the current trading day's close.
    df["Return_1D"] = df["Close"].pct_change()
    df["Return_2D"] = df["Close"].pct_change(2)
    df["Return_3D"] = df["Close"].pct_change(3)
    df["Return_5D"] = df["Close"].pct_change(5)
    df["Return_10D"] = df["Close"].pct_change(10)

    df["MA_5"] = df["Close"].rolling(5).mean()
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["MA_50"] = df["Close"].rolling(50).mean()

    df["Price_to_MA_5"] = df["Close"] / df["MA_5"] - 1
    df["Price_to_MA_20"] = df["Close"] / df["MA_20"] - 1
    df["Price_to_MA_50"] = df["Close"] / df["MA_50"] - 1

    df["Volatility_5D"] = df["Return_1D"].rolling(5).std()
    df["Volatility_20D"] = df["Return_1D"].rolling(20).std()

    df["RSI_14"] = calculate_rsi(df["Close"], 14)
    df["Intraday_Range"] = (df["High"] - df["Low"]) / df["Close"].replace(0, np.nan)
    df["Open_Close_Return"] = (df["Close"] - df["Open"]) / df["Open"].replace(0, np.nan)
    df["Volume_Change"] = df["Volume"].pct_change()
    df["Volume_MA_20"] = df["Volume"].rolling(20).mean()
    df["Volume_Ratio_20"] = df["Volume"] / df["Volume_MA_20"]

    # Targets: next trading session's close and direction.
    next_close = df["Close"].shift(-1)
    df[TARGET_REGRESSION] = next_close
    df[TARGET_CLASSIFICATION] = np.where(
        next_close.notna(),
        (next_close > df["Close"]).astype(int),
        np.nan
    )

    # Trades has many missing values in the supplied file, so it is not used.
    feature_columns = [
        "Open", "High", "Low", "Close", "Volume", "Turnover", "VWAP",
        "Return_1D", "Return_2D", "Return_3D", "Return_5D", "Return_10D",
        "MA_5", "MA_20", "MA_50",
        "Price_to_MA_5", "Price_to_MA_20", "Price_to_MA_50",
        "Volatility_5D", "Volatility_20D", "RSI_14",
        "Intraday_Range", "Open_Close_Return",
        "Volume_Change", "Volume_Ratio_20",
    ]

    feature_columns = [col for col in feature_columns if col in df.columns]
    # Keep the most recent feature row even though its next-session target is unknown.
    # Training code will use only rows with known targets.
    model_df = df[["Date"] + feature_columns + [
        TARGET_REGRESSION, TARGET_CLASSIFICATION
    ]].replace([np.inf, -np.inf], np.nan)
    model_df = model_df.dropna(subset=feature_columns).reset_index(drop=True)
    known_target = model_df[TARGET_REGRESSION].notna()
    model_df.loc[known_target, TARGET_CLASSIFICATION] = (
        model_df.loc[known_target, TARGET_CLASSIFICATION].astype(int)
    )

    FEATURE_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    model_df.to_csv(FEATURE_DATA_PATH, index=False)

    print("Feature engineering completed")
    print("Rows available for modelling:", len(model_df))
    print("Features:", len(feature_columns))
    print("Saved:", FEATURE_DATA_PATH)

    return model_df, feature_columns


if __name__ == "__main__":
    create_features()
