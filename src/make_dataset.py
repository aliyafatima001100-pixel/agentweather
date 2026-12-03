import numpy as np
import pandas as pd

HORIZON = 24
TARGET_BASE = ["aqi", "temp_c", "precip_mm", "humidity", "uv_index",
               "wind_speed", "wind_dir_sin", "wind_dir_cos"]


def make_targets(df):
    """Target = the value 24 hours ahead. Needs a complete hourly grid (impute() guarantees it)."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    for c in TARGET_BASE:
        df[f"target_{c}"] = df[c].shift(-HORIZON)
    future_precip = df["precip_mm"].shift(-HORIZON)
    df["target_rain"] = (future_precip > 0.1).astype(float)      # rain / no rain
    df.loc[future_precip.isna(), "target_rain"] = np.nan
    rain_flag = (df["precip_mm"] > 0.1).astype(float)
    df["target_rain_day"] = rain_flag[::-1].rolling(HORIZON, min_periods=HORIZON).max()[::-1].shift(-1)
    df["target_imputed"] = df["was_imputed"].shift(-HORIZON)
    return df


def split_train_forecast(df):
    has_target = df["target_aqi"].notna()
    forecast_rows = df[~has_target]                              # newest 24 hours
    train_rows = df[has_target & (df["was_imputed"] == 0) & (df["target_imputed"] == 0)]
    return train_rows, forecast_rows


if __name__ == "__main__":
    df = pd.read_csv("data/features_history.csv", parse_dates=["timestamp"])
    df = make_targets(df)
    train, forecast = split_train_forecast(df)
    train.to_csv("data/train.csv", index=False)
    forecast.to_csv("data/forecast_input.csv", index=False)
    print("all rows:", len(df))
    print("training rows:", len(train),
          "| dropped (imputed hour or imputed target):",
          int(df["target_aqi"].notna().sum()) - len(train))
    print("forecast-only rows:", len(forecast),
          "| from", forecast["timestamp"].min(), "to", forecast["timestamp"].max())
    print("training period:", train["timestamp"].min(), "to", train["timestamp"].max())
    print("rain share of hours:", round(train["target_rain"].mean(), 3))
    print("rain-in-next-24h share:", round(train["target_rain_day"].mean(), 3))