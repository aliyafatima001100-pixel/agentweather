import numpy as np
import pandas as pd

CITY = "Karachi"
METRICS = ["aqi", "temp_c", "precip_mm", "humidity", "uv_index", "wind_speed"]

# Fusion by source priority: the first source with a value wins.
# The raw per-source columns (ow_*, aqicn_*) are kept as separate features too.
FUSION_PRIORITY = {
    "aqi": ["aqicn_aqi", "ow_aqi_us"],
    "pm2_5": ["ow_pm2_5"],
    "temp_c": ["ow_temp_c", "om_temp_c"],
    "humidity": ["ow_humidity", "om_humidity"],
    "precip_mm": ["ow_precip_mm_1h", "om_precip_mm"],
    "wind_speed": ["ow_wind_speed", "om_wind_speed"],
    "wind_dir": ["ow_wind_deg", "om_wind_deg"],
    "uv_index": ["uv_index"],
}


def fuse(df):
    out = df.copy()
    for fused, sources in FUSION_PRIORITY.items():
        cols = [c for c in sources if c in out.columns]
        out[fused] = out[cols].bfill(axis=1).iloc[:, 0] if cols else np.nan
    return out


def impute(df):
    """Documented imputation strategy:
    1. Put the data on a complete hourly grid (missing hours become NaN rows).
    2. Precipitation: missing -> 0 mm (no rain report is treated as no rain).
    3. Other metrics: time interpolation for gaps up to 6 hours,
       then forward-fill up to 3 hours at the edges,
       then the median of the same hour of day as a last resort.
    4. Wind direction is imputed as sin/cos (350 and 10 degrees are close).
    5. was_imputed = 1 marks any hour that had a missing value.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.drop_duplicates("timestamp", keep="last").set_index("timestamp").sort_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq="h")
    df = df.reindex(full)
    df.index.name = "timestamp"

    rad = np.deg2rad(df["wind_dir"])
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)

    cols = METRICS + ["pm2_5", "wind_dir_sin", "wind_dir_cos"]
    df["was_imputed"] = df[cols].isna().any(axis=1).astype(int)

    df["precip_mm"] = df["precip_mm"].fillna(0.0)
    for c in cols:
        if c == "precip_mm":
            continue
        df[c] = df[c].interpolate(method="time", limit=6, limit_area="inside")
        df[c] = df[c].ffill(limit=3)
        df[c] = df[c].fillna(df.groupby(df.index.hour)[c].transform("median"))

    df["wind_dir"] = np.rad2deg(np.arctan2(df["wind_dir_sin"], df["wind_dir_cos"])) % 360
    return df


def add_features(df):
    """Time features plus derived features (rate of change, rolling averages)."""
    df = df.copy()
    idx = df.index
    df["hour"] = idx.hour
    df["day_of_week"] = idx.dayofweek
    df["month"] = idx.month
    df["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    for c in METRICS:
        df[f"{c}_diff1"] = df[c].diff().fillna(0.0)
        for w in (3, 6, 24):
            df[f"{c}_roll{w}"] = df[c].rolling(w, min_periods=1).mean()
    return df


def build_features(raw_df):
    df = add_features(impute(fuse(raw_df)))
    df["city"] = CITY
    return df.reset_index()


if __name__ == "__main__":
    # Self-test with fake data: no API needed.
    n = 72
    rng = pd.date_range("2026-11-20", periods=n, freq="h", tz="UTC")
    demo = pd.DataFrame({
        "timestamp": rng,
        "aqicn_aqi": np.random.randint(80, 200, n).astype(float),
        "ow_pm2_5": np.random.uniform(20, 90, n),
        "ow_temp_c": np.random.uniform(22, 32, n),
        "ow_humidity": np.random.uniform(40, 80, n),
        "ow_precip_mm_1h": np.zeros(n),
        "ow_wind_speed": np.random.uniform(1, 8, n),
        "ow_wind_deg": np.random.uniform(0, 360, n),
        "uv_index": np.random.uniform(0, 9, n),
    })
    demo.loc[10:13, "aqicn_aqi"] = np.nan      # a sensor gap
    demo = demo.drop(index=[30, 31])           # two whole missing hours

    out = build_features(demo)
    print("rows:", len(out), "| columns:", len(out.shape and out.columns))
    print("imputed hours:", int(out["was_imputed"].sum()))
    print("remaining NaN cells:", int(out.isna().sum().sum()))
    print(out[["timestamp", "aqi", "temp_c", "was_imputed", "aqi_roll6"]].iloc[8:16])
    nan_cols = out.isna().sum()
    print(nan_cols[nan_cols > 0])