import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from make_dataset import make_targets, split_train_forecast

BASE = ["aqi", "temp_c", "precip_mm", "humidity", "uv_index", "wind_speed"]
FEATURES = (
    BASE
    + ["pm2_5", "wind_dir_sin", "wind_dir_cos", "hour_sin", "hour_cos", "day_of_week", "month"]
    + [f"{c}_{s}" for c in BASE for s in ("diff1", "roll3", "roll6", "roll24")]
    + [f"{c}_lag24" for c in BASE]
)


def load_features():
    """Feature Store first; local CSV as a fallback."""
    try:
        import hopsworks
        from dotenv import load_dotenv
        from feature_pipeline import get_feature_groups

        load_dotenv()
        project = hopsworks.login(project=os.getenv("HOPSWORKS_PROJECT"),
                                  api_key_value=os.getenv("HOPSWORKS_API_KEY"))
        _, feat_fg = get_feature_groups(project.get_feature_store())
        df = feat_fg.read()
        print("Loaded features from the Hopsworks Feature Store:", df.shape)
    except Exception as e:
        print("[WARN] Feature Store read failed, using local CSV:", str(e)[:100])
        df = pd.read_csv("data/features_history.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Keep only the continuous hourly history (later hourly-job rows are for forecasting).
    gaps = df["timestamp"].diff() > pd.Timedelta(hours=1)
    if gaps.any():
        first_gap = int(gaps.idxmax())
        print(f"[INFO] ignoring {len(df) - first_gap} rows after a time gap")
        df = df.iloc[:first_gap].copy()
    return df


def main():
    df = make_targets(load_features())
    for c in BASE:
        df[f"{c}_lag24"] = df[c].shift(24)

    data, _ = split_train_forecast(df)
    data = data.dropna(subset=FEATURES + [f"target_{c}" for c in BASE])

    ts = data["timestamp"].sort_values().reset_index(drop=True)
    split_ts = ts.iloc[int(len(ts) * 0.8)]
    train = data[data["timestamp"] < split_ts - pd.Timedelta(hours=24)]   # 24 h gap, no leakage
    val = data[data["timestamp"] >= split_ts]
    print(f"train: {len(train)} rows ({train['timestamp'].min()} to {train['timestamp'].max()})")
    print(f"validation: {len(val)} rows ({val['timestamp'].min()} to {val['timestamp'].max()})")

    results = []
    for c in BASE:
        t = f"target_{c}"
        preds = {"naive (value 24h ago)": val[c].values}
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(train[FEATURES], train[t])
        preds["Ridge"] = ridge.predict(val[FEATURES])
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1,
                                   random_state=42).fit(train[FEATURES], train[t])
        preds["RandomForest"] = rf.predict(val[FEATURES])
        for name, p in preds.items():
            p = np.clip(p, 0, None)
            results.append({"metric": c, "model": name,
                            "RMSE": np.sqrt(mean_squared_error(val[t], p)),
                            "MAE": mean_absolute_error(val[t], p),
                            "R2": r2_score(val[t], p)})

    res = pd.DataFrame(results).round(3)
    os.makedirs("reports", exist_ok=True)
    res.to_csv("reports/metrics_classical.csv", index=False)
    print()
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()