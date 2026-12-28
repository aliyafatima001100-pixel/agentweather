import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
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

    # Put the data on a full hourly grid so shift(24) always means 24 hours.
    # Missing hours stay NaN, so rows that depend on them are dropped later
    # instead of throwing away everything after the first gap.
    df = df.drop_duplicates("timestamp", keep="last").set_index("timestamp").asfreq("h")
    missing = int(df["was_imputed"].isna().sum())
    if missing:
        print(f"[INFO] {missing} hours missing from the Feature Store")
    return df.reset_index()


def new_ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


def new_forest():
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42)


def score(metric, model, actual, pred):
    return {"metric": metric, "model": model,
            "RMSE": np.sqrt(mean_squared_error(actual, pred)),
            "MAE": mean_absolute_error(actual, pred),
            "R2": r2_score(actual, pred)}


def evaluate_rain(train, val):
    """Probability of rain (> 0.1 mm) in the hour 24 h ahead. RMSE squared = Brier score."""
    y_train, y_val = train["target_rain"], val["target_rain"]
    print(f"rain hours: train {int(y_train.sum())}, validation {int(y_val.sum())}")
    preds = {"naive (rain 24h ago)": (val["precip_mm"] > 0.1).astype(float),
             "base rate": np.full(len(val), y_train.mean())}
    if y_train.nunique() > 1:
        logit = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=20,
                                        n_jobs=-1, random_state=42)
        for name, m in (("LogisticRegression", logit), ("RandomForest", forest)):
            preds[name] = m.fit(train[FEATURES], y_train).predict_proba(val[FEATURES])[:, 1]
    return [score("rain_probability", n, y_val, p) for n, p in preds.items()]


def evaluate_wind_dir(train, val):
    """Direction is predicted as sin/cos; errors are in degrees on the circle."""
    parts = ["wind_dir_sin", "wind_dir_cos"]
    targets = [f"target_{p}" for p in parts]
    actual = val[targets].to_numpy()
    preds = {"naive (value 24h ago)": val[parts].to_numpy()}
    for name, m in (("Ridge", new_ridge()), ("RandomForest", new_forest())):
        preds[name] = m.fit(train[FEATURES], train[targets]).predict(val[FEATURES])
    out = []
    for name, p in preds.items():
        diff = np.arctan2(p[:, 0], p[:, 1]) - np.arctan2(actual[:, 0], actual[:, 1])
        err = np.rad2deg(np.angle(np.exp(1j * diff)))
        out.append({"metric": "wind_dir (degrees)", "model": name,
                    "RMSE": np.sqrt(np.mean(err ** 2)), "MAE": np.mean(np.abs(err)),
                    "R2": r2_score(actual, p)})     # R2 of the sin/cos components
    return out


def prepare():
    """Features, targets and the time-based split, shared by all training scripts."""
    df = make_targets(load_features())
    for c in BASE:
        df[f"{c}_lag24"] = df[c].shift(24)

    data, _ = split_train_forecast(df)
    needed = [f"target_{c}" for c in BASE + ["rain", "wind_dir_sin", "wind_dir_cos"]]
    data = data.dropna(subset=FEATURES + needed)

    ts = data["timestamp"].sort_values().reset_index(drop=True)
    split_ts = ts.iloc[int(len(ts) * 0.8)]
    train = data[data["timestamp"] < split_ts - pd.Timedelta(hours=24)]   # 24 h gap, no leakage
    val = data[data["timestamp"] >= split_ts]
    print(f"train: {len(train)} rows ({train['timestamp'].min()} to {train['timestamp'].max()})")
    print(f"validation: {len(val)} rows ({val['timestamp'].min()} to {val['timestamp'].max()})")

    return df, train, val


def main():
    df, train, val = prepare()

    results = []
    for c in BASE:
        t = f"target_{c}"
        preds = {"naive (value 24h ago)": val[c].values}
        change = train[t] - train[c]        # "delta" models learn the change from now
        for name, make in (("Ridge", new_ridge), ("RandomForest", new_forest)):
            preds[name] = make().fit(train[FEATURES], train[t]).predict(val[FEATURES])
            delta = make().fit(train[FEATURES], change)
            preds[f"{name} (delta)"] = val[c].values + delta.predict(val[FEATURES])
        for name, p in preds.items():
            p = np.clip(p, 0, None)
            results.append(score(c, name, val[t], p))

    results += evaluate_rain(train, val) + evaluate_wind_dir(train, val)

    res = pd.DataFrame(results).round(3)
    os.makedirs("reports", exist_ok=True)
    res.to_csv("reports/metrics_classical.csv", index=False)
    print()
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()