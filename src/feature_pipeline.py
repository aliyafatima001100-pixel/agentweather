import os

import hopsworks
import pandas as pd
from dotenv import load_dotenv

from data_sources import CITY, fetch_all
from features import build_features

load_dotenv()

FG_VERSION =4 
FEATURE_VERSION = 6   # updating a stored row crashes the Hudi job, so rows are only ever added
HISTORY_HOURS = 72   # history used for imputation and rolling features

# Fixed schema, so every row has the same columns even when a source fails.
RAW_COLUMNS = [
    "city", "timestamp",
    "ow_temp_c", "ow_humidity", "ow_wind_speed", "ow_wind_deg", "ow_precip_mm_1h",
    "ow_aqi_index", "ow_pm2_5", "ow_pm10", "ow_no2", "ow_o3", "ow_so2", "ow_co",
    "ow_aqi_us", "aqicn_aqi", "aqicn_pm25", "aqicn_station",
    "om_temp_c", "om_humidity", "om_precip_mm", "om_wind_speed", "om_wind_deg",
    "uv_index",
]


def get_feature_groups(fs):
    raw_fg = fs.get_or_create_feature_group(
        name="raw_observations", version=FG_VERSION,
        primary_key=["city", "timestamp"], event_time="timestamp",
        description="Raw hourly weather and air-quality observations for Karachi (per-source columns kept)",
        time_travel_format="HUDI",
    )
    feat_fg = fs.get_or_create_feature_group(
        name="weather_features", version=FEATURE_VERSION,
        primary_key=["city", "timestamp"], event_time="timestamp",
        description="Fused, imputed and engineered hourly features for Karachi",
        time_travel_format="HUDI",
    )
    return raw_fg, feat_fg


def make_raw_row():
    rec = fetch_all()
    row = {col: None for col in RAW_COLUMNS}
    row.update({k: v for k, v in rec.items() if k in RAW_COLUMNS})
    row["city"] = CITY
    row["timestamp"] = pd.to_datetime(rec["timestamp_utc"], utc=True)
    df = pd.DataFrame([row])
    num_cols = [c for c in RAW_COLUMNS if c not in ("city", "timestamp", "aqicn_station")]
    df[num_cols] = df[num_cols].astype("float64")
    df["aqicn_station"] = df["aqicn_station"].fillna("").astype(str)
    return df[RAW_COLUMNS]


def only_new(feat_fg, feats):
    """Drop hours the feature table already holds: re-sending one would be an update."""
    stored = pd.DatetimeIndex(pd.to_datetime(feat_fg.read()["timestamp"], utc=True))
    return feats[~feats["timestamp"].isin(stored)]


def main():
    new_row = make_raw_row()

    project = hopsworks.login(
        project=os.getenv("HOPSWORKS_PROJECT"),
        api_key_value=os.getenv("HOPSWORKS_API_KEY"),
    )
    fs = project.get_feature_store()
    raw_fg, feat_fg = get_feature_groups(fs)

    # Read history BEFORE inserting, so we do not depend on the insert finishing.
    # A failed read stops the run: carrying on would build features without history.
    history = raw_fg.read()

    # Updating an existing row crashes the Hopsworks (Hudi) job, so only add new hours.
    if len(history) and pd.to_datetime(history["timestamp"], utc=True).eq(new_row["timestamp"].iloc[0]).any():
        print("[OK] this hour is already stored; nothing to do")
        return

    raw_fg.insert(new_row, write_options={"wait_for_job": False})

    if len(history):
        history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True)
        all_raw = pd.concat([history[RAW_COLUMNS], new_row], ignore_index=True)
    else:
        all_raw = new_row.copy()
    all_raw["timestamp"] = pd.to_datetime(all_raw["timestamp"], utc=True)
    newest = all_raw["timestamp"].max()
    window = all_raw[all_raw["timestamp"] >= newest - pd.Timedelta(hours=HISTORY_HOURS)]

    feats = build_features(window)
    latest = feats[feats["timestamp"] == feats["timestamp"].max()].drop(columns=["aqicn_station"])
    latest = only_new(feat_fg, latest)
    if len(latest):
        feat_fg.insert(latest, write_options={"wait_for_job": False})
    print(f"[OK] stored raw row and {len(latest)} feature row for {newest}")


if __name__ == "__main__":
    main()