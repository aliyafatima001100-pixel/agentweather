import os
import time
from datetime import datetime, timedelta, timezone
from http_utils import get_with_retry
import hopsworks
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from aqi import us_aqi
from data_sources import CITY, LAT, LON, OPENWEATHER_KEY
from feature_pipeline import RAW_COLUMNS, get_feature_groups
from features import build_features

load_dotenv()
DAYS = int(os.getenv("BACKFILL_DAYS", "90"))


def fetch_openmeteo_history(start, end):
    """Open-Meteo Historical Forecast API: weather + UV, hourly, in UTC."""
    r = requests.get(
        "https://historical-forecast-api.open-meteo.com/v1/forecast",
        params={
            "latitude": LAT, "longitude": LON,
            "start_date": start.isoformat(), "end_date": end.isoformat(),
            "hourly": "temperature_2m,relative_humidity_2m,precipitation,"
                      "wind_speed_10m,wind_direction_10m,uv_index",
            "wind_speed_unit": "ms", "timezone": "UTC",
        },
        timeout=60,
    )
    r.raise_for_status()
    h = r.json()["hourly"]
    return pd.DataFrame({
        "timestamp": pd.to_datetime(h["time"], utc=True),
        "om_temp_c": h["temperature_2m"],
        "om_humidity": h["relative_humidity_2m"],
        "om_precip_mm": h["precipitation"],
        "om_wind_speed": h["wind_speed_10m"],
        "om_wind_deg": h["wind_direction_10m"],
        "uv_index": h["uv_index"],
    })


def fetch_openweather_air_history(start_dt, end_dt):
    """OpenWeather Air Pollution history, fetched in 30-day chunks."""
    rows, cur = [], start_dt
    while cur < end_dt:
        nxt = min(cur + timedelta(days=30), end_dt)
        r = requests.get(
            "https://api.openweathermap.org/data/2.5/air_pollution/history",
            params={"lat": LAT, "lon": LON, "start": int(cur.timestamp()),
                    "end": int(nxt.timestamp()), "appid": OPENWEATHER_KEY},
            timeout=60,
        )
        r.raise_for_status()
        for it in r.json().get("list", []):
            c = it["components"]
            rows.append({
                "timestamp": pd.to_datetime(it["dt"], unit="s", utc=True),
                "ow_aqi_index": it["main"]["aqi"],
                "ow_pm2_5": c.get("pm2_5"), "ow_pm10": c.get("pm10"),
                "ow_no2": c.get("no2"), "ow_o3": c.get("o3"),
                "ow_so2": c.get("so2"), "ow_co": c.get("co"),
                "ow_aqi_us": us_aqi(c.get("pm2_5"), c.get("pm10")),
            })
        cur = nxt
        time.sleep(1)
    return pd.DataFrame(rows).drop_duplicates("timestamp")


def main():
    end_day = datetime.now(timezone.utc).date() - timedelta(days=1)   # yesterday
    start_day = end_day - timedelta(days=DAYS - 1)
    start_dt = datetime.combine(start_day, datetime.min.time(), tzinfo=timezone.utc)
    end_dt = datetime.combine(end_day, datetime.max.time(), tzinfo=timezone.utc)
    print(f"Backfilling {start_day} to {end_day} ({DAYS} days)")

    om = fetch_openmeteo_history(start_day, end_day)
    air = fetch_openweather_air_history(start_dt, end_dt)
    print(f"Open-Meteo rows: {len(om)} | OpenWeather air rows: {len(air)}")

    raw = om.merge(air, on="timestamp", how="outer").sort_values("timestamp")
    raw["city"] = CITY
    for col in RAW_COLUMNS:
        if col not in raw.columns:
            raw[col] = np.nan
    num_cols = [c for c in RAW_COLUMNS if c not in ("city", "timestamp", "aqicn_station")]
    raw[num_cols] = raw[num_cols].astype("float64")
    raw["aqicn_station"] = ""          # no live AQICN station for Karachi
    raw = raw[RAW_COLUMNS].reset_index(drop=True)
    os.makedirs("data", exist_ok=True)
    raw.to_csv("data/raw_history.csv", index=False)
    build_features(raw).to_csv("data/features_history.csv", index=False)
    print("Saved local copies in data/")

    project = hopsworks.login(project=os.getenv("HOPSWORKS_PROJECT"),
                              api_key_value=os.getenv("HOPSWORKS_API_KEY"))
    fs = project.get_feature_store()
    raw_fg, feat_fg = get_feature_groups(fs)

    raw_fg.insert(raw, write_options={"wait_for_job": False})

    feats = build_features(raw).drop(columns=["aqicn_station"])
    print(f"Feature rows: {len(feats)} | imputed hours: {int(feats['was_imputed'].sum())}")
    feat_fg.insert(feats, write_options={"wait_for_job": False})
    print("[OK] backfill submitted")


if __name__ == "__main__":
    main()