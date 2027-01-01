"""Fill missing hours up to now, without touching rows that already exist.
Air data: OpenWeather history, or Open-Meteo air quality if that request fails."""
import os
import numpy as np
import pandas as pd

from aqi import us_aqi
from backfill import fetch_openweather_air_history
from data_sources import CITY, LAT, LON
from feature_pipeline import RAW_COLUMNS, get_feature_groups, only_new
from features import build_features
from http_utils import get_with_retry
import store

DAYS = int(os.getenv("FILL_DAYS", "40"))


def openmeteo(url, names, **extra):
    r = get_with_retry(url, params={"latitude": LAT, "longitude": LON, "hourly": ",".join(names),
                                    "timezone": "UTC", "past_days": DAYS, "forecast_days": 1, **extra},
                       timeout=60)
    df = pd.DataFrame(r.json()["hourly"])
    df["timestamp"] = pd.to_datetime(df.pop("time"), utc=True)
    return df


def main():
    raw_fg, feat_fg = get_feature_groups(store.project().get_feature_store())
    old = raw_fg.read()[RAW_COLUMNS]
    old["timestamp"] = pd.to_datetime(old["timestamp"], utc=True)
    end = pd.Timestamp.now(tz="UTC").floor("h") - pd.Timedelta(hours=1)   # current hour is the live pipeline's
    wanted = pd.date_range(end - pd.Timedelta(days=DAYS), end, freq="h")
    missing = wanted.difference(pd.DatetimeIndex(old["timestamp"]))
    if not len(missing):
        print("[OK] no missing raw hours")
        add_features(feat_fg, old)
        return

    weather = openmeteo("https://api.open-meteo.com/v1/forecast",
                        ["temperature_2m", "relative_humidity_2m", "precipitation",
                         "wind_speed_10m", "wind_direction_10m", "uv_index"], wind_speed_unit="ms")
    weather = weather.rename(columns={
        "temperature_2m": "om_temp_c", "relative_humidity_2m": "om_humidity", "precipitation": "om_precip_mm",
        "wind_speed_10m": "om_wind_speed", "wind_direction_10m": "om_wind_deg"})
    try:
        # widen by 1 hour each side: with one missing hour, start == end and nothing is requested
        pad = pd.Timedelta(hours=1)
        air = fetch_openweather_air_history((missing.min() - pad).to_pydatetime(), (end + pad).to_pydatetime())
        if air.empty:
            raise ValueError("no rows returned")
        source = "OpenWeather"
    except Exception as e:
        print(f"[WARN] OpenWeather history failed ({str(e)[:60]}); using Open-Meteo air quality")
        air = openmeteo("https://air-quality-api.open-meteo.com/v1/air-quality",
                        ["pm2_5", "pm10", "nitrogen_dioxide", "ozone", "sulphur_dioxide", "carbon_monoxide"])
        air = air.rename(columns={"pm2_5": "ow_pm2_5", "pm10": "ow_pm10", "nitrogen_dioxide": "ow_no2",
                                  "ozone": "ow_o3", "sulphur_dioxide": "ow_so2", "carbon_monoxide": "ow_co"})
        air["ow_aqi_us"] = [us_aqi(a, b) for a, b in zip(air["ow_pm2_5"], air["ow_pm10"])]
        source = "Open-Meteo"

    new = pd.DataFrame({"timestamp": missing}).merge(weather, how="left").merge(air, how="left")
    new["city"] = CITY
    for c in RAW_COLUMNS:
        if c not in new:
            new[c] = np.nan
    numeric = [c for c in RAW_COLUMNS if c not in ("city", "timestamp", "aqicn_station")]
    new[numeric] = new[numeric].astype("float64")
    new["aqicn_station"] = ""
    new = new[RAW_COLUMNS]

    raw_fg.insert(new, write_options={"wait_for_job": False})
    print(f"[OK] filled {len(new)} missing raw hours; air data from {source}")
    add_features(feat_fg, pd.concat([old, new], ignore_index=True))


def add_features(feat_fg, raw):
    """Add a feature row for every raw hour that does not have one yet."""
    raw = raw.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    feats = build_features(raw)
    feats = feats[feats["timestamp"].isin(raw["timestamp"])].drop(columns=["aqicn_station"])
    feats = only_new(feat_fg, feats)
    if len(feats):
        feat_fg.insert(feats, write_options={"wait_for_job": False})
    print(f"[OK] added {len(feats)} feature rows")


if __name__ == "__main__":
    main()