import pandas as pd
import requests

from data_sources import LAT, LON

raw = pd.read_csv("data/raw_history.csv", parse_dates=["timestamp"])
start, end = raw["timestamp"].min().date(), raw["timestamp"].max().date()

r = requests.get(
    "https://air-quality-api.open-meteo.com/v1/air-quality",
    params={"latitude": LAT, "longitude": LON, "hourly": "pm2_5,pm10",
            "start_date": start.isoformat(), "end_date": end.isoformat(),
            "timezone": "UTC"},
    timeout=60,
)
r.raise_for_status()
h = r.json()["hourly"]
om = pd.DataFrame({"timestamp": pd.to_datetime(h["time"], utc=True),
                   "om_pm2_5": h["pm2_5"], "om_pm10": h["pm10"]})

m = raw.merge(om, on="timestamp", how="left")
print("Open-Meteo rows:", len(om), "| missing PM2.5:", int(m["om_pm2_5"].isna().sum()))

both = m.dropna(subset=["ow_pm2_5", "om_pm2_5"])
print("hours with both sources:", len(both))
print("correlation of PM2.5:", round(both["ow_pm2_5"].corr(both["om_pm2_5"]), 2))
print("mean PM2.5 -> OpenWeather:", round(both["ow_pm2_5"].mean(), 1),
      "| Open-Meteo:", round(both["om_pm2_5"].mean(), 1))

gap = m[m["ow_pm2_5"].isna()]
print("gap hours that Open-Meteo covers:", int(gap["om_pm2_5"].notna().sum()), "of", len(gap))