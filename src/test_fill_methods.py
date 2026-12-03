import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from data_sources import LAT, LON

raw = pd.read_csv("data/raw_history.csv", parse_dates=["timestamp"])
start, end = raw["timestamp"].min().date(), raw["timestamp"].max().date()

r = requests.get(
    "https://air-quality-api.open-meteo.com/v1/air-quality",
    params={"latitude": LAT, "longitude": LON, "hourly": "pm2_5",
            "start_date": start.isoformat(), "end_date": end.isoformat(),
            "timezone": "UTC"},
    timeout=60,
)
r.raise_for_status()
h = r.json()["hourly"]
om = pd.DataFrame({"timestamp": pd.to_datetime(h["time"], utc=True), "om_pm2_5": h["pm2_5"]})

m = raw.merge(om, on="timestamp", how="left")
m["hour"] = m["timestamp"].dt.hour
m["day"] = m["timestamp"].dt.date
known = m.dropna(subset=["ow_pm2_5", "om_pm2_5"]).reset_index(drop=True)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


res = {"hour-of-day median": [], "Open-Meteo only": [], "Open-Meteo + hour median": []}
for tr, te in GroupKFold(n_splits=6).split(known, groups=known["day"]):
    a, b = known.iloc[tr].copy(), known.iloc[te].copy()
    hm = a.groupby("hour")["ow_pm2_5"].median()
    a["hm"], b["hm"] = a["hour"].map(hm), b["hour"].map(hm)

    res["hour-of-day median"].append(rmse(b["ow_pm2_5"], b["hm"]))

    lr = LinearRegression().fit(a[["om_pm2_5"]], a["ow_pm2_5"])
    res["Open-Meteo only"].append(rmse(b["ow_pm2_5"], lr.predict(b[["om_pm2_5"]])))

    lr2 = LinearRegression().fit(a[["om_pm2_5", "hm"]], a["ow_pm2_5"])
    res["Open-Meteo + hour median"].append(rmse(b["ow_pm2_5"], lr2.predict(b[["om_pm2_5", "hm"]])))

print(f"PM2.5 standard deviation (for scale): {known['ow_pm2_5'].std():.1f}")
for name, errs in res.items():
    print(f"{name:28} RMSE {np.mean(errs):.1f}")