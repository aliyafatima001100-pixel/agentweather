import os
from datetime import datetime, timezone
from aqi import us_aqi
from http_utils import get_with_retry
import requests
from dotenv import load_dotenv

load_dotenv()

LAT, LON = 24.8607, 67.0011          # Karachi
CITY = "Karachi"
TIMEOUT = 20

OPENWEATHER_KEY = os.getenv("OPENWEATHER_API_KEY")
AQICN_TOKEN = os.getenv("AQICN_TOKEN")


def fetch_openweather_current():
    """Free 'Current weather' API: temperature, humidity, wind, rain."""
    r = get_with_retry(
        "https://api.openweathermap.org/data/2.5/weather",
        params={"lat": LAT, "lon": LON, "appid": OPENWEATHER_KEY, "units": "metric"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    d = r.json()
    return {
        "ow_temp_c": d["main"]["temp"],
        "ow_humidity": d["main"]["humidity"],
        "ow_wind_speed": d["wind"]["speed"],            # m/s
        "ow_wind_deg": d["wind"].get("deg"),
        "ow_precip_mm_1h": d.get("rain", {}).get("1h", 0.0),
    }


def fetch_openweather_air():
    """Free 'Air Pollution' API: pollutant concentrations."""
    r = get_with_retry(
        "https://api.openweathermap.org/data/2.5/air_pollution",
        params={"lat": LAT, "lon": LON, "appid": OPENWEATHER_KEY},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    item = r.json()["list"][0]
    comp = item["components"]
    return {
        "ow_aqi_index": item["main"]["aqi"],            # 1 (good) to 5 (very poor)
        "ow_pm2_5": comp.get("pm2_5"),
        "ow_pm10": comp.get("pm10"),
        "ow_no2": comp.get("no2"),
        "ow_o3": comp.get("o3"),
        "ow_so2": comp.get("so2"),
        "ow_co": comp.get("co"),
    }


AQICN_STATION = "@11790"   # Karachi US Consulate (change if a live station is found)


def fetch_aqicn(max_age_hours=6):
    """AQICN reading, rejected when the station data is stale."""
    r = get_with_retry(f"https://api.waqi.info/feed/{AQICN_STATION}/",
                     params={"token": AQICN_TOKEN}, timeout=TIMEOUT)
    r.raise_for_status()
    body = r.json()
    if body.get("status") != "ok":
        raise RuntimeError(f"AQICN error: {body}")
    d = body["data"]
    iso = d.get("time", {}).get("iso")
    if iso:
        age = datetime.now(timezone.utc) - datetime.fromisoformat(iso)
        if age.total_seconds() > max_age_hours * 3600:
            raise RuntimeError(f"AQICN station is stale (last update {iso}); ignored")
    if not isinstance(d.get("aqi"), (int, float)):
        raise RuntimeError("AQICN returned no numeric AQI")
    iaqi = d.get("iaqi", {})
    return {
        "aqicn_aqi": d["aqi"],
        "aqicn_pm25": iaqi.get("pm25", {}).get("v"),
        "aqicn_station": d.get("city", {}).get("name"),
    }

def fetch_openmeteo():
    """Open-Meteo (free, no key): weather plus UV for the current UTC hour."""
    r = get_with_retry(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": LAT, "longitude": LON,
            "hourly": "temperature_2m,relative_humidity_2m,precipitation,"
                      "wind_speed_10m,wind_direction_10m,uv_index",
            "wind_speed_unit": "ms",
            "timezone": "UTC", "past_days": 1, "forecast_days": 1,
        },
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    h = r.json()["hourly"]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:00")
    i = h["time"].index(now)
    return {
        "om_temp_c": h["temperature_2m"][i],
        "om_humidity": h["relative_humidity_2m"][i],
        "om_precip_mm": h["precipitation"][i],
        "om_wind_speed": h["wind_speed_10m"][i],
        "om_wind_deg": h["wind_direction_10m"][i],
        "uv_index": h["uv_index"][i],
    }

def fetch_all():
    """Call every source. A failure in one must not stop the others."""
    record = {"timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:00")}
    for name, fn in [
        ("openweather_current", fetch_openweather_current),
        ("openweather_air", fetch_openweather_air),
        ("aqicn", fetch_aqicn),
        ("openmeteo", fetch_openmeteo),
    ]:
        try:
            record.update(fn())
        except Exception as e:
            print(f"[WARN] {name} failed: {e}")
        record["ow_aqi_us"] = us_aqi(record.get("ow_pm2_5"), record.get("ow_pm10"))
    return record


if __name__ == "__main__":
    for k, v in fetch_all().items():
        print(f"{k:20} {v}")