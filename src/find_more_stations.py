import os
import requests
from dotenv import load_dotenv

load_dotenv()
token = os.getenv("AQICN_TOKEN")

# Bounding box around Karachi: lat1,lng1,lat2,lng2
r = requests.get("https://api.waqi.info/map/bounds/",
                 params={"token": token, "latlng": "24.70,66.80,25.20,67.40"}, timeout=20)
for s in r.json().get("data", []):
    print(s.get("uid"), "|", s.get("station", {}).get("name"), "| aqi:", s.get("aqi"),
          "|", s.get("station", {}).get("time"))