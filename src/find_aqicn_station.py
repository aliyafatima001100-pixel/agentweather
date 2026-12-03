import os
import requests
from dotenv import load_dotenv

load_dotenv()
token = os.getenv("AQICN_TOKEN")

# 1. What does the plain city feed return?
r = requests.get("https://api.waqi.info/feed/karachi/", params={"token": token}, timeout=20)
d = r.json().get("data", {})
if isinstance(d, dict):
    print("feed/karachi ->", d.get("city", {}).get("name"), "| aqi:", d.get("aqi"),
          "| time:", d.get("time", {}).get("s"))

# 2. List all stations matching the keyword
r = requests.get("https://api.waqi.info/search/",
                 params={"token": token, "keyword": "karachi"}, timeout=20)
print()
for s in r.json().get("data", []):
    print(s["uid"], "|", s["station"]["name"], "| aqi:", s["aqi"], "| time:", s["time"]["stime"])