"""Shows whether new data is reaching Hopsworks. Run from the project folder."""
import os

import hopsworks
import pandas as pd
from dotenv import load_dotenv

from feature_pipeline import get_feature_groups

load_dotenv()
project = hopsworks.login(project=os.getenv("HOPSWORKS_PROJECT"),
                          api_key_value=os.getenv("HOPSWORKS_API_KEY"))
now = pd.Timestamp.now(tz="UTC").floor("h")
for name, fg in zip(("raw data", "features"), get_feature_groups(project.get_feature_store())):
    have = pd.DatetimeIndex(pd.to_datetime(fg.read()["timestamp"], utc=True)).tz_convert(now.tz)
    missing = pd.date_range(pd.Timestamp("2026-12-20", tz=now.tz), now, freq="h").difference(have)
    print(f"{name}: newest {have.max()} | missing hours since 20 Dec: {len(missing)}")
    if len(missing):
        print("  first missing:", missing.min(), "| last missing:", missing.max())