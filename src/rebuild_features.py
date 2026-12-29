"""Run once: rebuild every feature row from raw_observations into the new feature group."""
import pandas as pd

import store
from feature_pipeline import RAW_COLUMNS, get_feature_groups
from features import build_features


def main():
    raw_fg, feat_fg = get_feature_groups(store.project().get_feature_store())
    raw = raw_fg.read()[RAW_COLUMNS]
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw = raw.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    feats = build_features(raw).drop(columns=["aqicn_station"])
    print(f"Raw rows: {len(raw)} | feature rows: {len(feats)} | up to {feats['timestamp'].max()}")
    feat_fg.insert(feats, write_options={"wait_for_job": False})


if __name__ == "__main__":
    main()
