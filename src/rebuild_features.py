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
    try:
        stored = len(feat_fg.read())
    except Exception as e:      # a brand-new table has nothing to read
        print(f"[INFO] new feature table ({str(e)[:80]})")
        stored = 0
    if stored:
        raise SystemExit(f"The feature table already has {stored} rows; run fill_gap.py instead")
    feats = build_features(raw)
    feats = feats[feats["timestamp"].isin(raw["timestamp"])].drop(columns=["aqicn_station"])
    print(f"Raw rows: {len(raw)} | feature rows: {len(feats)} | up to {feats['timestamp'].max()}")
    feat_fg.insert(feats, write_options={"wait_for_job": True})


if __name__ == "__main__":
    main()
