import pandas as pd

df = pd.read_csv("data/raw_history.csv", parse_dates=["timestamp"])
miss = df["ow_pm2_5"].isna()
print("hours with no air-quality data:", int(miss.sum()), "of", len(df))

run_id = (miss != miss.shift()).cumsum()
runs = (df[miss].groupby(run_id[miss])
        .agg(start=("timestamp", "min"), end=("timestamp", "max"), hours=("timestamp", "size")))
print(runs.sort_values("hours", ascending=False).to_string(index=False))