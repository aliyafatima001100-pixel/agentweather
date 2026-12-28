import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "reports/eda"
os.makedirs(OUT, exist_ok=True)

METRICS = {
    "aqi": "AQI (US scale)",
    "temp_c": "Temperature (°C)",
    "precip_mm": "Precipitation (mm per hour)",
    "humidity": "Relative humidity (%)",
    "uv_index": "UV index",
    "wind_speed": "Wind speed (m/s)",
}

full = pd.read_csv("data/features_history.csv", parse_dates=["timestamp"])
full = full.sort_values("timestamp").set_index("timestamp")
full["hour_local"] = full.index.tz_convert("Asia/Karachi").hour      # Karachi is UTC+5
full["month"] = full.index.month
meas = full[full["was_imputed"] == 0]       # only hours that were really measured

rows = []
for col, label in METRICS.items():
    x = meas[col].dropna()

    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax[0, 0].hist(x, bins=50)
    if col == "precip_mm":
        ax[0, 0].set_yscale("log")
    ax[0, 0].set_title("Distribution")
    ax[0, 0].set_xlabel(label)

    q = meas.groupby("hour_local")[col].quantile([0.1, 0.5, 0.9]).unstack()
    ax[0, 1].plot(q.index, q[0.5])
    ax[0, 1].fill_between(q.index, q[0.1], q[0.9], alpha=0.25)
    ax[0, 1].set_title("Daily pattern, Karachi time (median and 10-90% band)")
    ax[0, 1].set_xlabel("hour of day")

    months = sorted(meas["month"].unique())
    ax[1, 0].boxplot([meas.loc[meas["month"] == m, col].dropna().values for m in months],
                     tick_labels=months, showfliers=False)
    ax[1, 0].set_title("By calendar month")
    ax[1, 0].set_xlabel("month")

    ac = [full[col].autocorr(k) for k in range(1, 73)]
    ax[1, 1].bar(range(1, 73), ac)
    ax[1, 1].axvline(24, color="red", linestyle="--", linewidth=1)
    ax[1, 1].set_title("Autocorrelation (red line = 24 h)")
    ax[1, 1].set_xlabel("lag (hours)")

    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{col}.png", dpi=120)
    plt.close(fig)

    ok = (full["was_imputed"] == 0) & (full["was_imputed"].shift(24) == 0)
    diff = (full[col] - full[col].shift(24))[ok].dropna()
    rows.append({
        "metric": col, "n": len(x), "mean": x.mean(), "std": x.std(), "min": x.min(),
        "p50": x.median(), "p95": x.quantile(0.95), "max": x.max(),
        "share_zero": (x == 0).mean(),
        "acf_lag1": full[col].autocorr(1), "acf_lag24": full[col].autocorr(24),
        "naive24_rmse": float(np.sqrt((diff ** 2).mean())),
    })

# correlation heatmap
cols = list(METRICS) + ["pm2_5"]
corr = meas[cols].corr()
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
ax.set_yticks(range(len(cols)), cols)
for i in range(len(cols)):
    for j in range(len(cols)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im)
ax.set_title("Correlation between metrics")
fig.tight_layout()
fig.savefig(f"{OUT}/correlation.png", dpi=120)
plt.close(fig)

summary = pd.DataFrame(rows).round(2)
summary.to_csv(f"{OUT}/summary.csv", index=False)
print(summary.to_string(index=False))
print()
print("share of measured hours with AQI above 150:", round((meas["aqi"] > 150).mean(), 3))
print("share of measured hours with UV index 8 or more:", round((meas["uv_index"] >= 8).mean(), 3))
print("hours with rain (over 0.1 mm):", int((meas["precip_mm"] > 0.1).sum()))
print("figures saved in", OUT)