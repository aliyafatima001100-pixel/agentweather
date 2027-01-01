"""Agent performance numbers for the report: LLM calls, failures, drift and alert quality."""
import json

import pandas as pd

import store
from feature_pipeline import get_feature_groups

LIMITS = {"aqi": 101, "temp_c": 35, "precip_mm": 7.6, "rain_prob": 0.1,
          "humidity": 85, "uv_index": 6, "wind_speed": 9}   # lowest alert level per metric


def alert_quality(states, obs):
    """Compare each run's alerts with what was later observed in the same 24 hours."""
    counts = {}
    for payload in states:
        run = json.loads(payload)
        if not run.get("forecast"):
            continue
        times = pd.to_datetime([r["time"] for r in run["forecast"]], utc=True)
        seen = obs.reindex(times).dropna(subset=["temp_c"])
        if len(seen) < 20:          # the forecast window has not been observed yet
            continue
        alerted = {a["metric"] for a in run.get("alerts", [])}
        for metric, limit in LIMITS.items():
            column = "precip_mm" if metric == "rain_prob" else metric
            happened, warned = seen[column].max() >= limit, metric in alerted
            c = counts.setdefault(metric, {"correct alerts": 0, "false alerts": 0, "missed": 0, "correct quiet": 0})
            c["correct alerts" if happened and warned else "false alerts" if warned
              else "missed" if happened else "correct quiet"] += 1
    return pd.DataFrame(counts).T


def main():
    calls, fails, drift = (store.read(n) for n in ("agent_log", "failure_log", "drift_log"))
    print("\nLLM calls")
    if len(calls):
        print(calls.groupby(["agent", "model", "status"])["latency_s"].agg(["count", "mean"]).round(2))
    print("\nFailed calls:", len(fails))
    if len(fails):
        print(fails["error"].str[:80].value_counts().head(5))
    print("\nDrift events:", len(drift))
    if len(drift):
        print(drift.groupby(["drift_type", "metric", "action"]).size())

    _, feat_fg = get_feature_groups(store.project().get_feature_store())
    obs = feat_fg.read()
    obs = obs[obs["was_imputed"] == 0]
    obs.index = pd.to_datetime(obs["timestamp"], utc=True)
    states = store.read("agent_state")
    print(f"\nAlert quality ({len(states)} saved runs)")
    table = alert_quality(states["payload"] if len(states) else [], obs[~obs.index.duplicated()])
    print(table.to_string() if len(table) else "Not enough observed hours yet")


if __name__ == "__main__":
    main()
