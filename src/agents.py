"""Hourly LangGraph run: Forecast -> Alert -> (Weather Report) -> Drift."""
import json, os, time
from typing import TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import END, StateGraph

import store
from models import GROUPS, Naive
from train_classical import BASE, load_features

LLMS = [os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), "openai/gpt-oss-20b"]


class State(TypedDict, total=False):
    df: pd.DataFrame
    bundles: dict
    forecast: list
    alerts: list
    memory: dict          # shared between runs
    retrain: bool


def llm(agent, prompt, fallback):
    """Try each model; log every call; use the template if all fail."""
    for model in LLMS:
        start, text, error = time.time(), "", ""
        try:
            from groq import Groq
            r = Groq(timeout=30, max_retries=1).chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}],
                max_completion_tokens=2000, reasoning_effort="low")
            text = (r.choices[0].message.content or "").strip()
            if not text:
                raise ValueError("empty response")
        except Exception as e:
            error = str(e)[:300]
        row = {"agent": agent, "model": model, "prompt": prompt, "response": text or "-",
               "latency_s": round(time.time() - start, 2), "status": "failed" if error else "ok"}
        store.append("agent_log", [row])
        if not error:
            return text
        store.append("failure_log", [{"agent": agent, "model": model, "error": error}])
    return fallback


def forecast_agent(s: State):
    df = s["df"]
    last = df.tail(24)
    values, used = {}, {}
    for metric, cols in GROUPS.items():
        bundle = s["bundles"][metric]
        context = df.tail(24 * 14).reset_index(drop=True)
        p = bundle["model"].predict(context).tail(24).set_axis(last.index)
        fallback = Naive(cols).predict(last)
        used[metric] = bundle["name"] + (" + naive fill" if p.isna().any().any() else "")
        values[metric] = p.fillna(fallback)
    out = []
    for i in last.index:
        row = {"time": (last.loc[i, "timestamp"] + pd.Timedelta(hours=24)).isoformat()}
        for metric in BASE + ["rain_prob"]:
            v = float(values[metric].loc[i].iloc[0])
            row[metric] = round(min(max(v, 0), 1) if metric == "rain_prob" else max(v, 0), 2)
        sin, cos = values["wind_dir"].loc[i]
        row["wind_dir"] = round(float(np.rad2deg(np.arctan2(sin, cos)) % 360), 1)
        out.append(row)
    final = out[-1]
    store.append("forecast_ledger", [
        {"metric": m, "target_time": pd.Timestamp(final["time"]), "forecast": float(final[m]),
         "model": used[m]} for m in GROUPS])
    return {"forecast": out}


# (metric, threshold, level, public, sensitive groups, outdoor workers), highest first
RULES = [
    ("aqi", 151, "severe", "Limit time outdoors.", "Stay indoors.", "Wear an N95 and take indoor breaks."),
    ("aqi", 101, "caution", "Air may irritate some people.", "Cut outdoor exertion.", "Take extra breaks."),
    ("temp_c", 40, "severe", "Avoid midday sun and drink water.", "Stay somewhere cool.", "Stop heavy work at midday."),
    ("temp_c", 35, "caution", "Stay hydrated.", "Avoid the afternoon heat.", "Rest in shade often."),
    ("precip_mm", 7.6, "severe", "Heavy rain: avoid flooded roads.", "Stay home if you can.", "Stop work near drains and power lines."),
    ("rain_prob", 0.5, "caution", "Rain is likely.", "Plan travel early.", "Secure equipment."),
    ("humidity", 85, "caution", "It will feel muggy.", "Watch for breathing discomfort.", "Drink water often."),
    ("uv_index", 8, "severe", "Cover up and use sunscreen.", "Avoid midday sun.", "Use shade, hats and sunscreen."),
    ("uv_index", 6, "caution", "Use sunscreen.", "Limit midday sun.", "Cover skin."),
    ("wind_speed", 14, "severe", "Secure loose objects.", "Stay indoors.", "Stop work at height."),
    ("wind_speed", 9, "caution", "Windy conditions.", "Watch for dust.", "Take care at height."),
]


def alert_agent(s: State):
    alerts, seen = [], set()
    for metric, limit, level, public, sensitive, workers in RULES:
        peak = max(s["forecast"], key=lambda r: r[metric])
        if metric not in seen and peak[metric] >= limit:
            seen.add(metric)
            alerts.append({"metric": metric, "level": level, "value": peak[metric], "time": peak["time"],
                           "public": public, "sensitive": sensitive, "workers": workers})
    memory = dict(s["memory"])
    signature = sorted(f"{a['metric']}:{a['level']}" for a in alerts)
    memory["new_alert"] = bool(set(signature) - set(memory.get("signature", [])))
    memory["signature"] = signature
    if memory["new_alert"]:
        fallback = "\n".join(f"{a['metric']} {a['level']} (peak {a['value']}): {a['public']} "
                             f"Sensitive groups: {a['sensitive']} Outdoor workers: {a['workers']}" for a in alerts)
        memory["alert_text"] = llm("alert", "Rewrite these Karachi weather alerts in plain English for the public, "
                                   "sensitive groups and outdoor workers. Times are UTC; give them in Karachi time "
                                   "(UTC+5). Invent no numbers.\n" + json.dumps(alerts), fallback)
    elif not alerts:
        memory["alert_text"] = "No hazards forecast in the next 24 hours."
    return {"alerts": alerts, "memory": memory}


def needs_report(s: State):
    today = str((pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=5)).date())
    return "report" if s["memory"]["new_alert"] or s["memory"].get("report_date") != today else "drift"


def report_agent(s: State):
    f = s["forecast"]
    summary = {m: [min(r[m] for r in f), max(r[m] for r in f)] for m in BASE + ["rain_prob"]}
    fallback = "Karachi, next 24 hours. " + "; ".join(f"{m}: {lo} to {hi}" for m, (lo, hi) in summary.items()) + "."
    memory = dict(s["memory"])
    local = [{**a, "time": pd.Timestamp(a["time"]).tz_convert("Asia/Karachi").strftime("%d %b %H:%M")}
             for a in s["alerts"]]     # the report must quote Karachi time, not UTC
    memory["report"] = llm("weather_report", "Write a news-style weather report (under 180 words) for Karachi's next "
                           "24 hours. Use only this data. Units: temp C, precip mm per hour, humidity %, wind m/s, "
                           f"rain_prob 0-1. Ranges [min,max]: {summary}. Alerts (times are Karachi time): {local}", fallback)
    memory["report_date"] = str((pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=5)).date())
    return {"memory": memory}


DATA_LIMIT = 2.0          # shift of the 72 h mean, in training standard deviations
MODEL_LIMIT = 1.5         # recent MAE / validation MAE
FLOOR = {"aqi": 10, "temp_c": 1, "precip_mm": 0.2, "humidity": 5, "uv_index": 0.5,
         "wind_speed": 0.5, "wind_dir": 25, "rain_prob": 0.1}


def drift_agent(s: State):
    df, events = s["df"].set_index("timestamp"), []

    def check(metric, kind, score, limit):
        if score > limit:
            events.append({"metric": metric, "drift_type": kind, "score": round(float(score), 3),
                           "threshold": limit})

    for m in BASE:
        b = s["bundles"][m]
        check(m, "data", abs(df[m].tail(72).mean() - b["ref_mean"]) / max(b["ref_std"], FLOOR[m]), DATA_LIMIT)

    ledger = store.read("forecast_ledger")
    if len(ledger):
        ledger["target_time"] = pd.to_datetime(ledger["target_time"], utc=True, format="mixed")
        ledger = ledger[ledger["target_time"] > df.index.max() - pd.Timedelta(hours=48)]
        ledger = ledger.drop_duplicates(["metric", "target_time"], keep="last")
        for metric, g in ledger.groupby("metric"):
            obs = df[df["was_imputed"] == 0].reindex(g["target_time"])
            actual = (obs["precip_mm"].gt(0.1).astype(float).where(obs["precip_mm"].notna())
                      if metric == "rain_prob" else obs[metric]).to_numpy()
            err = np.abs(g["forecast"].to_numpy() - actual)
            if metric == "wind_dir":
                err = np.minimum(err, 360 - err)
            err = err[~np.isnan(err)]
            if len(err) >= 12:
                check(metric, "model", err.mean() / max(s["bundles"][metric]["mae"], FLOOR[metric]), MODEL_LIMIT)

    memory = dict(s["memory"])
    last = pd.Timestamp(memory.get("last_retrain", "2000-01-01T00:00:00+00:00"))
    retrain = bool(events) and pd.Timestamp.now(tz="UTC") - last > pd.Timedelta(hours=24)
    if retrain:
        memory["last_retrain"] = pd.Timestamp.now(tz="UTC").isoformat()
    for e in events:
        e["action"] = "alerted team, training requested" if retrain else "logged (24 h cooldown)"
    store.append("drift_log", events)
    return {"retrain": retrain, "memory": memory}


def build_graph():
    g = StateGraph(State)
    for name, fn in (("forecast", forecast_agent), ("alert", alert_agent),
                     ("report", report_agent), ("drift", drift_agent)):
        g.add_node(name, fn)
    g.set_entry_point("forecast")
    g.add_edge("forecast", "alert")
    g.add_conditional_edges("alert", needs_report, ["report", "drift"])
    g.add_edge("report", "drift")
    g.add_edge("drift", END)
    return g.compile()


def decisions(out):
    """One line per agent for this run."""
    alerts = ", ".join(f"{a['metric']} {a['level']}" for a in out["alerts"]) or "no hazards"
    new = out["memory"]["new_alert"]
    today = str((pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=5)).date())
    return [("forecast", f"stored 24 h forecast for {out['forecast'][-1]['time']}"),
            ("alert", f"{alerts}; new alert: {new}"),
            ("weather_report", "report current for " + out["memory"].get("report_date", today)),
            ("drift", f"retraining requested: {out['retrain']}")]


def main():
    df = load_features()
    df = df[df["was_imputed"].notna()].set_index("timestamp").asfreq("h").reset_index()
    for c in BASE:
        df[f"{c}_lag24"] = df[c].shift(24)
    if df[BASE].tail(48).isna().any(axis=1).mean() > 0.1:
        raise SystemExit("Recent hours are missing: run python src/fill_gap.py, wait for its jobs, retry")
    age = pd.Timestamp.now(tz="UTC") - df["timestamp"].max()
    if age > pd.Timedelta(hours=3):
        print(f"[WARN] newest features are {age} old")
    bundles = {m: store.load_model(m) for m in GROUPS}
    if not all(bundles.values()):
        raise SystemExit("Models missing: run python src/train.py first")
    saved = store.read("agent_state")
    memory = json.loads(saved["payload"].iloc[-1]) if len(saved) else {}
    if any(pd.isna(v) for r in memory.get("forecast", []) for v in r.values()):
        memory.pop("report_date", None)     # last report was written from blank data
    out = build_graph().invoke({"df": df, "bundles": bundles, "memory": memory})
    memory = {**out["memory"], "forecast": out["forecast"], "alerts": out["alerts"]}
    store.append("agent_state", [{"payload": json.dumps(memory)}])
    store.append("decision_log", [{"agent": a, "decision": d} for a, d in decisions(out)])
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"retrain={str(out['retrain']).lower()}\n")
    print(f"[OK] forecast stored; alerts: {len(out['alerts'])}; retrain: {out['retrain']}")


if __name__ == "__main__":
    main()
