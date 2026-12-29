"""Daily training: fit all candidates, keep the champion unless a new model beats it."""
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX

import store
from models import BaseRate, GROUPS, Lstm, Naive, SPEC, Sarimax, Sk
from train_classical import BASE, FEATURES, new_forest, new_ridge, prepare
from train_deep import SARIMA_FIT_HOURS, run_lstm


def errors(metric, actual, pred):
    """RMSE, MAE, R2. Wind direction errors are degrees on the circle."""
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    if metric == "wind_dir":
        d = np.arctan2(p[:, 0], p[:, 1]) - np.arctan2(a[:, 0], a[:, 1])
        e = np.rad2deg(np.angle(np.exp(1j * d)))
    else:
        e = p - a
    r2 = 1 - ((p - a) ** 2).sum() / max(((a - a.mean(0)) ** 2).sum(), 1e-12)
    return np.sqrt(np.mean(e ** 2)), np.mean(np.abs(e)), r2


def clip(metric, p):
    if metric == "wind_dir":
        return p
    return p.clip(0, 1) if metric == "rain_prob" else p.clip(lower=0)


def candidates(metric, cols, train, lstm_core, sarimax):
    y = ["target_rain"] if metric == "rain_prob" else [f"target_{c}" for c in cols]
    out = {"naive": Naive(cols), "LSTM": Lstm(lstm_core, cols)}
    if metric == "rain_prob":
        out["base rate"] = BaseRate(float(train["target_rain"].mean()))
        if train["target_rain"].nunique() > 1:
            for name, m in (("LogisticRegression", make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))),
                            ("RandomForest", RandomForestClassifier(n_estimators=200, min_samples_leaf=20, random_state=42))):
                out[name] = Sk(m.fit(train[FEATURES], train[y[0]]), cols, proba=True)
        return out
    out["SARIMAX"] = Sarimax({c: sarimax[c] for c in cols})
    target = train[y].to_numpy()
    for name, make in (("Ridge", new_ridge), ("RandomForest", new_forest)):
        fit_y = target.ravel() if len(cols) == 1 else target
        out[name] = Sk(make().fit(train[FEATURES], fit_y), cols)
        if metric != "wind_dir":
            out[f"{name} (delta)"] = Sk(make().fit(train[FEATURES], fit_y - train[cols[0]]), cols, delta=True)
    return out


def shap_rows(metric, model, val):
    """Top features of the Random Forest candidate (explains the forest, not always the champion)."""
    import shap
    sample = val[FEATURES].sample(min(100, len(val)), random_state=42)
    values = np.abs(shap.TreeExplainer(model).shap_values(sample, check_additivity=False))
    imp = pd.Series(values.mean(axis=0), index=FEATURES).nlargest(8)
    return [{"metric": metric, "feature": f, "importance": float(v)} for f, v in imp.items()]


def main():
    df, train, val = prepare()
    core = {}
    print("Training LSTM...")
    run_lstm(df, train, val, keep=core)

    sarimax = {}
    series = df.set_index("timestamp").asfreq("h")
    for c in BASE + ["wind_dir_sin", "wind_dir_cos"]:
        print(f"Fitting SARIMAX for {c}...")
        fit = series[c][:train["timestamp"].max()].iloc[-SARIMA_FIT_HOURS:]
        sarimax[c] = np.asarray(SARIMAX(fit, **SPEC).fit(disp=False).params)

    report, explain = [], []
    recent = train[train["timestamp"] >= train["timestamp"].max() - pd.Timedelta(days=30)]
    for metric, cols in GROUPS.items():
        y = ["target_rain"] if metric == "rain_prob" else [f"target_{c}" for c in cols]
        cands = candidates(metric, cols, train, core, sarimax)
        champion = store.load_model(metric)
        if champion:
            cands["champion"] = champion["model"]
        preds = {n: clip(metric, m.predict(df).loc[val.index]) for n, m in cands.items()}
        ok = np.logical_and.reduce([p.notna().all(axis=1).to_numpy() for p in preds.values()])
        actual = val.loc[ok, y].to_numpy()
        scores = {n: errors(metric, actual, p[ok].to_numpy()) for n, p in preds.items()}
        best = min((n for n in scores if n != "champion"), key=lambda n: scores[n][0])
        replace = champion is None or scores[best][0] < scores["champion"][0] - 1e-9
        if replace:
            rmse, mae, _ = scores[best]
            ref = recent[cols] if metric != "rain_prob" else recent[["precip_mm"]]
            store.save_model(metric, {"name": best, "model": cands[best], "rmse": rmse, "mae": mae,
                                      "ref_mean": float(ref.iloc[:, 0].mean()),
                                      "ref_std": float(ref.iloc[:, 0].std())})
        print(f"{metric}: best new = {best}; " + ("REGISTERED" if replace else f"kept {champion['name']}"))
        report += [{"metric": metric, "model": n, "rmse": float(s[0]), "mae": float(s[1]), "r2": float(s[2]),
                    "registered": int(replace and n == best)} for n, s in scores.items()]
        if "RandomForest" in cands and metric in BASE:
            explain += shap_rows(metric, cands["RandomForest"].model, val)

    os.makedirs("reports", exist_ok=True)
    pd.DataFrame(report).round(3).to_csv("reports/metrics_all.csv", index=False)
    print(pd.DataFrame(report).round(3).to_string(index=False))
    store.append("model_scores", report)
    store.append("explanations", explain)


if __name__ == "__main__":
    main()
