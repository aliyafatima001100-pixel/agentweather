"""LSTM (PyTorch) and SARIMAX, scored on the same validation rows as train_classical.py."""
import os

import numpy as np
import pandas as pd
import torch
from statsmodels.tsa.statespace.sarimax import SARIMAX
from torch import nn

from train_classical import BASE, FEATURES, prepare, score

HORIZON = 24
SEQ = 48                                   # hours of history the LSTM sees
SARIMA_FIT_HOURS = 24 * 90                 # recent training data used to fit SARIMAX
WIND = ["wind_dir_sin", "wind_dir_cos"]
OUTPUTS = BASE + WIND                      # regression outputs
INPUTS = [f for f in FEATURES if not f.endswith("_lag24")]


class Net(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.lstm = nn.LSTM(n_in, 64, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(64, n_out))

    def forward(self, x):
        return self.head(self.lstm(x)[0][:, -1])


def run_lstm(df, train, val, keep=None):
    """Predicts the 24 h change of every output, plus one rain logit."""
    torch.manual_seed(42)
    train_ts, val_ts = train["timestamp"], val["timestamp"]

    # Scaling statistics come from the training period only.
    history = df[df["timestamp"] <= train_ts.max()]
    mean, std = history[INPUTS].mean(), history[INPUTS].std().replace(0, 1)
    x_all = ((df[INPUTS] - mean) / std).to_numpy(np.float32)
    complete = ~np.isnan(x_all).any(axis=1)
    x_all = np.nan_to_num(x_all)           # gaps become the training mean

    change = np.column_stack([df[f"target_{c}"] - df[c] for c in OUTPUTS]).astype(np.float32)
    rows = np.flatnonzero(df["timestamp"].isin(train_ts))
    scale = np.nanstd(change[rows], axis=0) + 1e-6
    y_all = np.column_stack([change / scale, df["target_rain"]]).astype(np.float32)

    def windows(timestamps):
        idx = np.flatnonzero(df["timestamp"].isin(timestamps))
        idx = idx[idx >= SEQ - 1]
        return idx[[complete[i - SEQ + 1:i + 1].mean() > 0.9 for i in idx]]

    def batch(idx):
        return torch.from_numpy(np.stack([x_all[i - SEQ + 1:i + 1] for i in idx]))

    idx = windows(train_ts)
    cut = int(len(idx) * 0.9)              # last 10% of TRAIN decides when to stop
    fit_idx, stop_idx = idx[:cut - HORIZON], idx[cut:]

    net = Net(len(INPUTS), len(OUTPUTS) + 1)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    mse, bce = nn.MSELoss(), nn.BCEWithLogitsLoss()

    def loss_of(ids):
        out, y = net(batch(ids)), torch.from_numpy(y_all[ids])
        return mse(out[:, :-1], y[:, :-1]) + 0.3 * bce(out[:, -1], y[:, -1])

    best, best_state, bad = np.inf, None, 0
    rng = np.random.default_rng(42)
    for epoch in range(40):
        net.train()
        order = rng.permutation(fit_idx)
        for s in range(0, len(order), 64):
            opt.zero_grad()
            loss_of(order[s:s + 64]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            stop_loss = loss_of(stop_idx).item()
        print(f"  epoch {epoch + 1:2}  early-stop loss {stop_loss:.4f}")
        if stop_loss < best:
            best, bad = stop_loss, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad == 6:
                break
    net.load_state_dict(best_state)
    if keep is not None:           # everything needed to reuse the model later
        keep.update(state={k: v.numpy() for k, v in best_state.items()},
                    mean=mean, std=std, scale=scale)
    net.eval()

    val_idx = windows(val_ts)
    with torch.no_grad():
        out = net(batch(val_idx)).numpy()
    now = df[OUTPUTS].to_numpy()[val_idx]
    pred = pd.DataFrame(now + out[:, :-1] * scale, columns=OUTPUTS)
    pred["rain_probability"] = 1 / (1 + np.exp(-out[:, -1]))
    pred.index = df["timestamp"].iloc[val_idx]
    return pred


def sarimax_forecast(series, fit_end):
    """24 h ahead forecast made at every hour, with parameters fitted up to fit_end."""
    fit_data = series[:fit_end].iloc[-SARIMA_FIT_HOURS:]
    spec = dict(order=(2, 0, 0), seasonal_order=(0, 1, 1, 24))
    fitted = SARIMAX(fit_data, **spec).fit(disp=False)
    res = SARIMAX(series, **spec).filter(fitted.params)
    # State space: forecast(t+24) = Z * T^24 * state(t), using data up to t only.
    z = res.model.ssm["design"]
    t = res.model.ssm["transition"]
    ahead = z @ np.linalg.matrix_power(t, HORIZON) @ res.filtered_state
    return pd.Series(ahead[0], index=series.index)


def main():
    df, train, val = prepare()

    print("\nTraining LSTM...")
    lstm = run_lstm(df, train, val)

    hourly = df.set_index("timestamp").asfreq("h")
    sarimax = {}
    for c in OUTPUTS:
        print(f"Fitting SARIMAX for {c}...")
        sarimax[c] = sarimax_forecast(hourly[c], train["timestamp"].max())
    sarimax = pd.DataFrame(sarimax)

    # Score every model on exactly the same rows.
    v = val.set_index("timestamp")
    v = v.loc[v.index.intersection(lstm.index)]
    print(f"\nscored on {len(v)} of {len(val)} validation rows")

    models = {"naive (value 24h ago)": v, "SARIMAX": sarimax.loc[v.index],
              "LSTM": lstm.loc[v.index]}
    results = []
    for c in BASE:
        for name, p in models.items():
            results.append(score(c, name, v[f"target_{c}"], np.clip(p[c], 0, None)))
    results.append(score("rain_probability", "LSTM", v["target_rain"],
                         lstm.loc[v.index, "rain_probability"]))
    actual = v[[f"target_{c}" for c in WIND]].to_numpy()
    for name, p in models.items():
        p = p[WIND].to_numpy()
        diff = np.arctan2(p[:, 0], p[:, 1]) - np.arctan2(actual[:, 0], actual[:, 1])
        err = np.rad2deg(np.angle(np.exp(1j * diff)))
        results.append({"metric": "wind_dir (degrees)", "model": name,
                        "RMSE": np.sqrt(np.mean(err ** 2)), "MAE": np.mean(np.abs(err)),
                        "R2": np.nan})

    res = pd.DataFrame(results).round(3)
    os.makedirs("reports", exist_ok=True)
    res.to_csv("reports/metrics_deep.csv", index=False)
    print()
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
