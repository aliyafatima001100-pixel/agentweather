"""Picklable wrappers: every model has predict(df) -> DataFrame on a full hourly grid."""
import numpy as np
import pandas as pd

from train_classical import BASE, FEATURES

WIND = ["wind_dir_sin", "wind_dir_cos"]
GROUPS = {**{c: [c] for c in BASE}, "wind_dir": WIND, "rain_prob": ["rain_prob"]}
SPEC = dict(order=(2, 0, 0), seasonal_order=(0, 1, 1, 24))
SEQ = 48


class Naive:
    def __init__(self, cols): self.cols = cols
    def predict(self, df):
        if self.cols == ["rain_prob"]:
            return pd.DataFrame({"rain_prob": (df["precip_mm"] > 0.1).astype(float)}, index=df.index)
        return df[self.cols].copy()


class BaseRate:
    def __init__(self, p): self.p = p
    def predict(self, df): return pd.DataFrame({"rain_prob": self.p}, index=df.index)


class Sk:
    def __init__(self, model, cols, delta=False, proba=False):
        self.model, self.cols, self.delta, self.proba = model, cols, delta, proba
    def predict(self, df):
        out = pd.DataFrame(np.nan, index=df.index, columns=self.cols)
        ok = df[FEATURES].notna().all(axis=1)
        if ok.any():
            x = df.loc[ok, FEATURES]
            p = self.model.predict_proba(x)[:, 1] if self.proba else self.model.predict(x)
            p = np.asarray(p).reshape(len(x), -1)
            if self.delta:
                p = p + df.loc[ok, self.cols].to_numpy()
            out.loc[ok] = p
        return out


class Sarimax:
    def __init__(self, params): self.params = params          # {column: fitted params}
    def predict(self, df):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        out = {}
        for c, params in self.params.items():
            series = df.set_index("timestamp")[c].asfreq("h")
            res = SARIMAX(series, **SPEC).filter(params)
            z, t = res.model.ssm["design"], res.model.ssm["transition"]
            ahead = z @ np.linalg.matrix_power(t, 24) @ res.filtered_state
            out[c] = pd.Series(ahead[0], index=series.index).reindex(df["timestamp"]).to_numpy()
        return pd.DataFrame(out, index=df.index)


class Lstm:
    def __init__(self, core, cols): self.core, self.cols = core, cols
    def predict(self, df):
        import torch
        from train_deep import INPUTS, OUTPUTS, Net
        k = self.core
        net = Net(len(INPUTS), len(OUTPUTS) + 1)
        net.load_state_dict({n: torch.from_numpy(v) for n, v in k["state"].items()})
        net.eval()
        x = ((df[INPUTS] - k["mean"]) / k["std"]).to_numpy(np.float32)
        complete = ~np.isnan(x).any(axis=1)
        x = np.nan_to_num(x)
        idx = [i for i in range(SEQ - 1, len(df)) if complete[i - SEQ + 1:i + 1].mean() > 0.9]
        full = pd.DataFrame(np.nan, index=df.index, columns=OUTPUTS + ["rain_prob"])
        if idx:
            with torch.no_grad():
                out = net(torch.from_numpy(np.stack([x[i - SEQ + 1:i + 1] for i in idx]))).numpy()
            full.iloc[idx, :-1] = df[OUTPUTS].to_numpy()[idx] + out[:, :-1] * k["scale"]
            full.iloc[idx, -1] = 1 / (1 + np.exp(-out[:, -1]))
        return full[self.cols]
