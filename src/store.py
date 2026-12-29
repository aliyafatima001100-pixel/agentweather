"""Logs, state and models. Hopsworks by default; AW_LOCAL=1 uses data/local/ for testing."""
import os, tempfile, uuid
import joblib
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
LOCAL = os.getenv("AW_LOCAL") == "1"
DIR = "data/local"
_project = None


def project():
    global _project
    if _project is None:
        import hopsworks
        _project = hopsworks.login(project=os.getenv("HOPSWORKS_PROJECT"),
                                   api_key_value=os.getenv("HOPSWORKS_API_KEY"))
    return _project


def _group(name):
    return project().get_feature_store().get_or_create_feature_group(
        name=name, version=1, primary_key=["id"], event_time="ts",
        description=f"AgentWeather {name}", time_travel_format="HUDI")


def append(name, rows):
    if not rows:
        return
    now = pd.Timestamp.now(tz="UTC")
    df = pd.DataFrame([{"id": uuid.uuid4().hex, "ts": now, **r} for r in rows])
    if LOCAL:
        os.makedirs(DIR, exist_ok=True)
        path = f"{DIR}/{name}.csv"
        df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    else:
        _group(name).insert(df, write_options={"wait_for_job": False})


def read(name):
    try:
        df = pd.read_csv(f"{DIR}/{name}.csv") if LOCAL else _group(name).read()
        df["ts"] = pd.to_datetime(df["ts"], utc=True, format="mixed")
        return df.sort_values("ts").reset_index(drop=True)
    except Exception as e:
        print(f"[INFO] nothing read from {name}: {str(e)[:80]}")
        return pd.DataFrame()


def save_model(metric, bundle):
    if LOCAL:
        os.makedirs(f"{DIR}/models", exist_ok=True)
        joblib.dump(bundle, f"{DIR}/models/{metric}.joblib")
        return
    with tempfile.TemporaryDirectory() as d:
        joblib.dump(bundle, f"{d}/model.joblib")
        project().get_model_registry().python.create_model(
            name=f"aw_{metric}", metrics={"rmse": float(bundle["rmse"]), "mae": float(bundle["mae"])},
            description=bundle["name"]).save(d)


def load_model(metric):
    """Latest version = current champion. None if nothing is registered yet."""
    if LOCAL:
        path = f"{DIR}/models/{metric}.joblib"
        return joblib.load(path) if os.path.exists(path) else None
    try:
        models = project().get_model_registry().get_models(f"aw_{metric}")
    except Exception as e:
        if "not found" in str(e).lower() or "404" in str(e):
            return None
        raise          # never overwrite a champion because of a network error
    if not models:
        return None
    path = max(models, key=lambda m: m.version).download()
    return joblib.load(os.path.join(path, "model.joblib"))
