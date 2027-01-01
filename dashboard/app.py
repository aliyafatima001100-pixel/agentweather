import json, os, sys
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AgentWeather", layout="wide")
try:
    for k, v in st.secrets.items():
        os.environ.setdefault(k, str(v))
except Exception:
    pass          # local run: .env is used
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import store


@st.cache_data(ttl=900, show_spinner="Loading from Hopsworks...")
def read(name):
    return store.read(name)


st.title("AgentWeather: Karachi")
saved = read("agent_state")
if saved.empty:
    st.info("No forecast yet. Run the hourly pipeline first.")
    st.stop()
memory = json.loads(saved["payload"].iloc[-1])
fc = pd.DataFrame(memory["forecast"])
fc["time"] = pd.to_datetime(fc["time"]).dt.tz_convert("Asia/Karachi")
st.caption(f"Last run {saved['ts'].iloc[-1].tz_convert('Asia/Karachi'):%d %b %H:%M} PKT")

LABELS = {"aqi": "AQI", "temp_c": "Temperature (°C)", "precip_mm": "Precipitation (mm)",
          "rain_prob": "Rain probability", "humidity": "Humidity (%)", "uv_index": "UV Index",
          "wind_speed": "Wind speed (m/s)", "wind_dir": "Wind direction (°)"}
tab1, tab2, tab3, tab4 = st.tabs(["Forecast", "Agent Activity", "Models", "EDA"])
with tab1:
    for a in memory["alerts"]:
        (st.error if a["level"] == "severe" else st.warning)(
            f"**{LABELS[a['metric']]}** peak {a['value']}: {a['public']} "
            f"Sensitive groups: {a['sensitive']} Outdoor workers: {a['workers']}")
    st.subheader("Weather report")
    st.write(memory.get("report", "Not written yet."))
    st.caption(memory.get("alert_text", ""))
    cols = st.columns(2)
    for i, (key, label) in enumerate(LABELS.items()):
        with cols[i % 2]:
            st.markdown(f"**{label}**")
            st.line_chart(fc.set_index("time")[key], height=200)
with tab2:
    st.subheader("Current alerts")
    if memory["alerts"]:
        st.dataframe(pd.DataFrame(memory["alerts"]), hide_index=True)
    else:
        st.write("No hazards forecast in the next 24 hours.")
    for title, name in (("Agent decisions", "decision_log"), ("LLM calls", "agent_log"), ("Failures", "failure_log"),
                        ("Drift events", "drift_log"), ("Forecast Ledger", "forecast_ledger")):
        st.subheader(title)
        data = read(name)
        if data.empty:
            st.write("Nothing logged.")
        else:
            st.dataframe(data.drop(columns="id").iloc[::-1].head(100), hide_index=True)
with tab3:
    scores = read("model_scores")
    if not scores.empty:
        latest = scores[scores["ts"] == scores["ts"].max()]
        st.dataframe(latest.drop(columns=["id", "ts"]), hide_index=True)
    shap = read("explanations")
    if not shap.empty:
        st.subheader("SHAP: Random Forest feature importance")
        metric = st.selectbox("Metric", shap["metric"].unique())
        sel = shap[(shap["metric"] == metric) & (shap["ts"] == shap["ts"].max())]
        st.bar_chart(sel.set_index("feature")["importance"], horizontal=True)
with tab4:
    folder = os.path.join(os.path.dirname(__file__), "..", "reports", "eda")
    st.dataframe(pd.read_csv(os.path.join(folder, "summary.csv")), hide_index=True)
    for name, label in (("aqi", "AQI"), ("temp_c", "Temperature"), ("precip_mm", "Precipitation"),
                        ("humidity", "Humidity"), ("uv_index", "UV index"), ("wind_speed", "Wind speed"),
                        ("correlation", "Correlation")):
        st.subheader(label)
        st.image(os.path.join(folder, name + ".png"))
