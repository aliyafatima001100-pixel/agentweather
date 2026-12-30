# AgentWeather

24-hour forecasts for Karachi of AQI, temperature, precipitation (amount and probability), humidity, UV index and wind (speed and direction), with LangGraph agents that write alerts and a weather report and monitor drift.

**Live dashboard:** add the link after deployment

## How it works

| Stage | Script | When |
| --- | --- | --- |
| Fill recent gaps | `src/fill_gap.py` | Hourly |
| Ingest and build features | `src/feature_pipeline.py` | Hourly |
| Forecast, alert, report, drift | `src/agents.py` | Hourly |
| Train and register models | `src/train.py` | Daily, or on drift |
| Dashboard | `dashboard/app.py` | On demand |

Features, logs and models are stored in Hopsworks.

## Data sources

- **OpenWeather:** current weather and air pollutants
- **Open-Meteo:** weather history, UV index, backup weather and air quality
- **AQICN:** station AQI, rejected when stale

Sources are fused by priority. AQI falls back to the US EPA value computed from PM2.5 and PM10.

## Models

SARIMAX, Ridge, Random Forest and LSTM are compared with a naive baseline (the value 24 hours earlier) on a time-based split. The lowest validation RMSE is registered for each metric. SHAP explains the Random Forest candidates.

## Setup

Requires Python 3.11 and accounts for Hopsworks, OpenWeather, AQICN and Groq.

```bash
git clone https://github.com/aliyafatima001100-pixel/agentweather
cd agentweather
python -m venv venv
venv\Scripts\activate        # macOS/Linux: source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Create a `.env` file (never commit it):

```
HOPSWORKS_PROJECT=
HOPSWORKS_API_KEY=
OPENWEATHER_API_KEY=
AQICN_TOKEN=
GROQ_API_KEY=
```

## Run

First time:

```bash
python src/backfill.py       # history; set BACKFILL_DAYS to change the default of 90
python src/train.py          # after the backfill jobs finish in Hopsworks
```

Then:

```bash
python src/feature_pipeline.py
python src/agents.py
streamlit run dashboard/app.py
```

## Automation

`.github/workflows/hourly.yml` and `train.yml` run on a schedule and can be started manually. Add the five variables above as repository secrets.

## Deployment

On Streamlit Community Cloud, use `dashboard/app.py` as the main file with Python 3.11, and add `HOPSWORKS_PROJECT` and `HOPSWORKS_API_KEY` as secrets.

## Limitations

- The naive baseline is hard to beat for AQI, temperature and precipitation.
- Rain forecasts are unreliable because rainy hours are rare.
- AQI uses hourly pollutant readings, not the official averaging periods.