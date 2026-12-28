\# AgentWeather: report notes



\## Data sources

\- Weather: OpenWeather free APIs (current weather) plus Open-Meteo (free, no key).

\- UV index: Open-Meteo (OpenWeather One Call 3.0 is a paid subscription, so it was not used).

\- Air quality: OpenWeather Air Pollution API (free) and AQICN.

\- History: OpenWeather has no free weather history, so the backfill uses Open-Meteo's Historical Forecast API; OpenWeather's air-pollution history covers pollutants.



\## Fusion and imputation

\- Fusion: source priority; per-source columns are kept as separate features.

\- AQICN: the nearest live station to Karachi coordinates was in Ahmedabad (India); the Karachi US Consulate station last updated on 2025-03-04. Stale readings are rejected, and AQI falls back to US AQI computed from OpenWeather PM2.5 and PM10 (hourly approximation, not the official 24-hour average).

\- Imputation: grid of hourly rows; time interpolation up to 6 h, forward fill up to 3 h, then hour-of-day median; precipitation missing = 0; wind direction imputed as sin/cos; was\_imputed flag.

\- Gaps: 504 of 8,760 hours (5.8%) lack air-quality history, in 18 whole-day blocks.

\- Experiment: day-grouped cross-validation of fill methods for PM2.5 gave RMSE 22.1 (hour median), 19.5 (Open-Meteo), standard deviation 21.9. Gain too small to justify another source, so imputed hours are excluded from training targets.



\## Issues and fixes

\- TensorFlow download kept failing on an unstable connection.

\- Hopsworks DELTA format needs HDFS/Kerberos libraries Windows lacks; switched to HUDI.

\- Hopsworks Hive Metastore outage while creating feature groups; retried later.

\- weather\_features v3 failed a Hudi upsert on the large backfill; moved to version 4.

\- Dropped API connections: added a retry helper with growing waits.



\## EDA findings (figures in reports/eda)

\- Temperature and UV: strong daily repetition (lag-24 autocorrelation 0.97 and 0.98).

\- Precipitation: 94% zero, 128 rainy hours; rain modelled as a probability.

\- AQI above 150 in 12.5% of measured hours.

\- Naive 24 h baseline RMSE: AQI 32.6, temperature 1.16, precipitation 0.22, humidity 11.4, UV 0.45, wind speed 0.94.

