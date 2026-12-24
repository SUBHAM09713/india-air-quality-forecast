# Air-quality forecasting for 20 Indian cities (CPCB station data)

[![tests](https://github.com/SUBHAM09713/india-air-quality-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/SUBHAM09713/india-air-quality-forecast/actions/workflows/tests.yml)

Forecasting daily PM2.5 one to seven days ahead for 20 cities, from **179 CPCB and state-board ground stations (386,626 station-days, 2015–2025)** plus daily weather. Most of the work is the parts real air-quality data forces on you: broken sensors, stations dropping out, gaps, and very strong seasonality.

![seasonality](assets/seasonality.png)

## Results (test: all of 2024 and 2025, trained on 2020–2023)

| Forecast | 1 day ahead | 3 days | 7 days | AQI category right (1 day) |
|---|---|---|---|---|
| Seasonal average for that city and date | 22.6 | 22.5 | 22.4 | 48% |
| Tomorrow = today (persistence) | 8.2 | 12.6 | 14.6 | 76% |
| **Gradient boosting** (lags, weather so far, season, Diwali, city) | **7.5** | **10.7** | **12.1** | **78%** |
| + *perfect* weather forecast for the target day (upper bound) | 7.3 | 9.7 | 10.5 | 78% |

*Mean absolute error in µg/m³ over 20 cities × 731 days. "Perfect weather" uses the weather that actually happened on the target day, so it shows how much a good weather forecast could add. It isn't usable in real time.*

![error by horizon](assets/error_by_horizon.png)

* **Tomorrow's air is mostly today's air.** Persistence is hard to beat a day ahead: the model improves on it by 9%. The gap grows with the horizon, to 17% at a week.
* **The seasonal average is a bad forecast** (error 22.6 against 8.2) even though the seasonal pattern dominates the chart above. Day-to-day weather swings are larger than the gap between one week and the next.
* **Weather matters most for longer horizons.** Knowing the target day's weather cuts the 7-day error from 12.1 to 10.5, and the 1-day error barely moves.
* **Next-day alerts for "Very Poor" or worse** (PM2.5 > 120, 486 city-days): the model's alerts are right 81% of the time against 72% for persistence, catching 69% of such days against 72%.
* **Winter is where the error lives.** Next-day MAE is 10.8 in Nov–Feb against 4.3 in the monsoon. Delhi alone has 19.5, against 3.0 in Hyderabad.

![Delhi winter](assets/delhi_winter.png)

The model follows Delhi's winter well but **under-predicts the worst spikes**: on the mid-November 2024 peak it said about 260 when the stations read about 600. It's trained to minimise absolute error, which pulls rare extremes toward typical values. A model aimed specifically at extremes would be the next step.

## Missing data and broken sensors

**1. Impossible readings.** Before anything else, 2,425 station-days (0.6%) were flagged and dropped:

| Check | Station-days |
|---|---|
| PM2.5 higher than PM10 (impossible: PM2.5 is part of PM10) | 945 |
| far from every other station in the city that day (≥ 3 reporting) | 917 |
| sensor stuck on the same value ≥ 4 days | 566 |
| zero or near-zero | 184 |

**2. Stations dropping out.** A city's daily value is the mean of whichever stations reported. On days when every station reported (6,774 city-days in 2024–25), I hid stations to see what that costs:

| Scenario | Error of the city mean | Bias | With a ratio estimator |
|---|---|---|---|
| a random 30% of stations offline | 5.5% | ±0% | 5.4% |
| the most polluted station offline | 8.9% | **−8.9%** | 8.0% |

A city can look about 9% cleaner just because its worst station is down. I tried correcting each station by its *usual* ratio to the city. A version averaged in log space made it **worse**: the average of logs underestimates the mean, which biases it low. The standard ratio estimator helps only a little (8.9% → 8.0%). The station that is highest on a given day is usually having an unusually bad day, beyond its normal ratio, and no typical ratio can recover that. **Lesson:** report how many stations a city value rests on, rather than pretending a correction fixes it.

**3. Gaps in time.** I hid blocks of 1–14 days in complete city series and filled them back:

![gap filling](assets/gap_filling.png)

Linear interpolation wins at every gap length, even 14 days (MAE 11.1 vs 22.1 for the seasonal average). Interpolating the *anomaly* from the seasonal average gives the same result. Over two weeks the neighbouring days carry more information than the calendar.

## How it's built

```
aq/data.py    load stations + weather, quality flags, city series, station-ratio estimator, AQI bands
aq/run.py     quality → station dropout → gap filling → 1-7 day forecasts (one model per horizon)
aq/plots.py   charts
```

* **Features at issue day t:** PM2.5 today and 1, 2, 6, 13, 27 days before; 7- and 30-day means; 3-day trend; weather observed on day t; day of year; days to Diwali; city.
* **Model:** scikit-learn HistGradientBoosting, one global model across cities per horizon, trained with absolute-error loss.
* **Indian National AQI bands for PM2.5 (24 h):** 0–30 Good, 31–60 Satisfactory, 61–90 Moderate, 91–120 Poor, 121–250 Very Poor, > 250 Severe.

```bash
pip install -r requirements.txt
python -m aq.run          # downloads both datasets (~170 MB), all experiments in about a minute
pytest -q                 # AQI bands, quality flags, ratio estimator, no look-ahead in features
```

## Data and credits

* **Air quality:** daily station readings from India's **Central Pollution Control Board (CPCB)** and state pollution control boards, compiled and cleaned by [AtmosIQ/cpcb](https://huggingface.co/datasets/AtmosIQ/cpcb) on Hugging Face. That compilation doesn't state a license, so **this repo doesn't redistribute it**: `aq/data.py` downloads it.
* **Weather:** [AkshayKarthick/india-weather-air-quality](https://huggingface.co/datasets/AkshayKarthick/india-weather-air-quality) (CC BY 4.0), Open-Meteo / ERA5 reanalysis for the city centres. Weather data by Open-Meteo.com, with ERA5 from the Copernicus Climate Change Service.

**Limitations.** The weather is reanalysis at city-centre grid points, not a real forecast, so the "+ perfect weather" row is a ceiling. Stations were added over the years, which changes what a "city mean" represents over time. Diwali is a single date feature, and stubble burning in Punjab and Haryana is only captured through the day of year.
